"""moe/: top-k router, load-balancing and z-losses, MoE feed-forward, hybrid dense + MoE Gemma 3."""
import pytest
import torch

from alignment_fixtures import TINY_CONFIG

CFG = {**TINY_CONFIG, "dtype": torch.float32, "context_length": 64}


def _moe(**kw):
    from moe.config import MoEConfig
    return MoEConfig(**{"n_experts": 4, "top_k": 2, **kw})


# ---------- config ----------

def test_moe_config_resolves_layers_and_validates():
    from moe.config import MoEConfig
    assert MoEConfig(n_experts=4, top_k=1, layers="all").layer_indices(4) == (0, 1, 2, 3)
    assert MoEConfig(n_experts=4, top_k=1, layers="every_other").layer_indices(4) == (1, 3)
    assert MoEConfig(n_experts=4, top_k=1, layers=[0, 2]).layer_indices(4) == (0, 2)
    with pytest.raises(ValueError, match="top_k"):
        MoEConfig(n_experts=2, top_k=3)
    with pytest.raises(ValueError, match="layer"):
        MoEConfig(n_experts=4, top_k=1, layers=[7]).layer_indices(4)
    with pytest.raises(ValueError, match="unknown"):
        MoEConfig.from_dict({"n_experts": 4, "top_k": 1, "bogus": 1})
    assert MoEConfig.from_dict({"n_experts": 8, "top_k": 2}).aux_loss_coef == 0.01


# ---------- router and losses ----------

def test_router_softmax_is_over_the_selected_experts_only():
    from moe.router import TopKRouter
    torch.manual_seed(0)
    router = TopKRouter(emb_dim=8, n_experts=4, top_k=2, dtype=torch.float32)
    out = router(torch.randn(10, 8))
    assert out.indices.shape == (10, 2) and out.weights.shape == (10, 2)
    assert torch.allclose(out.weights.sum(-1), torch.ones(10))
    expected = torch.softmax(out.logits.gather(-1, out.indices), dim=-1)
    assert torch.allclose(out.weights, expected)
    assert torch.allclose(out.probs.sum(-1), torch.ones(10))      # full softmax, for the aux loss
    assert (out.indices[:, 0] == out.logits.argmax(-1)).all()


def test_load_balancing_loss_is_one_when_uniform_and_larger_when_collapsed():
    from moe.losses import load_balancing_loss
    n, e = 8, 4
    uniform_probs = torch.full((n, e), 1 / e)
    balanced = torch.arange(n).remainder(e).unsqueeze(1)
    assert load_balancing_loss(uniform_probs, balanced, e).item() == pytest.approx(1.0)
    collapsed_probs = torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(n, 1)
    collapsed = torch.zeros(n, 1, dtype=torch.long)
    assert load_balancing_loss(collapsed_probs, collapsed, e).item() == pytest.approx(4.0)


def test_router_z_loss_and_expert_load():
    from moe.losses import expert_load, router_z_loss
    logits = torch.zeros(3, 4)
    assert router_z_loss(logits).item() == pytest.approx(torch.log(torch.tensor(4.0)).item() ** 2)
    load = expert_load(torch.tensor([[0, 1], [0, 2], [0, 3]]), n_experts=4)
    assert load.tolist() == pytest.approx([0.5, 1 / 6, 1 / 6, 1 / 6])


# ---------- MoE feed-forward ----------

def test_moe_feedforward_with_one_expert_equals_the_dense_feedforward():
    from block.feedforward import FeedForward
    from moe.layer import MoEFeedForward
    torch.manual_seed(0)
    moe = MoEFeedForward(CFG, _moe(n_experts=1, top_k=1))
    dense = FeedForward(CFG)
    dense.load_state_dict(moe.experts[0].state_dict())
    x = torch.randn(2, 5, CFG["emb_dim"])
    assert torch.allclose(moe(x), dense(x), atol=1e-6)


def test_moe_feedforward_mixes_the_chosen_experts_and_records_stats():
    from moe.layer import MoEFeedForward
    torch.manual_seed(0)
    moe = MoEFeedForward(CFG, _moe())
    x = torch.randn(2, 5, CFG["emb_dim"])
    y = moe(x)
    flat = x.reshape(-1, CFG["emb_dim"])
    route = moe.router(flat)
    manual = torch.stack([
        sum(route.weights[i, s] * moe.experts[int(route.indices[i, s])](flat[i]) for s in range(2))
        for i in range(flat.size(0))])
    assert torch.allclose(y.reshape(-1, CFG["emb_dim"]), manual, atol=1e-5)
    stats = moe.last_stats
    assert stats.load.sum().item() == pytest.approx(1.0)
    assert stats.aux_loss.requires_grad and stats.z_loss.item() > 0


def test_router_receives_gradients_from_the_output_and_the_aux_loss():
    from moe.layer import MoEFeedForward
    torch.manual_seed(0)
    moe = MoEFeedForward(CFG, _moe())
    moe(torch.randn(2, 5, CFG["emb_dim"]))
    moe.last_stats.aux_loss.backward()
    assert moe.router.proj.weight.grad.abs().sum() > 0


# ---------- hybrid model ----------

def test_build_model_without_moe_is_the_plain_dense_model():
    from architecture.gemma3 import Gemma3Model
    from moe.model import MoEGemma3Model, build_model
    model = build_model(CFG)
    assert type(model) is Gemma3Model
    assert isinstance(build_model(CFG, _moe(layers="every_other")), MoEGemma3Model)


def test_hybrid_model_puts_moe_blocks_only_in_the_chosen_layers_and_adds_aux_loss():
    from block.transformer import TransformerBlock
    from moe.block import MoETransformerBlock
    from moe.model import build_model
    torch.manual_seed(0)
    model = build_model(CFG, _moe(layers=[1], aux_loss_coef=0.5, z_loss_coef=0.1))
    assert not isinstance(model.blocks[0], MoETransformerBlock) and isinstance(model.blocks[0], TransformerBlock)
    assert isinstance(model.blocks[1], MoETransformerBlock)
    x = torch.randint(0, 100, (2, 16))
    logits, loss = model(x, x)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), x.reshape(-1))
    stats = model.blocks[1].ff.last_stats
    assert loss.item() == pytest.approx((ce + 0.5 * stats.aux_loss + 0.1 * stats.z_loss).item(), rel=1e-5)
    assert model(x)[1] is None
    loss.backward()
    assert model.blocks[1].ff.router.proj.weight.grad is not None
    assert len(model.expert_load()) == 1


def test_hybrid_model_generates_and_loads_its_own_state_dict():
    from moe.model import build_model
    torch.manual_seed(0)
    moe_cfg = _moe(layers="all")
    a = build_model(CFG, moe_cfg)
    b = build_model(CFG, moe_cfg)
    b.load_state_dict(a.state_dict())
    out = a.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=4, temperature=0.0)
    assert out.shape == (1, 7)
    assert torch.equal(out, b.generate(torch.tensor([[1, 2, 3]]), max_new_tokens=4, temperature=0.0))


def test_parameter_count_separates_total_and_active_parameters():
    from moe.model import build_model, count_parameters
    dense = build_model(CFG)
    dense_count = count_parameters(dense)
    assert dense_count.total == dense_count.active == sum(p.numel() for p in dense.parameters())
    # 4 experts with half the hidden size, top-2: the active FFN matches the dense FFN exactly
    moe_cfg = _moe(layers="all", expert_hidden_dim=CFG["hidden_dim"] // 2)
    model = build_model(CFG, moe_cfg)
    count = count_parameters(model)
    assert count.total == sum(p.numel() for p in model.parameters())
    router = CFG["emb_dim"] * 4 * CFG["n_layers"]
    assert count.active == dense_count.total + router
    expert = 3 * CFG["emb_dim"] * CFG["hidden_dim"] // 2
    assert count.total - count.active == 2 * expert * CFG["n_layers"]
