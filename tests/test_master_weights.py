"""The CS336 mixed-precision scheme (Micikevicius et al. 2017): bf16 weights, fp32 master copy in the optimizer."""
import functools
import warnings

import pytest
import torch

from training.lr_schedule import build_lr_scheduler

ADAMW = functools.partial(torch.optim.AdamW, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.1, eps=1e-9)
STEPS = 30   # 30 Adam steps of ~1e-4 move a weight by ~3e-3: more than half the bf16 gap just below 1.0 (2^-9)


def _master(params, factory=ADAMW):
    from core.master_weights import MasterWeightOptimizer
    return MasterWeightOptimizer(params, factory)


def _train_scalar_weights(weight, optimizer, steps=STEPS):
    """Minimises sum(w * g) with a fixed positive gradient g (bf16-representable), so w only decreases."""
    grad = torch.full(weight.shape, 0.5)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        (weight.float() * grad).sum().backward()
        optimizer.step()


# ---------- the freeze, and the master copy that prevents it ----------

def test_bf16_master_moves_a_weight_of_one_like_fp32_while_bf16_pure_freezes_it():
    fp32 = torch.nn.Parameter(torch.ones(8))
    _train_scalar_weights(fp32, ADAMW([fp32]))
    assert (fp32 < 1.0 - 2.5e-3).all()                     # fp32 moved by ~3e-3

    master_w = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    opt = _master([master_w])
    _train_scalar_weights(master_w, opt)
    master = opt.master_weights[0]
    assert master.dtype == torch.float32
    torch.testing.assert_close(master, fp32.detach(), rtol=0, atol=1e-7)   # the fp32 copy follows fp32 exactly
    assert torch.equal(master_w.detach(), fp32.detach().to(torch.bfloat16))  # stored copy = fp32 result rounded
    assert (master_w < 1.0).all()

    pure_w = torch.nn.Parameter(torch.ones(8, dtype=torch.bfloat16))
    _train_scalar_weights(pure_w, ADAMW([pure_w]))
    assert (pure_w == 1.0).all()                            # every update rounded away: 30 steps, no change


def test_master_copy_is_what_keeps_small_updates():
    # Same bf16 weight, same gradients: with the master copy the updates accumulate, without it they vanish.
    with_master = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    without = torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
    _train_scalar_weights(with_master, _master([with_master]))
    _train_scalar_weights(without, ADAMW([without]))
    assert (with_master != 1.0).all() and (without == 1.0).all()


def test_float32_parameters_are_their_own_master():
    head = torch.nn.Parameter(torch.ones(3))                 # e.g. the fp32 value head next to a bf16 model
    body = torch.nn.Parameter(torch.ones(3, dtype=torch.bfloat16))
    opt = _master([body, head])
    assert opt.master_weights[1] is head and opt.master_weights[0] is not body
    _train_scalar_weights(head, opt)
    reference = torch.nn.Parameter(torch.ones(3))
    _train_scalar_weights(reference, ADAMW([reference]))
    torch.testing.assert_close(head.detach(), reference.detach(), rtol=0, atol=0)


# ---------- clipping on the fp32 master gradients ----------

def test_clipping_happens_on_fp32_master_grads():
    w = torch.nn.Parameter(torch.zeros(1000, dtype=torch.bfloat16))
    opt = _master([w])
    (w.float() * torch.linspace(-3, 3, 1000)).sum().backward()
    bf16_grad = w.grad.clone()
    norm = opt.clip_grad_norm_(1.0)
    master_grad = opt.master_weights[0].grad
    assert master_grad.dtype == torch.float32
    assert float(norm) == pytest.approx(float(bf16_grad.float().norm()), rel=1e-6)   # measured in fp32
    assert float(master_grad.norm()) == pytest.approx(1.0, rel=1e-5)                 # clipped in fp32
    assert torch.equal(w.grad, bf16_grad)                                           # bf16 grads untouched
    opt.step()
    assert opt.master_weights[0].grad is None        # the fp32 grad copy is freed after the update


def test_clip_function_dispatches_and_matches_torch_for_plain_optimizers():
    from core.precision import clip_grad_norm_
    a, b = torch.nn.Parameter(torch.zeros(5)), torch.nn.Parameter(torch.zeros(5))
    for p in (a, b):
        (p * torch.arange(5.0)).sum().backward()
    expected = torch.nn.utils.clip_grad_norm_([a], 1.0)
    assert torch.equal(clip_grad_norm_(ADAMW([b]), [b], 1.0), expected) and torch.equal(a.grad, b.grad)
    assert torch.equal(clip_grad_norm_(None, [b], 1.0), torch.nn.utils.clip_grad_norm_([a], 1.0))


def test_clipping_a_subset_uses_only_its_masters():
    lm = torch.nn.Parameter(torch.zeros(4, dtype=torch.bfloat16))
    head = torch.nn.Parameter(torch.zeros(4))
    opt = _master([{"params": [lm]}, {"params": [head], "lr": 1e-3}])
    (lm.float() * 10).sum().backward()
    (head * 0.1).sum().backward()
    assert float(opt.clip_grad_norm_(1.0, [lm])) == pytest.approx(20.0)
    assert float(opt.clip_grad_norm_(1.0, [head])) == pytest.approx(0.2)
    with pytest.raises(ValueError, match="not managed"):
        opt.clip_grad_norm_(1.0, [torch.nn.Parameter(torch.zeros(1))])


# ---------- learning-rate schedule ----------

def _lrs(optimizer, param, updates=40):
    scheduler, _ = build_lr_scheduler(optimizer, 1e-3, 1e-4, 8, updates, 1)
    lrs = []
    for _ in range(updates):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.zero_grad(set_to_none=True)
        param.float().sum().backward()
        optimizer.step()
        scheduler.step()
    return lrs


def test_lr_schedule_is_identical_across_modes():
    plain_w = torch.nn.Parameter(torch.ones(2))
    master_w = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
    opt = _master([master_w], functools.partial(torch.optim.AdamW, lr=1e-3))
    with warnings.catch_warnings():
        warnings.simplefilter("error")    # e.g. "lr_scheduler.step() before optimizer.step()"
        master_lrs = _lrs(opt, master_w)
    assert master_lrs == _lrs(torch.optim.AdamW([plain_w], lr=1e-3), plain_w)
    assert opt.inner.param_groups[0]["lr"] == opt.param_groups[0]["lr"]   # the inner optimizer uses it


# ---------- save and resume ----------

def _bf16_run(seed):
    from torch import nn
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(6, 6, bias=False), nn.Linear(6, 3)).to(torch.bfloat16)
    opt = _master(model.parameters(), functools.partial(torch.optim.AdamW, lr=1e-3))
    scheduler, _ = build_lr_scheduler(opt, 1e-3, 1e-4, 2, 20, 1)
    return model, opt, scheduler, torch.amp.GradScaler("cpu", enabled=False)


def _updates(model, opt, scheduler, inputs):
    for x in inputs:
        model(x).float().pow(2).mean().backward()
        opt.clip_grad_norm_(1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        scheduler.step()


def test_save_and_resume_in_bf16_master_continue_exactly(tmp_path):
    from training.checkpoint import TrainingCheckpoint, TrainingState
    gen = torch.Generator().manual_seed(0)
    inputs = [torch.randn(4, 6, generator=gen).to(torch.bfloat16) for _ in range(8)]
    model, opt, scheduler, scaler = _bf16_run(seed=0)
    _updates(model, opt, scheduler, inputs[:5])
    checkpoint = TrainingCheckpoint(tmp_path / "training_state.pt")
    checkpoint.save(model, opt, scheduler, scaler, TrainingState(epoch=4, best_val_loss=1.0))
    _updates(model, opt, scheduler, inputs[5:])

    model2, opt2, scheduler2, scaler2 = _bf16_run(seed=1)     # different initial weights
    assert checkpoint.load(model2, opt2, scheduler2, scaler2).epoch == 4
    _updates(model2, opt2, scheduler2, inputs[5:])
    for a, b in zip(opt.master_weights, opt2.master_weights, strict=True):
        assert torch.equal(a, b)                         # fp32 masters bit for bit
    for a, b in zip(model.parameters(), model2.parameters(), strict=True):
        assert a.dtype == torch.bfloat16 and torch.equal(a, b)
    state, state2 = opt.state_dict()["inner"]["state"], opt2.state_dict()["inner"]["state"]
    assert all(torch.equal(state[i]["exp_avg_sq"], state2[i]["exp_avg_sq"]) for i in state)
    assert opt.param_groups[0]["lr"] == opt2.param_groups[0]["lr"]


def test_state_dict_holds_the_masters_and_refuses_a_plain_optimizer_state():
    w = torch.nn.Parameter(torch.ones(3, dtype=torch.bfloat16))
    opt = _master([w])
    saved = opt.state_dict()
    assert set(saved) == {"inner", "master_weights"} and saved["master_weights"][0].dtype == torch.float32
    with pytest.raises(ValueError, match="bf16_master"):
        opt.load_state_dict(ADAMW([torch.nn.Parameter(torch.ones(3))]).state_dict())


GPU = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else None


@pytest.mark.skipif(GPU is None, reason="needs a GPU")
def test_masters_follow_the_model_to_its_device_after_construction():
    # PreTrainer builds the optimizer on the CPU and moves the model to the GPU later, as before.
    model = torch.nn.Linear(4, 4, bias=False).to(torch.bfloat16)
    opt = _master(model.parameters())
    model.to(GPU)                            # swaps the parameters' data; the objects stay the same
    model(torch.ones(2, 4, dtype=torch.bfloat16, device=GPU)).float().sum().backward()
    opt.step()
    assert opt.master_weights[0].device.type == GPU and opt.master_weights[0].dtype == torch.float32


def test_empty_parameter_list_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        _master([])


# ---------- memory per parameter ----------

def test_bytes_per_parameter_table():
    from core.precision import BYTES_PER_PARAMETER
    assert {k: v.total for k, v in BYTES_PER_PARAMETER.items()} == {"autocast": 16, "bf16_master": 16, "bf16_pure": 8}
    assert BYTES_PER_PARAMETER["bf16_master"].master == 4 and BYTES_PER_PARAMETER["bf16_pure"].adam_m == 2


@pytest.mark.parametrize("precision", ["autocast", "bf16_master", "bf16_pure"])
def test_measured_bytes_per_parameter_match_the_table(precision):
    from torch import nn

    from core.precision import BYTES_PER_PARAMETER, build_optimizer, measured_bytes_per_parameter, param_dtype_for
    dtype = param_dtype_for(precision, torch.float32)
    model = nn.Sequential(nn.Linear(16, 32, bias=False), nn.Linear(32, 8, bias=False)).to(dtype)
    opt = build_optimizer(precision, model.parameters(), ADAMW)
    x = torch.randn(4, 16).to(dtype)
    for _ in range(2):                       # after one update the Adam states exist; then gradients again
        opt.zero_grad(set_to_none=True)
        model(x).float().sum().backward()
        if _ == 0:
            opt.step()
    assert measured_bytes_per_parameter(model.parameters(), opt) == BYTES_PER_PARAMETER[precision].total
