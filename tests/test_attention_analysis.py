"""Per-head attention maps captured without changing the model, plots, Q/K/V histograms, the CLI."""
import pytest
import torch
from alignment_fixtures import TINY_CONFIG, tiny_model
from analysis_fixtures import load_script, write_checkpoints, write_model_config

IDS = torch.tensor([[464, 3290, 373, 257, 1310, 13, 383, 3290, 2497, 284, 711, 287, 262, 3952, 13, 50256] * 3])


def _layer_outputs(model, ids):
    """What every attention module returns in a normal forward pass (forward hooks)."""
    outputs, hooks = [], [b.att.register_forward_hook(lambda m, a, out: outputs.append(out.detach()))
                          for b in model.blocks]
    with torch.no_grad():
        model(ids)
    for h in hooks:
        h.remove()
    return outputs


def test_captured_weights_reproduce_every_attention_output():
    from analysis.attention import capture_attention
    model = tiny_model().eval()
    maps = capture_attention(model, IDS)
    assert [m.attn_type for m in maps] == TINY_CONFIG["layer_types"]
    for layer_map, att_out, block in zip(maps, _layer_outputs(model, IDS), model.blocks, strict=True):
        att = block.att
        values = layer_map.values.repeat_interleave(att.group_size, dim=1)
        context = (layer_map.weights @ values).transpose(1, 2).reshape(IDS.size(0), IDS.size(1), att.d_out)
        torch.testing.assert_close(att.out_proj(context), att_out, rtol=1e-5, atol=1e-5)


def test_weights_are_causal_rows_that_sum_to_one_and_local_layers_respect_the_window():
    from analysis.attention import capture_attention
    model = tiny_model().eval()
    maps = capture_attention(model, IDS)
    t, window = IDS.size(1), TINY_CONFIG["sliding_window"]
    i, j = torch.meshgrid(torch.arange(t), torch.arange(t), indexing="ij")
    for m in maps:
        assert m.weights.shape == (1, TINY_CONFIG["n_heads"], t, t)
        torch.testing.assert_close(m.weights.sum(-1), torch.ones(1, TINY_CONFIG["n_heads"], t))
        assert (m.weights[..., j > i] == 0).all()
        far = (i - j) >= window
        assert (m.weights[..., far] == 0).all() == (m.attn_type == "sliding_attention")


def test_capture_leaves_the_model_unchanged():
    from analysis.attention import capture_attention
    model = tiny_model().eval()
    before = model(IDS)[0]
    capture_attention(model, IDS)
    assert all(not b.att._forward_pre_hooks for b in model.blocks)
    torch.testing.assert_close(model(IDS)[0], before)


def test_attention_distance_is_bounded_by_the_window_on_local_layers():
    from analysis.attention import capture_attention, mean_attention_distance
    maps = capture_attention(tiny_model().eval(), IDS)
    distances = [mean_attention_distance(m) for m in maps]
    assert all(0 <= d for d in distances)
    assert distances[0] < TINY_CONFIG["sliding_window"]


def test_plots_write_one_png_per_layer_and_a_comparison(tmp_path):
    from analysis.attention import capture_attention
    from analysis.plots import save_attention_figures
    maps = capture_attention(tiny_model().eval(), IDS[:, :12])
    tokens = [f"t{i}" for i in range(12)]
    written = save_attention_figures(maps, tokens, tmp_path)
    names = sorted(p.name for p in written)
    assert names == ["layer00_sliding_attention.png", "layer01_full_attention.png", "local_vs_global.png"]
    assert all(p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n" for p in written)


def test_qkv_histograms_go_to_the_logger(tmp_path):
    from analysis.attention import capture_attention, log_qkv_histograms

    class Recorder:
        def __init__(self):
            self.calls = []

        def log_histogram(self, name, values, step):
            self.calls.append((name, tuple(values.shape), step))

    maps = capture_attention(tiny_model().eval(), IDS)
    rec = Recorder()
    log_qkv_histograms(rec, maps, step=0)
    assert [c[0] for c in rec.calls] == [f"layer{i:02d}_{kind}/{x}" for i, kind in
                                         enumerate(["sliding_attention", "full_attention"]) for x in "qkv"]


@pytest.mark.parametrize("extra", [[], ["--logger", "tensorboard"]])
def test_visualize_attention_script(tmp_path, capsys, extra):
    _, paths = write_checkpoints(tmp_path)
    script = load_script("visualize_attention.py")
    out_dir = tmp_path / "maps"
    script.main(["--checkpoint", str(paths["sft"]), "--model_config", str(write_model_config(tmp_path)),
                 "--device", "cpu", "--prompt", "Once upon a time, there was a dog.",
                 "--out_dir", str(out_dir)] + extra)
    printed = capsys.readouterr().out
    assert (out_dir / "local_vs_global.png").exists() and (out_dir / "layer00_sliding_attention.png").exists()
    assert "mean distance" in printed
    assert (out_dir / "tensorboard").exists() == bool(extra)
