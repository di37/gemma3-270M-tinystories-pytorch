"""Resume: training state round-trips, and a failed save never corrupts the last good one."""
import torch

from training.checkpoint import TrainingCheckpoint, TrainingState
from training.lr_schedule import build_lr_scheduler


def _state():
    model = torch.nn.Linear(4, 4)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    sched, _ = build_lr_scheduler(opt, 1e-4, 1e-5, 64, 640, 32)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    return model, opt, sched, scaler


def _train_a_bit(model, opt, sched, updates):
    for _ in range(updates):
        model(torch.randn(2, 4)).sum().backward()
        opt.step()
        opt.zero_grad()
        sched.step()


def test_roundtrip_restores_everything(tmp_path):
    model, opt, sched, scaler = _state()
    _train_a_bit(model, opt, sched, 5)
    path = tmp_path / "training_state.pt"
    TrainingCheckpoint(path).save(model, opt, sched, scaler, TrainingState(
        epoch=159, best_val_loss=2.5, train_loss_list=(3.0,), validation_loss_list=(3.1,)))
    m2, o2, s2, sc2 = _state()
    info = TrainingCheckpoint(path).load(m2, o2, s2, sc2)
    assert info == TrainingState(epoch=159, best_val_loss=2.5, train_loss_list=(3.0,), validation_loss_list=(3.1,))
    saved = torch.load(path, weights_only=False)     # file format unchanged: plain lists and numbers
    assert {k: saved[k] for k in ("epoch", "best_val_loss", "train_loss_list", "validation_loss_list")} == {
        "epoch": 159, "best_val_loss": 2.5, "train_loss_list": [3.0], "validation_loss_list": [3.1]}
    assert all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), m2.state_dict().values(), strict=True))
    assert o2.param_groups[0]["lr"] == opt.param_groups[0]["lr"]
    assert s2.last_epoch == sched.last_epoch
    _train_a_bit(model, opt, sched, 1)
    _train_a_bit(m2, o2, s2, 1)
    assert o2.param_groups[0]["lr"] == opt.param_groups[0]["lr"]   # schedule continues identically


def test_missing_file_means_fresh_start(tmp_path):
    model, opt, sched, scaler = _state()
    assert TrainingCheckpoint(tmp_path / "nope.pt").load(model, opt, sched, scaler) is None


def test_failed_save_keeps_previous_state(tmp_path, monkeypatch):
    import training.checkpoint as ck
    model, opt, sched, scaler = _state()
    path = tmp_path / "training_state.pt"
    TrainingCheckpoint(path).save(model, opt, sched, scaler, TrainingState(epoch=1, best_val_loss=9.0))
    good = path.read_bytes()

    def crash(obj, f, *a, **k):
        open(f, "wb").write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(ck.torch, "save", crash)
    try:
        TrainingCheckpoint(path).save(model, opt, sched, scaler, TrainingState(epoch=2, best_val_loss=8.0))
    except OSError:
        pass
    assert path.read_bytes() == good


def test_local_logger_appends_when_resuming(tmp_path):
    import json
    from core.run_logger import RunLogger
    log_path = tmp_path / "log.jsonl"
    with RunLogger(backend="local", log_path=log_path) as run:
        run.log({"a": 1}, step=1)
    with RunLogger(backend="local", log_path=log_path, resume=True) as run:
        run.log({"a": 2}, step=2)
    steps = [json.loads(line).get("step") for line in log_path.read_text().splitlines()]
    assert steps == [None, 1, None, 2]


def test_resume_restores_random_number_state(tmp_path):
    """Batches after a resume must be the ones an uninterrupted run would have drawn."""
    model, opt, sched, scaler = _state()
    path = tmp_path / "training_state.pt"
    torch.manual_seed(123)
    TrainingCheckpoint(path).save(model, opt, sched, scaler, TrainingState(epoch=5, best_val_loss=1.0))
    expected = torch.randint(0, 1000, (8,))
    torch.manual_seed(999)                       # a fresh process would start elsewhere
    m2, o2, s2, sc2 = _state()
    TrainingCheckpoint(path).load(m2, o2, s2, sc2)
    assert torch.equal(torch.randint(0, 1000, (8,)), expected)


def test_local_log_is_strict_json_for_infinite_values(tmp_path):
    import json
    from core.run_logger import RunLogger
    log_path = tmp_path / "log.jsonl"
    with RunLogger(backend="local", log_path=log_path) as run:
        run.log({"best_val_loss": float("inf"), "loss": 2.0}, step=1)
    strict = {"parse_constant": lambda c: (_ for _ in ()).throw(ValueError(c))}   # reject NaN / Infinity
    record = json.loads(log_path.read_text().splitlines()[1], **strict)
    assert record == {"step": 1, "best_val_loss": None, "loss": 2.0}
