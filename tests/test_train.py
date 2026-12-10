"""End-to-end checks of the training loop on the committed fixtures."""

from __future__ import annotations

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from step_up import train as train_module
from step_up.train import TrainConfig, train


def _tiny_config(qm9_path: Path, tmp_path: Path, **overrides) -> TrainConfig:
    # (0.6, 0.2, 0.2) with split_seed 0 puts 11 / 4 / 5 of the 20 fixture rows in
    # train / val / test.
    fields = {
        "dataset_path": str(qm9_path),
        "dataset_source": "smiles",
        "split_ratios": (0.6, 0.2, 0.2),
        "n_layers": 1,
        "d_model": 32,
        "d_ffn": 64,
        "n_head": 4,
        "epochs": 1,
        "batch_size": 4,
        "eval_batch_size": 4,
        "device": "cpu",
        "output_dir": str(tmp_path / "run"),
    }
    return TrainConfig(**{**fields, **overrides})


def test_train_writes_checkpoint_and_test_metrics(qm9_path, tmp_path) -> None:
    result = train(_tiny_config(qm9_path, tmp_path))
    assert result["best_epoch"] == 1
    assert math.isfinite(result["best_val_dmae"])
    assert (tmp_path / "run" / "best.pt").exists()
    metrics = json.loads((tmp_path / "run" / "test_metrics.json").read_text())
    assert math.isfinite(metrics["test_dmae"])
    assert metrics["best_epoch"] == 1


def test_train_rejects_empty_val_split(qm9_path, tmp_path) -> None:
    with pytest.raises(ValueError, match="Empty train or val split"):
        train(_tiny_config(qm9_path, tmp_path, split_ratios=(1.0, 0.0, 0.0)))


def test_epoch_with_every_batch_skipped_reports_nan() -> None:
    class NaNModel(torch.nn.Module):
        def forward(self, **batch):
            nan = torch.tensor(math.nan)
            return SimpleNamespace(loss=nan, cdist_mae=nan)

    loader = [{"node_mask": torch.ones(1, 3)}] * 2
    loss, dmae = train_module._run_epoch(NaNModel(), loader, None, "cpu", {"step": 0}, 1e-3, 1, 0)
    assert math.isnan(loss)
    assert math.isnan(dmae)


def test_train_fails_without_a_finite_validation_epoch(qm9_path, tmp_path, monkeypatch) -> None:
    real_run_epoch = train_module._run_epoch

    def nan_validation(model, loader, optimizer, *args, **kwargs):
        if optimizer is None:
            return math.nan, math.nan
        return real_run_epoch(model, loader, optimizer, *args, **kwargs)

    monkeypatch.setattr(train_module, "_run_epoch", nan_validation)
    with pytest.raises(RuntimeError, match="No epoch produced a finite validation D-MAE"):
        train(_tiny_config(qm9_path, tmp_path))
    assert not (tmp_path / "run" / "best.pt").exists()
    assert not (tmp_path / "run" / "test_metrics.json").exists()


def test_interrupted_run_resumes_to_the_same_result(qm9_path, tmp_path, monkeypatch) -> None:
    full = train(_tiny_config(qm9_path, tmp_path / "full", epochs=3))

    real_run_epoch = train_module._run_epoch
    calls = {"n": 0}

    def killed_in_epoch_two(model, loader, optimizer, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:  # train, val of epoch 1, then die in epoch 2's training
            raise KeyboardInterrupt
        return real_run_epoch(model, loader, optimizer, *args, **kwargs)

    config = _tiny_config(qm9_path, tmp_path / "resumed", epochs=3)
    monkeypatch.setattr(train_module, "_run_epoch", killed_in_epoch_two)
    with pytest.raises(KeyboardInterrupt):
        train(config)
    monkeypatch.setattr(train_module, "_run_epoch", real_run_epoch)
    resumed = train(config)

    assert [h["epoch"] for h in resumed["history"]] == [1, 2, 3]
    for a, b in zip(full["history"], resumed["history"], strict=True):
        assert a == pytest.approx(b)
    assert resumed["test_dmae"] == pytest.approx(full["test_dmae"])

    # Finished runs are not retrained, and a changed config is refused.
    again = train(config)
    assert again["test_dmae"] == pytest.approx(full["test_dmae"])
    with pytest.raises(ValueError, match="different config"):
        train(_tiny_config(qm9_path, tmp_path / "resumed", epochs=4))


def test_lr_schedule_matches_the_paper_setting() -> None:
    """`linear` is HuggingFace's warmup-then-decay, which ReBind's script requests."""
    total, warmup, base = 100, 10, 9e-5
    linear = [train_module._lr_at_step(s, total, warmup, base, "linear") for s in range(total + 1)]
    assert linear[0] == 0.0
    assert linear[warmup] == pytest.approx(base)
    assert linear[warmup + (total - warmup) // 2] == pytest.approx(base / 2)
    assert linear[total] == pytest.approx(0.0)
    assert all(a >= b for a, b in zip(linear[warmup:], linear[warmup + 1 :], strict=False))

    cosine = [train_module._lr_at_step(s, total, warmup, base, "cosine") for s in range(total + 1)]
    assert cosine[warmup] == pytest.approx(base)
    assert cosine[total] == pytest.approx(0.0, abs=1e-12)

    # An unknown name is rejected at config load, and by the helper itself.
    with pytest.raises(ValueError, match="Unknown lr_schedule"):
        TrainConfig(dataset_path="x.csv", dataset_source="sdf", lr_schedule="triangular")
    with pytest.raises(ValueError, match="Unknown lr_schedule"):
        train_module._lr_at_step(warmup + 1, total, warmup, base, "triangular")


def test_drop_last_keeps_a_partial_batch_rather_than_training_on_nothing(
    qm9_path, tmp_path, capsys
) -> None:
    config = _tiny_config(qm9_path, tmp_path, batch_size=64, eval_batch_size=64)
    assert config.drop_last, "ReBind's script drops the last partial batch"
    result = train(config)
    assert result["best_epoch"] == 1
    assert "keeping the partial batch" in capsys.readouterr().out
