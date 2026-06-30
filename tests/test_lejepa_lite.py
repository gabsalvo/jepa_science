"""Smoke test: the LeJEPA-lite training loop runs end-to-end on CPU.

Uses synthetic data (no CIFAR-10 download), so CI can exercise the full step --
encoder forward, SIGReg + prediction loss, backward, optimizer, probe -- without
a GPU or network access.
"""
import math

from lejepa_lite import smoke_run


def test_smoke_run_cpu():
    hist = smoke_run(device="cpu")
    assert len(hist.sigreg) == 2  # two epochs logged
    # Every logged quantity is a finite number (no NaNs/inf from the loss path).
    for value in hist.sigreg + hist.pred + hist.cond_number + hist.probe_acc:
        assert math.isfinite(value)
    assert hist.final_proj is not None and hist.final_proj.shape[1] == 16
