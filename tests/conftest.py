"""Shared test settings."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import pytest

from energy_anomaly_detection.utils import cpu_guard


@pytest.fixture(autouse=True)
def own_cpu_state(tmp_path_factory, monkeypatch):
    """Never read or change what is known about the CPU of this computer."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("state")))
    monkeypatch.delenv("ENERGY_ALL_CPUS", raising=False)
    monkeypatch.setenv(cpu_guard.TESTED, "")  # Restored after a test that sets it
    monkeypatch.setattr(cpu_guard, "before_run", lambda: None)
