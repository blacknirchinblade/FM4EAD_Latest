"""Shared test settings."""

__author__ = "Ganesh"
__affiliation__ = "Edge Intelligence Lab, IISc"

import pytest


@pytest.fixture(autouse=True)
def own_cpu_state(tmp_path_factory, monkeypatch):
    """Never read or change what is known about the CPU of this computer."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path_factory.mktemp("state")))
    monkeypatch.delenv("ENERGY_ALL_CPUS", raising=False)
