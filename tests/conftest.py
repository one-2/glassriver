import pytest

from glassriver import config, ledger, serving
from gpuq import runner


@pytest.fixture(autouse=True)
def temporary_ledger(tmp_path, monkeypatch):
    """No test reads or writes the real shared spend ledger."""
    path = tmp_path / "shared" / ledger.SHARED_NAME
    monkeypatch.setattr(ledger, "shared_path", lambda: path)
    monkeypatch.setattr(ledger, "_budgets", {})
    return path


@pytest.fixture
def cfg(tmp_path):
    c = config.load()
    c["db"] = tmp_path / "g.sqlite"
    c["work_db"] = tmp_path / "work" / "work.sqlite"
    c["source_cache"] = tmp_path / "src"
    c["export"] = tmp_path / "results.json"
    return c


@pytest.fixture(autouse=True)
def no_real_gpu_status(tmp_path, monkeypatch):
    """No test reads the live gpu/STATUS.json (its policy would add a `priority` field to request bodies)."""
    missing = tmp_path / "no-status.json"
    monkeypatch.setattr(serving, "STATUS_FILE", missing)
    monkeypatch.setattr(runner, "STATUS_FILE", missing)
