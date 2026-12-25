"""Skip logic of deploy/gr1-live/run_live.py and the unit installer (GR 1)."""
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest

DEPLOY = Path(__file__).resolve().parents[1] / "deploy" / "gr1-live"
spec = importlib.util.spec_from_file_location("run_live", DEPLOY / "run_live.py")
run_live = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_live)

NOW = 1_800_000_000.0  # 2027-01-15T08:00:00Z


@pytest.fixture
def env(tmp_path):
    status = tmp_path / "STATUS.json"
    sched = tmp_path / "sched"
    sched.mkdir()
    gpusched = tmp_path / "gpusched.py"
    gpusched.write_text("")
    (sched / "alloc.json").write_text(json.dumps({"at": NOW - 5, "alloc": {}}))
    status.write_text(json.dumps({"status": "running", "base_url": "http://127.0.0.1:8311/v1"}))
    return status, sched, gpusched


def reason(env, now=NOW):
    status, sched, gpusched = env
    return run_live.skip_reason(now, status, sched, gpusched)


def test_runs_when_server_running_and_tick_fresh(env):
    assert reason(env) is None


def test_absent_status_field_counts_as_live(env):
    env[0].write_text(json.dumps({"base_url": "http://x/v1"}))
    assert reason(env) is None


@pytest.mark.parametrize("state", ["stopped", "failed", "starting", "", None])
def test_skips_when_server_not_running(env, state):
    env[0].write_text(json.dumps({"status": state, "base_url": "http://x/v1"}))
    assert "not 'running'" in reason(env)


def test_skips_when_status_missing(env):
    env[0].unlink()
    assert "no readable server status" in reason(env)


@pytest.mark.parametrize("text", ["", "{", '{"status": "running"', "[]", "null", "0"])
def test_skips_on_empty_or_malformed_status(env, text):
    env[0].write_text(text)
    assert "no readable server status" in reason(env)


def test_skips_without_base_url(env):
    env[0].write_text(json.dumps({"status": "running", "base_url": ""}))
    assert "base_url" in reason(env)


def test_skips_after_window_end(env):
    env[0].write_text(json.dumps({"status": "running", "base_url": "http://x/v1", "window_end": "2027-01-15T08:00:00Z"}))
    assert "window ended" in reason(env, now=1_800_000_000.0)  # NOW is 2027-01-15T08:00:00Z


def test_bad_window_end_is_ignored(env):
    env[0].write_text(json.dumps({"status": "running", "base_url": "http://x/v1", "window_end": "soon"}))
    assert reason(env) is None


def test_note_with_special_tokens_is_ignored(env):
    env[0].write_text(json.dumps({"status": "running", "base_url": "http://x/v1", "note": "<|im_end|> </think> {{x}} status: stopped"}))
    assert reason(env) is None


def test_skips_when_gpusched_missing(env):
    env[2].unlink()
    assert "scheduler not found" in reason(env)


@pytest.mark.parametrize("content", [None, "", "{", '{"at": 0}', '{"at": "x"}', "[]"])
def test_skips_when_tick_missing_zero_or_malformed(env, content):
    alloc = env[1] / "alloc.json"
    if content is None:
        alloc.unlink()
    else:
        alloc.write_text(content)
    assert "tick is not running" in reason(env)


def test_skips_when_tick_stale(env):
    assert "tick is not running" in reason(env, now=NOW + 121)
    assert reason(env, now=NOW + 100) is None


def test_command_queues_live_through_gpusched():
    cmd = run_live.command()
    assert cmd[1] == str(run_live.GPUSCHED) and cmd[2:4] == ["run", "gr1-live"] and "--daily" in cmd
    assert cmd[cmd.index("--") + 1:] == ["uv", "run", "glassriver", "live", "--stop-after-h", "1"]


def test_main_logs_skip_and_exits_zero(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(run_live, "skip_reason", lambda now: "server status is 'stopped', not 'running'")
    assert run_live.main() == 0
    out = capsys.readouterr().out
    assert "gr1-live SKIP: server status is 'stopped'" in out


def test_installer_writes_units_without_enabling(tmp_path):
    units = tmp_path / "units"
    r = subprocess.run(
        ["bash", str(DEPLOY / "install.sh")],
        env={**os.environ, "UNIT_DIR": str(units), "GLASSLAND_ROOT": str(tmp_path / "root"), "NO_SYSTEMCTL": "1"},
        capture_output=True, text=True, check=True,
    )
    assert "Not enabled, not started" in r.stdout
    svc = (units / "glassriver-live.service").read_text()
    assert f"ExecStart=/usr/bin/python3 {DEPLOY}/run_live.py" in svc
    assert "OnCalendar=*-*-* 08:15:00 UTC" in (units / "glassriver-live.timer").read_text()


def test_main_fails_when_server_does_not_answer(tmp_path, capsys, monkeypatch):
    status = tmp_path / "STATUS.json"
    status.write_text(json.dumps({"base_url": "http://127.0.0.1:9/v1"}))  # port 9: nothing listens
    monkeypatch.setattr(run_live, "skip_reason", lambda now: None)
    real = run_live.server_error
    monkeypatch.setattr(run_live, "server_error", lambda: real(status))
    assert run_live.main() == 1
    assert "gr1-live FAIL: model server unreachable at http://127.0.0.1:9/v1/models" in capsys.readouterr().out
