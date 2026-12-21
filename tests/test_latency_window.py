"""scripts/latency_window.sh under `env -i HOME PATH=/usr/bin:/bin` with aws/terraform stubbed."""
import json
import os
import signal
import subprocess
import time

from conftest import ROOT

SCRIPT = ROOT / "scripts" / "latency_window.sh"
STUB = """#!/bin/bash
echo "$*" >> {d}/aws_calls
case "$*" in
  *describe-rule*) cat {d}/rule_state 2>/dev/null || echo ENABLED ;;
  *disable-rule*) echo DISABLED > {d}/rule_state ;;
  *enable-rule*) echo ENABLED > {d}/rule_state ;;
  *list-objects-v2*) n=$(cat {d}/n 2>/dev/null || echo 0); echo $((n+1)) > {d}/n; echo $n ;;
esac
"""


def setup(tmp_path):
    aws = tmp_path / "aws"
    aws.write_text(STUB.format(d=tmp_path))
    aws.chmod(0o755)
    tfv = tmp_path / "tfvars.json"
    tfv.write_text(json.dumps({"image_tag": "x", "memory_mb": 1536, "deadline_utc": "", "window_start_utc": ""}))
    env = {"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin", "FI_AWS": str(aws), "FI_TF": "/bin/true",
           "FI_STATE": str(tmp_path / "state"), "FI_TFVARS": str(tfv), "POLL_S": "1"}
    return env, tfv


def run(env, **kw):
    return subprocess.Popen(["env", "-i", *[f"{k}={v}" for k, v in {**env, **kw}.items()],
                             "/bin/bash", str(SCRIPT)], start_new_session=True)


def test_window_stops_at_target_and_disables(tmp_path):
    env, tfv = setup(tmp_path)
    start = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    assert run(env, START_UTC=start, TARGET="3", HOURS="1").wait(timeout=60) == 0
    done = json.loads((tmp_path / "state" / "window_done").read_text())
    assert done["reason"] == "target" and done["scored_count"] == 3
    assert done["rule_state"] == "DISABLED" and done["started"] == 1
    v = json.loads(tfv.read_text())
    assert v["window_start_utc"] == start and v["deadline_utc"] > start
    calls = (tmp_path / "aws_calls").read_text()
    assert calls.index("enable-rule") < calls.rindex("disable-rule")
    assert "latency_window.log" in os.listdir(tmp_path / "state" / "logs")


def test_hours_capped_at_72(tmp_path):
    env, tfv = setup(tmp_path)
    p = run(env, START_UTC="2026-01-05T13:00:00Z", HOURS="500", TARGET="1")
    assert p.wait(timeout=60) == 0
    v = json.loads(tfv.read_text())
    assert v["deadline_utc"] == "2026-01-08T13:00:00Z"  # start + 72 h, not 500 h


def test_kill_before_start_still_disables(tmp_path):
    env, _ = setup(tmp_path)
    p = run(env, START_UTC="2099-01-01T13:00:00Z")
    log = tmp_path / "state" / "logs" / "latency_window.log"
    for _ in range(100):
        if log.exists() and "armed" in log.read_text():
            break
        time.sleep(0.1)
    os.killpg(p.pid, signal.SIGTERM)
    p.wait(timeout=30)
    done = json.loads((tmp_path / "state" / "window_done").read_text())
    assert done["reason"] == "signal" and done["started"] == 0 and done["rule_state"] == "DISABLED"
