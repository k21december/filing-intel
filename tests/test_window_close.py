"""scripts/window_close.sh under env -i with aws stubbed: disables the rule, end = min(now, deadline)."""
import json
import os
import subprocess

from conftest import ROOT

STUB = """#!/bin/bash
echo "$*" >> {d}/aws_calls
case "$*" in *describe-rule*) cat {d}/rule_state ;; *disable-rule*) echo DISABLED > {d}/rule_state ;; esac
"""


def run(tmp_path, start, deadline):
    aws = tmp_path / "aws"
    aws.write_text(STUB.format(d=tmp_path)); aws.chmod(0o755)
    (tmp_path / "rule_state").write_text("ENABLED\n")
    tfv = tmp_path / "tfv.json"
    tfv.write_text(json.dumps({"window_start_utc": start, "deadline_utc": deadline}))
    env = {"HOME": os.environ["HOME"], "PATH": "/usr/bin:/bin", "FI_AWS": str(aws),
           "FI_STATE": str(tmp_path / "state"), "FI_TFVARS": str(tfv)}
    return subprocess.run(["env", "-i", *[f"{k}={v}" for k, v in env.items()], "/bin/bash",
                           str(ROOT / "scripts" / "window_close.sh")], capture_output=True, text=True)


def test_past_window_ends_at_deadline(tmp_path):
    r = run(tmp_path, "2026-01-05T13:00:00Z", "2026-01-05T23:55:00Z")
    assert r.returncode == 0, r.stderr
    d = json.loads((tmp_path / "state" / "window_done").read_text())
    assert d["window_end_utc"] == "2026-01-05T23:55:00Z" and d["rule_state"] == "DISABLED"
    assert "disable-rule" in (tmp_path / "aws_calls").read_text()


def test_not_started_fails_but_still_disables(tmp_path):
    r = run(tmp_path, "2099-01-05T13:00:00Z", "2099-01-05T23:55:00Z")
    assert r.returncode != 0 and not (tmp_path / "state" / "window_done").exists()
    assert (tmp_path / "rule_state").read_text().strip() == "DISABLED"
