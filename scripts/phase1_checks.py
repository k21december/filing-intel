"""Structured checks for scripts/check_phase1.sh. Each prints 'FAIL: <reason>' and exits 1.

Kept separate from the bash gate so --self-test can run the very same checks
against planted broken inputs.
"""
import gzip
import json
import sys
from pathlib import Path

# Literal list, deliberately not edgar_feed.ALLOWED_FORMS: a regression that
# widens the code's allowlist must not also widen the check.
ALLOWED = {"8-K", "8-K/A", "10-Q", "10-Q/A"}
RESOURCES = ["lambda filing-intel-scorer", "rule filing-intel-schedule", "ecr filing-intel",
             "role filing-intel-lambda", "loggroup /aws/lambda/filing-intel-scorer"]


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def forms(root):
    sys.path.insert(0, root)
    from stream import edgar_feed

    for f in sorted(Path(root, "tests", "fixtures").glob("*.atom")):
        for ev in edgar_feed.parse_feed(f.read_bytes()):
            if ev["form"] not in ALLOWED:
                fail(f"form filter let {ev['form']!r} through ({f.name} {ev['accession']})")
    print("ok: fixture feeds yield only 8-K/10-Q events")


def objects(d):
    files = sorted(Path(d).iterdir())
    if not files:
        fail("no S3 objects sampled")
    for f in files:
        try:
            text = gzip.decompress(f.read_bytes()).decode("utf-8")
        except Exception as e:
            fail(f"object {f.name} is not gzip utf-8 text: {e.__class__.__name__}")
        printable = sum(c.isprintable() or c.isspace() for c in text[:5000]) / max(1, len(text[:5000]))
        if len(text.strip()) < 200 or printable < 0.95:
            fail(f"object {f.name} doesn't decompress to filing text ({len(text)} chars)")
    print(f"ok: {len(files)} sampled objects are gzip text")


def stream_run(path):
    p = Path(path)
    if not p.exists():
        fail(f"{path} missing")
    r = json.loads(p.read_text())
    for k in ("events_published", "objects_written"):
        if not isinstance(r.get(k), int) or r[k] < 1:
            fail(f"stream_run.json {k}={r.get(k)!r}, need >= 1")
    print(f"ok: stream_run events_published={r['events_published']} objects_written={r['objects_written']}")


def destroy_log(path):
    p = Path(path)
    if not p.exists():
        fail(f"{path} missing")
    sections, cur = {}, None
    for line in p.read_text().splitlines():
        if line.startswith("== ") and line.endswith(" =="):
            cur = sections.setdefault(line.strip("= "), [])
        elif cur is not None:
            cur.append(line.strip())
    want = {"BEFORE DESTROY": "present", "AFTER DESTROY": "absent", "AFTER UP": "present"}
    for sec, state in want.items():
        if sec not in sections:
            fail(f"destroy log has no '== {sec} ==' section")
        for res in RESOURCES:
            if f"{res}: {state}" not in sections[sec]:
                fail(f"destroy log {sec}: '{res}' not shown {state}")
    if "MAKE DESTROY EXIT 0" not in p.read_text() or "MAKE UP EXIT 0" not in p.read_text():
        fail("destroy log doesn't show make destroy and make up exiting 0")
    print("ok: destroy log shows every resource present -> absent -> present")


def synth_log(path):
    """Well-formed log for --self-test plants (not used for the real gate)."""
    lines = []
    for sec, state in (("BEFORE DESTROY", "present"), ("AFTER DESTROY", "absent"), ("AFTER UP", "present")):
        lines += [f"== {sec} =="] + [f"{r}: {state}" for r in RESOURCES]
        if sec == "BEFORE DESTROY":
            lines.append("MAKE DESTROY EXIT 0")
        if sec == "AFTER DESTROY":
            lines.append("MAKE UP EXIT 0")
    Path(path).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    {"synth_log": synth_log, "forms": forms, "objects": objects, "stream_run": stream_run,
     "destroy_log": destroy_log}[sys.argv[1]](sys.argv[2])
