"""Phase 6 artifact checks (used by scripts/check_phase6.sh).

    python scripts/phase6_checks.py facts ROOT    # RESUME_FACTS.md VERIFIED lines trace to JSON
    python scripts/phase6_checks.py readme ROOT   # README has a mermaid block and no TODO/TBD

RESUME_FACTS.md line format (one bullet per line):
    - **VERIFIED**: <claim> | source: <file>:<key>[, <file>:<key>...] | check: <command>
    - **UNVERIFIED**: <claim> | missing: <what would prove it>
Every standalone number in a VERIFIED claim must equal some cited value rounded to the decimals
printed (a trailing % means the value x 100; commas are thousands separators). Numbers inside
`backticks` and form names like 8-K / 10-Q are identifiers, not claims, and are skipped.
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from readme_numbers import get  # noqa: E402

NUM = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?(?![\w])")
IDENT = re.compile(r"`[^`]*`|\b\d+-[KQ]")


def claim_numbers(claim: str):
    for t in NUM.findall(IDENT.sub(" ", claim)):
        pct = t.endswith("%")
        t = t.rstrip("%").replace(",", "")
        yield t, pct


def matches(token: str, pct: bool, values) -> bool:
    dec = len(token.split(".")[1]) if "." in token else 0
    want = float(token)
    for v in values:
        x = v * 100 if pct else v
        if round(x, dec) == want or (dec == 0 and float(x) == want):
            return True
    return False


def check_facts(root: Path) -> list[str]:
    fails, n_ver, n_unv = [], 0, 0
    p = root / "RESUME_FACTS.md"
    if not p.exists():
        return ["RESUME_FACTS.md missing"]
    for ln, line in enumerate(p.read_text().splitlines(), 1):
        if line.startswith("- **UNVERIFIED**"):
            n_unv += 1
            if "| missing:" not in line:
                fails.append(f"RESUME_FACTS.md:{ln} UNVERIFIED line has no '| missing:'")
            continue
        if not line.startswith("- **VERIFIED**"):
            continue
        n_ver += 1
        parts = [s.strip() for s in line.split(" | ")]
        claim = parts[0].removeprefix("- **VERIFIED**:").strip()
        src = next((s[len("source:"):] for s in parts if s.startswith("source:")), "")
        chk = next((s[len("check:"):].strip() for s in parts if s.startswith("check:")), "")
        if not src.strip():
            fails.append(f"RESUME_FACTS.md:{ln} VERIFIED line names no source")
            continue
        m = re.search(r"\bscripts/check_\w+\.sh\b", chk)
        if not m or not (root / m.group(0)).exists():
            fails.append(f"RESUME_FACTS.md:{ln} VERIFIED line names no existing check command: '{chk}'")
        values = []
        for ref in (r.strip().strip("`") for r in re.split(r",\s*(?=[\w./-]+\.json:)", src)):
            f, _, key = ref.partition(":")
            fp = root / f
            if not fp.is_file():
                fails.append(f"RESUME_FACTS.md:{ln} cited file does not exist: {f}")
                continue
            try:
                v = get(json.loads(fp.read_text()), key)
            except KeyError as e:
                fails.append(f"RESUME_FACTS.md:{ln} missing key {key} in {f} ({e})")
                continue
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                values.append(v)
        for tok, pct in claim_numbers(claim):
            if not matches(tok, pct, values):
                fails.append(f"RESUME_FACTS.md:{ln} number {tok}{'%' if pct else ''} not in cited JSON")
    if not 5 <= n_ver + n_unv <= 10:
        fails.append(f"RESUME_FACTS.md has {n_ver + n_unv} tagged bullets, want 5-10")
    if not fails:
        print(f"ok: RESUME_FACTS.md {n_ver} VERIFIED bullets trace to JSON keys, {n_unv} UNVERIFIED")
    return fails


def check_readme(root: Path) -> list[str]:
    text = (root / "README.md").read_text()
    fails = []
    if "```mermaid" not in text:
        fails.append("README has no mermaid block")
    for ln, line in enumerate(text.splitlines(), 1):
        if re.search(r"\b(TODO|TBD)\b", line):
            fails.append(f"README.md:{ln} contains TODO/TBD: {line.strip()[:80]}")
    if not fails:
        print("ok: README has a mermaid block and no TODO/TBD")
    return fails


if __name__ == "__main__":
    what, root = sys.argv[1], Path(sys.argv[2])
    fails = {"facts": check_facts, "readme": check_readme}[what](root)
    for f in fails:
        print(f"FAIL: {f}")
    sys.exit(1 if fails else 0)
