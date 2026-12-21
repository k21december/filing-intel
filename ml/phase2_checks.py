"""Structured checks for scripts/check_phase2.sh. Each prints 'FAIL: <reason>' and exits 1.

    python -m ml.phase2_checks <check> <root>
"""
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
P2 = "results/phase2"


def fail(msg):
    print(f"FAIL: {msg}")
    sys.exit(1)


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(root, name):
    p = Path(root, P2, name)
    if not p.exists():
        fail(f"missing {P2}/{name}")
    return json.loads(p.read_text())


def inputs(root):
    from ml.metrics import predictions_csv
    m = load(root, "inputs_manifest.json")["predictions_csv"]
    p = predictions_csv(Path(root))
    got = sha256(p)
    if got != m["sha256"]:
        fail(f"inputs_manifest sha256 mismatch for {p}: {got[:12]} != {m['sha256'][:12]}")
    print(f"ok: predictions.csv sha256 {got[:12]} matches inputs_manifest ({p})")


def _cmp(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b):
            return [f"{path}: keys differ {sorted(set(a) ^ set(b))}"]
        return [e for k in a for e in _cmp(a[k], b[k], f"{path}.{k}")]
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path}: length {len(a)} != {len(b)}"]
        return [e for i, (x, y) in enumerate(zip(a, b)) for e in _cmp(x, y, f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if abs(a - b) <= 1e-6 else [f"{path}: committed {b} != recomputed {a}"]
    return [] if a == b else [f"{path}: committed {b!r} != recomputed {a!r}"]


def metrics(root):
    from ml.metrics import compute
    got = compute(Path(root))
    errs = _cmp(got, load(root, "metrics.json"))
    if errs:
        fail("metrics.json does not recompute: " + "; ".join(errs[:3]))
    b = got["task_b"]
    if b["leakage_violations"] != 0:
        fail(f"leakage: {b['leakage_violations']} rows with source accepted_ts >= cutoff_ts")
    print(f"ok: metrics.json recomputes (task_a macro_f1={got['task_a']['macro_f1']}, "
          f"task_b auc={b['auc']} vs xgb {b['xgb_auc_same_rows']} on {b['n_scored']} rows); 0 leakage violations")


def leakage(root):
    # Independent of metrics.py's count: plain row-by-row comparison.
    import pandas as pd
    from ml.metrics import join_xgb
    j = join_xgb(Path(root))
    bad = [r.src_accession for r in j.itertuples()
           if not (pd.Timestamp(r.src_accepted_ts) < pd.Timestamp(r.cutoff_ts_src))]
    if bad:
        fail(f"leakage: {len(bad)} rows with source accepted_ts >= cutoff_ts (e.g. {bad[0]})")
    if (j["src_accession"] == j["leaky_accession"]).any():
        fail("leakage: a headline input is the cutoff release itself")
    print(f"ok: all {len(j)} task (b) inputs accepted strictly before cutoff_ts")


def folds(root):
    import pandas as pd
    f = load(root, "folds.json")
    b = pd.read_csv(Path(root, P2, "task_b_predictions.csv.gz"))
    for kind, col, need in (("text", "fold", "p_text"), ("fusion", "fusion_fold", "p_fusion"),
                            ("leaky", "leaky_fold", "p_leaky")):
        spec = {x["fold"]: x for x in f[kind]}
        rows = b[b[need].notna()]
        for r in rows[[col, "test_year"]].drop_duplicates().itertuples(index=False):
            fd, y = spec.get(r[0]), int(r[1])
            if fd is None:
                fail(f"fold manifest: {kind} fold {r[0]!r} not in folds.json")
            if y not in fd["scored_test_years"]:
                fail(f"fold manifest: {kind} fold {fd['fold']} scores year {y} not listed")
            if fd["train_test_years"] and max(fd["train_test_years"]) >= y:
                fail(f"fold manifest: {kind} fold {fd['fold']} trains on test_year "
                     f"{max(fd['train_test_years'])} >= scored year {y}")
    print("ok: no fold trains on its scored year or later (text, fusion, leaky)")


def task_a(root):
    import pandas as pd
    from ml.masking import mask
    classes = load(root, "task_a_classes.json")["classes"]
    a = pd.read_csv(Path(root, P2, "task_a_predictions.csv.gz"))
    missing = set(classes) - set(a.loc[a["split"] == "test", "label"])
    if missing:
        fail(f"task_a test classes missing: {sorted(missing)}")
    n = 0
    with gzip.open(Path(root, P2, "task_a_text_sample.jsonl.gz"), "rt") as fh:
        for line in fh:
            r = json.loads(line)
            n += 1
            if mask(r["text"]) != r["text"]:
                hit = re.search(r"items?\s*\d+\.\d\d", r["text"], re.I)
                fail(f"unmasked item header in task_a sample {r['accession']}: {hit[0] if hit else '(title)'}")
    if n < 50:
        fail(f"task_a text sample too small ({n})")
    print(f"ok: all {len(classes)} task_a classes in test; {n} sampled texts fully masked")


def artifacts(root):
    m = load(root, "models_manifest.json")
    files = m.get("files", {})
    for k in ("event_type_int8.onnx", "eps_dir_int8.onnx"):
        if not re.fullmatch(r"[0-9a-f]{64}", files.get(k, {}).get("sha256", "")):
            fail(f"models_manifest: no sha256 for {k}")
    oc = load(root, "onnx_check.json")  # int8 vs GPU predictions on real test rows (ml.onnx_check)
    # int8 must keep what the model is used for: the event-type argmax, and the eps_dir ranking (AUC).
    # eps_dir probabilities sit near 0.5, so side-of-0.5 agreement is too twitchy to gate on.
    ea = oc["event_type_int8"]
    if ea["argmax_agree_vs_gpu"] < 0.9 or ea["accuracy_gpu"] - ea["accuracy_int8"] > 0.05:
        fail(f"int8 event_type drifts from GPU: agree {ea['argmax_agree_vs_gpu']}, acc {ea['accuracy_int8']} vs {ea['accuracy_gpu']}")
    eb = oc["eps_dir_int8"]
    if eb["corr_vs_gpu"] < 0.9 or abs(eb["auc_int8"] - eb["auc_gpu"]) > 0.02:
        fail(f"int8 eps_dir drifts from GPU: corr {eb['corr_vs_gpu']}, auc {eb['auc_int8']} vs {eb['auc_gpu']}")
    g = load(root, "gpu_time.json")
    if not 0 < g["total_gpu_hours"] < 6:
        fail(f"gpu_time total_gpu_hours={g['total_gpu_hours']} not in (0, 6)")
    print(f"ok: models_manifest hashes present ({m['hf_repo']}); GPU time {g['total_gpu_hours']} h")


def hf_online(root):
    from huggingface_hub import HfApi
    m = load(root, "models_manifest.json")
    if m.get("hf_uploaded") is not True:
        fail(f"models not uploaded to {m['hf_repo']} (hf_uploaded=false): run python -m ml.upload_hf with a write-scoped HF_TOKEN")
    info = HfApi().model_info(m["hf_repo"], files_metadata=True)
    if not info.private:
        fail(f"HF repo {m['hf_repo']} is not private")
    remote = {s.rfilename: (s.lfs.sha256 if s.lfs else "non-lfs") for s in info.siblings}
    for name, meta in m["files"].items():
        got = remote.get(meta["path"])
        if got is None:
            fail(f"HF {meta['path']} missing from {m['hf_repo']}")
        # small text files are plain git blobs (no LFS sha256); the .onnx models are LFS and must match
        if (got != "non-lfs" or name.endswith(".onnx")) and got != meta["sha256"]:
            fail(f"HF {meta['path']} sha256 differs from models_manifest")
    print(f"ok: HF {m['hf_repo']} is private and hashes match")


if __name__ == "__main__":
    globals()[sys.argv[1]](sys.argv[2])
