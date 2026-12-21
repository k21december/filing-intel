"""Score one live filing with the Phase 2 int8 ONNX models (CPU, no torch).

    score(text, form, items) -> {event_type, event_probs, eps_up_prob, model_a_sha256, model_b_sha256}

Rules (tests/test_scoring.py):
  8-K, 8-K/A  -> event_type = argmax of model (a) on the masked text, built exactly as in
                 Phase 2 (ml.masking.task_a_text).
                 eps_up_prob = model (b) on the press release (ml.masking.release_text) ONLY when
                 items include 2.02. It means P(the company's next reported quarter has YoY
                 diluted EPS up), the same setup model (b) was trained on. Otherwise NULL.
  10-Q, 10-Q/A -> event_type '10-Q', event_probs and eps_up_prob NULL: neither model saw a 10-Q.

Models come from the private HF repo (HF_TOKEN from env) via the HF cache, or from FI_MODEL_DIR
(the Lambda image bundles them). Each file is checked against results/phase2/models_manifest.json.
"""
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path

from ml.masking import release_text, task_a_text

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "results" / "phase2" / "models_manifest.json"
MODEL_FILES = {"a": "event_type_int8.onnx", "b": "eps_dir_int8.onnx"}
FORMS_8K = {"8-K", "8-K/A"}
FORMS_10Q = {"10-Q", "10-Q/A"}

# Titles printed on "ITEM INFORMATION:" lines of the full-submission header (the .hdr.sgml gives
# codes directly as <ITEMS>). Only codes matter downstream, and only 2.02 changes a rule.
ITEM_TITLE_CODES = {
    "entry into a material definitive agreement": "1.01",
    "termination of a material definitive agreement": "1.02",
    "bankruptcy or receivership": "1.03",
    "mine safety - reporting of shutdowns and patterns of violations": "1.04",
    "material cybersecurity incidents": "1.05",
    "completion of acquisition or disposition of assets": "2.01",
    "results of operations and financial condition": "2.02",
    "creation of a direct financial obligation or an obligation under an off-balance sheet "
    "arrangement of a registrant": "2.03",
    "triggering events that accelerate or increase a direct financial obligation or an obligation "
    "under an off-balance sheet arrangement": "2.04",
    "costs associated with exit or disposal activities": "2.05",
    "material impairments": "2.06",
    "notice of delisting or failure to satisfy a continued listing rule or standard; transfer of "
    "listing": "3.01",
    "unregistered sales of equity securities": "3.02",
    "material modifications to rights of security holders": "3.03",
    "changes in registrant's certifying accountant": "4.01",
    "non-reliance on previously issued financial statements or a related audit report or completed "
    "interim review": "4.02",
    "changes in control of registrant": "5.01",
    "departure of directors or certain officers; election of directors; appointment of certain "
    "officers: compensatory arrangements of certain officers": "5.02",
    "amendments to articles of incorporation or bylaws; change in fiscal year": "5.03",
    "temporary suspension of trading under registrant's employee benefit plans": "5.04",
    "amendments to the registrant's code of ethics, or waiver of a provision of the code of ethics": "5.05",
    "change in shell company status": "5.06",
    "submission of matters to a vote of security holders": "5.07",
    "shareholder director nominations": "5.08",
    "regulation fd disclosure": "7.01",
    "other events": "8.01",
    "financial statements and exhibits": "9.01",
}


def parse_items(header: str) -> list[str]:
    """Item codes from a filing header: <ITEMS>2.02 (hdr.sgml) or 'ITEM INFORMATION: <title>' lines."""
    codes = re.findall(r"^<ITEMS>\s*(\d{1,2}\.\d{2})", header, re.M)
    for title in re.findall(r"^\s*ITEM INFORMATION:\s*(.+?)\s*$", header, re.M):
        t = title.lower().replace("’", "'")
        codes.append(ITEM_TITLE_CODES.get(t) or next((c for k, c in ITEM_TITLE_CODES.items()
                                                       if k.startswith(t) or t.startswith(k)), t))
    return list(dict.fromkeys(codes))


_PART_RE = re.compile(r"^<<<(\S+) [^>]*>>>\n", re.M)


def split_doc(text: str) -> dict:
    """Stream text ('<<<TYPE file>>>' parts, stream.edgar_feed) -> {'main', 'ex99'} like ml.fetch_8k."""
    marks = list(_PART_RE.finditer(text))
    if not marks:
        return {"main": text, "ex99": None}
    main = ex99 = None
    ex_rank = 99
    for i, m in enumerate(marks):
        typ = m[1].upper()
        body = text[m.end(): marks[i + 1].start() if i + 1 < len(marks) else len(text)].strip()
        if main is None and not typ.startswith("EX-"):
            main = body  # primary document (seq 1)
        elif typ.startswith("EX-99"):
            rank = 0 if typ in ("EX-99.1", "EX-99.01", "EX-99") else 1
            if rank < ex_rank:
                ex99, ex_rank = body, rank
    return {"main": main or "", "ex99": ex99}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file(name: str) -> Path:
    local = os.environ.get("FI_MODEL_DIR")
    if local:
        return Path(local) / name
    from huggingface_hub import hf_hub_download  # lazy: not needed for tests
    repo = json.loads(MANIFEST.read_text())["hf_repo"]
    return Path(hf_hub_download(repo, name, token=os.environ.get("HF_TOKEN")))


@lru_cache(maxsize=None)
def _model(task: str):
    import onnxruntime as ort
    name = MODEL_FILES[task]
    path = _file(name)
    want = json.loads(MANIFEST.read_text())["files"][name]["sha256"]
    got = _sha256(path)
    if got != want:
        raise RuntimeError(f"{name} sha256 {got[:12]} != manifest {want[:12]}")
    # One intra-op thread: with ORT's default pool (all cores) the int8 graph gave different
    # outputs run to run on the same input (8-core box, ORT 1.23.2); 1/2/4 fixed threads agree
    # exactly. Lambda has ~1 vCPU at these memory sizes anyway.
    so = ort.SessionOptions()
    so.intra_op_num_threads = so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"]), got


@lru_cache(maxsize=None)
def _tokenizer():
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(_file("tokenizer/tokenizer.json")))
    tok.enable_truncation(512)
    return tok


@lru_cache(maxsize=None)
def classes() -> list[str]:
    return json.loads(_file("event_type_labels.json").read_text())["classes"]


def _run(task: str, text: str):
    """Softmax probabilities of one model on one text (unpadded, as in ml.onnx_check)."""
    import numpy as np
    sess, _ = _model(task)
    ids = np.array([_tokenizer().encode(text).ids], dtype=np.int64)
    z = sess.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
    z = np.exp(z - z.max())
    return z / z.sum()


def model_sha(task: str) -> str:
    return _model(task)[1]


def score(text: str, form: str, items) -> dict:
    form = form.strip().upper()
    items = set(items or [])
    if form in FORMS_10Q:
        return {"event_type": "10-Q", "event_probs": None, "eps_up_prob": None,
                "model_a_sha256": None, "model_b_sha256": None}
    if form not in FORMS_8K:
        raise ValueError(f"form {form!r} not scored (8-K/10-Q only)")
    doc = split_doc(text)
    pa = _run("a", task_a_text(doc))
    cls = classes()
    out = {"event_type": cls[int(pa.argmax())],
           "event_probs": {c: round(float(p), 6) for c, p in zip(cls, pa)},
           "eps_up_prob": None, "model_a_sha256": model_sha("a"), "model_b_sha256": None}
    if "2.02" in items:
        out["eps_up_prob"] = round(float(_run("b", release_text(doc))[1]), 6)
        out["model_b_sha256"] = model_sha("b")
    return out
