"""Check the int8 ONNX exports against the GPU (fp16 torch) predictions. Inference only, no training.

    python -m ml.onnx_check [--n 1000]

Scores the first N test rows of each task one at a time (no padding) with the int8 model from
data/models/ (ml.export_onnx) and compares with the per-row predictions the Kaggle kernel wrote.
Task (b) uses rows scored by the last fold (text_2024), the model that was exported.
Writes results/phase2/onnx_check.json.
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
KO = ROOT / "data" / "kaggle_out"


def softmax(z):
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def score(task, texts):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(KO / task / "tokenizer" / "tokenizer.json"))
    tok.enable_truncation(512)
    name = {"a": "event_type_int8.onnx", "b": "eps_dir_int8.onnx"}[task]
    s = ort.InferenceSession(str(ROOT / "data" / "models" / name), providers=["CPUExecutionProvider"])
    out = []
    for t in texts:
        e = tok.encode(t)
        ids = np.array([e.ids], dtype=np.int64)
        out.append(softmax(s.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0])[0])
    return np.array(out)


def rows(name):
    with gzip.open(ROOT / "data" / "datasets" / name, "rt") as fh:
        return pd.DataFrame([json.loads(l) for l in fh])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)  # ~2 min on an idle 8-core CPU; 80 rows gave AUC noise of +-0.06
    n = ap.parse_args().n
    res = {}

    a = rows("task_a.jsonl.gz")
    a = a[a["split"] == "test"].head(n)
    ref = pd.read_csv(KO / "a" / "task_a_bert_preds.csv").set_index("accession").loc[a["accession"]]
    classes = json.loads((KO / "a" / "event_type_labels.json").read_text())["classes"]
    p = score("a", a["text"])
    pred = np.array(classes)[p.argmax(1)]
    res["event_type_int8"] = {"n": int(len(a)), "argmax_agree_vs_gpu": round(float((pred == ref["pred_bert"].to_numpy()).mean()), 6),
                              "accuracy_int8": round(float((pred == a["label"].to_numpy()).mean()), 6),
                              "accuracy_gpu": round(float((ref["pred_bert"].to_numpy() == a["label"].to_numpy()).mean()), 6)}

    b = rows("task_b.jsonl.gz")
    pb = pd.read_csv(KO / "b" / "task_b_text_preds.csv", dtype={"cik": str, "period_end": str})
    pb["cik"] = pb["cik"].str.zfill(10)
    pb = pb[pb["fold"] == "text_2024"].head(n)
    j = pb.merge(b[["cik", "period_end", "text", "label"]], on=["cik", "period_end"], validate="one_to_one")
    p = score("b", j["text"])[:, 1]
    res["eps_dir_int8"] = {"n": int(len(j)), "max_abs_prob_diff_vs_gpu": round(float(np.abs(p - j["p_text"]).max()), 6),
                           "mean_abs_prob_diff_vs_gpu": round(float(np.abs(p - j["p_text"]).mean()), 6),
                           "corr_vs_gpu": round(float(np.corrcoef(p, j["p_text"])[0, 1]), 6),
                           "auc_int8": round(float(roc_auc_score(j["label"], p)), 6),
                           "auc_gpu": round(float(roc_auc_score(j["label"], j["p_text"])), 6),
                           "side_of_0.5_agree": round(float(((p >= .5) == (j["p_text"] >= .5)).mean()), 6)}
    (ROOT / "results/phase2/onnx_check.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps(res))


if __name__ == "__main__":
    sys.exit(main())
