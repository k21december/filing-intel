# Phase 7 Kaggle GPU kernel body: replay every cosine top-k call the RAG retriever made during the
# eval (saved as data/rag/topk_log/*.npz by rag.common.topk) through cuda/topk_cosine.cu, and compare
# with the CPU reference indices the eval actually used. cuda/kaggle/rag_replay.sh prepends
# `SOURCES = {...}` (exact kernel source bytes) and mounts the npz files as a private dataset.
# Writes /kaggle/working/rag_replay.json.
import glob
import hashlib
import json
import os
import subprocess
import sys
import time

OUT = "/kaggle/working"
SRC = f"{OUT}/src"
for rel, text in SOURCES.items():  # noqa: F821  (injected by rag_replay.sh)
    os.makedirs(os.path.dirname(f"{SRC}/{rel}"), exist_ok=True)
    with open(f"{SRC}/{rel}", "w") as f:
        f.write(text)
CU_SHA = hashlib.sha256(SOURCES["cuda/topk_cosine.cu"].encode()).hexdigest()  # noqa: F821
sys.path.insert(0, SRC)

import numpy as np  # noqa: E402
import torch  # noqa: E402

cap = torch.cuda.get_device_capability()
os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)
from cuda import filing_topk as ft  # noqa: E402

ft.load()
files = sorted(glob.glob("/kaggle/input/**/*.npz", recursive=True))
rows, ms = [], []
for p in files:
    d = np.load(p)
    Q = torch.from_numpy(d["Q"]).cuda()
    X = torch.from_numpy(d["X"]).cuda()
    k = int(d["k"])
    torch.cuda.synchronize()
    t = time.perf_counter()
    s, i = ft.cosine_topk(Q, X, k)
    torch.cuda.synchronize()
    ms.append((time.perf_counter() - t) * 1e3)
    gi = i.cpu().numpy()
    Qn = d["Q"] / np.maximum(np.linalg.norm(d["Q"], axis=1, keepdims=True), 1e-12)
    true = np.einsum("mkd,md->mk", d["X"][gi].astype(np.float64), Qn.astype(np.float64))
    ok, exact, tie, bad = ft.topk_match(gi, true, d["idx"], d["scores"], 1e-5)
    rows.append({"call": os.path.basename(p)[:-4], "N": int(d["X"].shape[0]), "D": int(d["X"].shape[1]), "k": k,
                 "same_order": bool((gi == d["idx"]).all()), "ok": bool(ok), "rows_tie": tie, "rows_bad": bad})
out = {"cu_sha256": CU_SHA, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
       "n_calls": len(rows), "n_ok": sum(r["ok"] for r in rows), "n_same_order": sum(r["same_order"] for r in rows),
       "kernel_median_ms": round(float(np.median(ms)), 6) if ms else None, "calls": rows}
json.dump(out, open(f"{OUT}/rag_replay.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "calls"})
