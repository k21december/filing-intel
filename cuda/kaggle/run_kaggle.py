# Phase 3 Kaggle GPU kernel body. cuda/kaggle/push.sh prepends `SOURCES = {...}` (the exact bytes of
# cuda/topk_cosine.cu, cuda/binding.cpp, cuda/filing_topk.py, scripts/neighbors.py) and pushes it.
# Steps, each writing its JSON as soon as it finishes:
#   1. build the extension from those sources; sha256 of topk_cosine.cu goes in every output
#   2. correctness.json: kernel vs torch (fp32 matmul + topk) on random sets and the real embeddings
#   3. bench.json: CUDA-event timings, 10 warmup + 50 runs, ours vs torch fp16 matmul+topk vs faiss
#   4. neighbors.json: test 8-Ks vs train corpus, k=10, event-type precision@10 (scripts/neighbors.py)
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback

OUT = "/kaggle/working"
SRC = f"{OUT}/src"
T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


for rel, text in SOURCES.items():  # noqa: F821  (injected by push.sh)
    os.makedirs(os.path.dirname(f"{SRC}/{rel}"), exist_ok=True)
    with open(f"{SRC}/{rel}", "w") as f:
        f.write(text)
CU_SHA = hashlib.sha256(SOURCES["cuda/topk_cosine.cu"].encode()).hexdigest()  # noqa: F821
sys.path.insert(0, SRC)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

dev = torch.device("cuda")
cap = torch.cuda.get_device_capability()
os.environ["TORCH_CUDA_ARCH_LIST"] = f"{cap[0]}.{cap[1]}"
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "ninja"], check=False)
from cuda import filing_topk as ft  # noqa: E402

t = time.time()
ext = ft.load(verbose=False)
nvcc = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout.strip().splitlines()
META = {
    "cu_sha256": CU_SHA,
    "gpu": torch.cuda.get_device_name(0),
    "compute_capability": f"{cap[0]}.{cap[1]}",
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "nvcc": nvcc[-1] if nvcc else None,
    "build_seconds": round(time.time() - t, 3),
}
log(f"built extension: {META}")


def r6(x):
    return None if x is None else round(float(x), 6)


def sig6(x):  # errors are ~1e-7, so 6 significant digits rather than 6 decimals (still no git churn)
    return float(f"{float(x):.6g}")


def dump(name, obj):
    with open(f"{OUT}/{name}", "w") as f:
        json.dump(obj, f, indent=1)
    log(f"wrote {name}")


NS, DS, KS, MS = [1000, 10000, 100000, 1000000], [384, 768], [1, 10, 64], [1, 64, 1024]
TOL = {"float16": 1e-3, "float32": 1e-5}


def ref_topk(Q, X, k):
    """Reference: cosine = Xn @ Qn.T in fp32 (chunked over N so the score block fits), torch.topk."""
    Qn = F.normalize(Q.float(), dim=1)
    best_s, best_i = None, None
    for c0 in range(0, X.shape[0], 1 << 18):
        s = Qn @ X[c0:c0 + (1 << 18)].float().T
        v, i = torch.topk(s, min(k, s.shape[1]), dim=1)
        i = i + c0
        if best_s is not None:
            v, j = torch.topk(torch.cat([best_s, v], 1), min(k, best_s.shape[1] + v.shape[1]), dim=1)
            i = torch.gather(torch.cat([best_i, i], 1), 1, j)
        best_s, best_i = v, i
    return best_s, best_i, Qn


def check(Q, X, k, dtype, case):
    s, i = ft.cosine_topk(Q, X, k)
    rs, ri, Qn = ref_topk(Q, X, k)
    true = (X[i].double() * Qn.double()[:, None, :]).sum(-1)  # exact scores of the returned indices
    ok, exact, tie, bad = ft.topk_match(i.cpu().numpy(), true.cpu().numpy(), ri.cpu().numpy(),
                                        rs.cpu().numpy(), TOL[dtype])
    sorted_ok = bool((s[:, 1:] <= s[:, :-1]).all())
    return dict(case, dtype=dtype, kout=int(i.shape[1]), tol=TOL[dtype], rows_exact=exact, rows_tie=tie,
                rows_bad=bad, sorted_desc=sorted_ok, pass_=bool(ok and sorted_ok),
                max_abs_err=sig6((s.double() - true).abs().max().item()))


def find_emb():
    for pat in ["/kaggle/input/**/embeddings_a.npy"]:
        hits = glob.glob(pat, recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    raise FileNotFoundError("embeddings_a.npy not found under /kaggle/input")


# ---------------- 2. correctness ----------------
cases = []
g = torch.Generator(device="cuda").manual_seed(0)
try:
    for D in DS:
        for N in NS:
            X32 = F.normalize(torch.randn(N, D, device=dev, generator=g), dim=1)
            Xs = {"float32": X32, "float16": X32.half()}
            for M in MS:
                Q32 = torch.randn(M, D, device=dev, generator=g)
                for dtype, X in Xs.items():
                    Q = Q32.to(X.dtype)
                    for k in KS:
                        cases.append(check(Q, X, k, dtype, {"kind": "random", "N": N, "D": D, "k": k, "M": M}))
                        if not cases[-1]["pass_"]:
                            log(f"FAIL {cases[-1]}")
            log(f"correctness D={D} N={N}: {sum(c['pass_'] for c in cases)}/{len(cases)} pass so far")
            del X32, Xs
            torch.cuda.empty_cache()
    # edge cases: k > N, D not a multiple of 8, unaligned X, exact duplicate rows (tie order)
    for dtype in ("float16", "float32"):
        tdt = getattr(torch, dtype)
        X = F.normalize(torch.randn(5, 768, device=dev, generator=g), dim=1).to(tdt)
        cases.append(check(torch.randn(3, 768, device=dev).to(tdt), X, 64, dtype, {"kind": "k_gt_n", "N": 5, "D": 768, "k": 64, "M": 3}))
        X = F.normalize(torch.randn(3001, 13, device=dev, generator=g), dim=1).to(tdt)
        cases.append(check(torch.randn(7, 13, device=dev).to(tdt), X, 10, dtype, {"kind": "odd_d", "N": 3001, "D": 13, "k": 10, "M": 7}))
        big = F.normalize(torch.randn(4097, 768, device=dev, generator=g), dim=1).to(tdt)
        Xu = big.flatten()[1:4096 * 768 + 1].view(4096, 768)  # 2/4-byte offset: not 16-byte aligned
        cases.append(check(torch.randn(5, 768, device=dev).to(tdt), Xu, 10, dtype, {"kind": "unaligned", "N": 4096, "D": 768, "k": 10, "M": 5}))
        X = F.normalize(torch.randn(20000, 384, device=dev, generator=g), dim=1).to(tdt)
        dup = torch.tensor([17, 4000, 9999, 15000, 19999], device=dev)
        X[dup] = X[19999].clone()
        s, i = ft.cosine_topk(X[19999:20000].clone(), X, 5)
        cases.append({"kind": "ties", "dtype": dtype, "N": 20000, "D": 384, "k": 5, "M": 1, "kout": 5,
                      "expected": dup.tolist(), "got": i[0].tolist(), "pass_": i[0].tolist() == dup.tolist(),
                      "max_abs_err": sig6((s - s[0, 0]).abs().max().item())})
    # real embeddings: test 8-Ks vs train corpus
    ed = find_emb()
    emb = np.load(f"{ed}/embeddings_a.npy")
    idx = pd.read_csv(f"{ed}/embeddings_a_index.csv", dtype=str)
    E = torch.from_numpy(emb).to(dev)
    Xr = F.normalize(E[torch.from_numpy(np.flatnonzero(idx.split.values == "train")).to(dev)].float(), dim=1)
    Qr = E[torch.from_numpy(np.flatnonzero(idx.split.values == "test")).to(dev)]
    for dtype in ("float16", "float32"):
        tdt = getattr(torch, dtype)
        for k in KS:
            cases.append(check(Qr.to(tdt), Xr.to(tdt).contiguous(), k, dtype,
                               {"kind": "real", "N": Xr.shape[0], "D": Xr.shape[1], "k": k, "M": Qr.shape[0]}))
    err = None
except Exception:
    err = traceback.format_exc()
    log(err)
for c in cases:
    c["pass"] = c.pop("pass_")
dump("correctness.json", dict(META, all_pass=bool(cases) and err is None and all(c["pass"] for c in cases),
                              n_cases=len(cases), error=err, grid={"N": NS, "D": DS, "k": KS, "M": MS},
                              dtypes=list(TOL), tolerance=TOL, cases=cases))

# ---------------- 3. benchmark ----------------
faiss_info, r = {"available": False}, None
try:
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faiss-gpu-cu12"], capture_output=True,
                       text=True, timeout=600)
    import faiss
    import faiss.contrib.torch_utils  # noqa: F401  (lets faiss take torch CUDA tensors)
    faiss_res = faiss.StandardGpuResources()
    faiss_info = {"available": True, "version": faiss.__version__, "index": "GpuIndexFlatIP, useFloat16=True"}
except Exception as e:
    faiss_info = {"available": False, "reason": f"{type(e).__name__}: {e}"[:300],
                  "pip_tail": (r.stderr or r.stdout)[-300:] if r else None}
log(f"faiss: {faiss_info}")

WARM, RUNS = 10, 50


def timeit(fn):
    """CUDA events around fn; synchronize before the end event so work on any stream is counted."""
    ts = []
    for it in range(WARM + RUNS):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        a.record()
        fn()
        torch.cuda.synchronize()
        b.record()
        b.synchronize()
        if it >= WARM:
            ts.append(a.elapsed_time(b))
    return r6(np.median(ts)), r6(np.percentile(ts, 95))


rows = []
try:
    for D in DS:
        for N in NS:
            X = F.normalize(torch.randn(N, D, device=dev, generator=g), dim=1).half()
            index = None
            if faiss_info["available"]:
                cfg = faiss.GpuIndexFlatConfig()
                cfg.useFloat16 = True
                index = faiss.GpuIndexFlatIP(faiss_res, D, cfg)
                for c0 in range(0, N, 1 << 18):
                    index.add(X[c0:c0 + (1 << 18)].float())
            for M in MS:
                Q = torch.randn(M, D, device=dev, generator=g).half()
                for k in KS:
                    row = {"N": N, "D": D, "k": k, "M": M, "dtype": "float16"}
                    row["ours_median_ms"], row["ours_p95_ms"] = timeit(lambda: ft.cosine_topk(Q, X, k))
                    row["torch_median_ms"], row["torch_p95_ms"] = timeit(
                        lambda: torch.topk(F.normalize(Q.float(), dim=1).half() @ X.T, k, dim=1))
                    if index is not None:
                        row["faiss_median_ms"], row["faiss_p95_ms"] = timeit(
                            lambda: index.search(F.normalize(Q.float(), dim=1), k))
                    rows.append(row)
                    log(f"bench {row}")
            del X, index
            torch.cuda.empty_cache()
    err = None
except Exception:
    err = traceback.format_exc()
    log(err)
dump("bench.json", dict(META, warmup=WARM, runs=RUNS, faiss=faiss_info, error=err,
                        timing="CUDA events, synchronize before end event; includes query normalisation for all methods",
                        torch_baseline="topk(normalize(Q).half() @ X.T), fp16 cuBLAS GEMM then torch.topk",
                        rows=rows))

# ---------------- 4. neighbours ----------------
try:
    from scripts import neighbors as nbm
    ed = find_emb()
    emb = np.load(f"{ed}/embeddings_a.npy")
    idx = pd.read_csv(f"{ed}/embeddings_a_index.csv", dtype=str)

    def kernel_topk(Q, Xn, k):
        s, i = ft.cosine_topk(torch.from_numpy(Q).to(dev), torch.from_numpy(Xn).to(dev), k)
        return s.cpu().numpy(), i.cpu().numpy()

    res, nb = nbm.run(emb, idx, kernel_topk)
    torch_res, torch_nb = nbm.run(emb, idx, lambda Q, Xn, k: tuple(
        x.cpu().numpy() for x in torch.topk(F.normalize(torch.from_numpy(Q).to(dev).float(), dim=1)
                                             @ torch.from_numpy(Xn).to(dev).float().T, k, dim=1)))
    dump("neighbors.json", dict(META, embeddings_sha256=hashlib.sha256(open(f"{ed}/embeddings_a.npy", "rb").read()).hexdigest(),
                                torch_precision_at_10=torch_res["precision_at_10"],
                                neighbour_sets_equal_to_torch=r6(np.mean([set(a) == set(b) for a, b in zip(nb, torch_nb)])),
                                **res))
except Exception:
    log(traceback.format_exc())
log("done")
