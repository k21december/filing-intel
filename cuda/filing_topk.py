"""Python side of the cosine top-k kernel.

    check_args(M, N, D, k, q_dtype, x_dtype) -> kout   validation shared by GPU and CPU paths
    topk_ref(Q, X, k)                                  numpy reference with the kernel's tie order
    load()                                             build cuda/topk_cosine.cu + binding.cpp (needs torch + GPU)
    cosine_topk(Q, X, k)                               validated call into the extension

Contract (same for kernel and reference): X is the already L2-normalised corpus [N, D]
(fp16/fp32), Q is any [M, D] float matrix and is normalised in fp32. Returns (scores fp32,
indices int64), shape [M, min(k, N)], sorted by score desc, ties broken by smaller index.
k > N is clamped to N (torch.topk would raise instead).
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAX_K = 64
MAX_M = 65535
SMEM_BUDGET = 48 * 1024  # mirrors topk_cosine.cu: QB=1 needs D*4 + 4 warps*k*8 bytes
_ext = None


def check_args(M, N, D_q, D_x, k, q_dtype, x_dtype):
    """Raise ValueError on bad input; return kout = min(k, N)."""
    for name, dt in (("Q", q_dtype), ("X", x_dtype)):
        if str(dt).replace("torch.", "") not in ("float16", "float32"):
            raise ValueError(f"{name} must be float16 or float32, got {dt}")
    if D_q != D_x:
        raise ValueError(f"Q and X must have the same D, got {D_q} and {D_x}")
    if isinstance(k, bool) or int(k) != k or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be an integer in [1, {MAX_K}], got {k}")
    if not 1 <= M <= MAX_M:
        raise ValueError(f"M must be in [1, {MAX_M}], got {M}")
    if not 1 <= N < 2**31:
        raise ValueError(f"N must be in [1, 2^31), got {N}")
    if D_x < 1 or D_x * 4 + 4 * k * 8 > SMEM_BUDGET:
        raise ValueError(f"D={D_x} out of range for k={k} (shared-memory plan)")
    return min(int(k), N)


def _shape2(a, name):
    if a.ndim != 2:
        raise ValueError(f"{name} must be 2-D, got shape {tuple(a.shape)}")
    return a.shape


def topk_ref(Q, X, k):
    """CPU reference: scores = X @ normalise(Q).T in fp32, top-k by (score desc, index asc)."""
    (M, Dq), (N, Dx) = _shape2(Q, "Q"), _shape2(X, "X")
    kout = check_args(M, N, Dq, Dx, k, Q.dtype, X.dtype)
    Qf = Q.astype(np.float32)
    Qn = Qf / np.maximum(np.linalg.norm(Qf, axis=1, keepdims=True), 1e-12)
    S = Qn @ X.astype(np.float32).T  # [M, N]
    # lexsort is stable: primary key -score, secondary key index (ascending)
    idx = np.stack([np.lexsort((np.arange(N), -row))[:kout] for row in S])
    return np.take_along_axis(S, idx, 1).astype(np.float32), idx.astype(np.int64)


def topk_match(got_idx, got_true, ref_idx, ref_scores, tol):
    """Compare a top-k result to the reference, row by row.

    got_true = exact (reference-precision) scores of got_idx. Index sets must be equal, except
    that an index in exactly one of the two sets is allowed if its true score is within tol of
    the reference k-th score (a tie at the cut-off). Returns (ok, rows_exact, rows_tie_only, rows_bad).
    """
    exact = tie = bad = 0
    for gi, gt, ri, rs in zip(np.asarray(got_idx), np.asarray(got_true), np.asarray(ref_idx), np.asarray(ref_scores)):
        g, r = set(gi.tolist()), set(ri.tolist())
        if len(g) != len(gi) or len(gi) != len(ri):
            bad += 1
            continue
        if g == r:
            exact += 1
            continue
        kth = rs.min()
        score = dict(zip(ri.tolist(), rs.tolist())) | dict(zip(gi.tolist(), gt.tolist()))
        if all(abs(score[e] - kth) <= tol for e in g ^ r):
            tie += 1
        else:
            bad += 1
    return bad == 0, exact, tie, bad


def load(verbose=False):
    """Compile and import the extension (needs torch with CUDA). Cached per process."""
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load as _load
        _ext = _load(name="filing_topk", sources=[str(HERE / "binding.cpp"), str(HERE / "topk_cosine.cu")],
                     extra_cuda_cflags=["-O3", "-std=c++17"], extra_cflags=["-O3"], verbose=verbose)
    return _ext


def cosine_topk(Q, X, k):
    """torch CUDA tensors in, (scores, indices) out. X must already be L2-normalised."""
    (M, Dq), (N, Dx) = _shape2(Q, "Q"), _shape2(X, "X")
    check_args(M, N, Dq, Dx, k, Q.dtype, X.dtype)
    if not (Q.is_cuda and X.is_cuda):
        raise ValueError("Q and X must be CUDA tensors")
    return tuple(load().cosine_topk(Q, X, int(k)))


def l2_normalize(T):
    return load().l2_normalize(T)
