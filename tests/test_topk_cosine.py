"""Phase 3 CPU tests: argument validation, the numpy reference (tie order, k > N, odd D) and the
tie-tolerant comparator the Kaggle correctness run uses. No GPU or torch needed."""
import numpy as np
import pytest

from cuda.filing_topk import check_args, topk_match, topk_ref

rng = np.random.default_rng(0)


def norm(a):
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(a.dtype)


@pytest.mark.parametrize("kw,msg", [
    (dict(k=0), "k must be"), (dict(k=65), "k must be"), (dict(k=2.5), "k must be"), (dict(k=True), "k must be"),
    (dict(M=0), "M must be"), (dict(M=70000), "M must be"), (dict(N=0), "N must be"),
    (dict(D_q=8), "same D"), (dict(q_dtype="int32"), "Q must be"), (dict(x_dtype="float64"), "X must be"),
    (dict(D_q=20000, D_x=20000), "shared-memory"),
])
def test_check_args_rejects(kw, msg):
    args = dict(M=4, N=100, D_q=16, D_x=16, k=10, q_dtype="float32", x_dtype="float16") | kw
    with pytest.raises(ValueError, match=msg):
        check_args(**args)


def test_check_args_clamps_k_to_n():
    assert check_args(2, 5, 8, 8, 64, "float16", "torch.float16") == 5


@pytest.mark.parametrize("N,D,k,dt", [(1000, 768, 10, np.float16), (257, 13, 64, np.float32), (3, 7, 10, np.float32)])
def test_ref_matches_bruteforce(N, D, k, dt):
    X = norm(rng.standard_normal((N, D)).astype(dt))
    Q = rng.standard_normal((5, D)).astype(dt) * 3  # unnormalised on purpose
    s, i = topk_ref(Q, X, k)
    kout = min(k, N)
    assert s.shape == i.shape == (5, kout) and s.dtype == np.float32 and i.dtype == np.int64
    Qn = Q.astype(np.float32) / np.linalg.norm(Q.astype(np.float32), axis=1, keepdims=True)
    full = Qn @ X.astype(np.float32).T
    assert np.array_equal(i, np.argsort(-full, axis=1, kind="stable")[:, :kout])
    assert np.all(np.diff(s, axis=1) <= 0)
    assert np.allclose(s, np.take_along_axis(full, i, 1))


def test_ties_prefer_smaller_index():
    X = np.zeros((10, 4), np.float32)
    X[:, 1] = 1.0
    X[[2, 5, 7, 9]] = [0.0, 0.6, 0.8, 0.0]  # four identical rows (exact in fp32: no BLAS rounding)
    s, i = topk_ref(np.array([[0, 0.6, 0.8, 0]], np.float32), X, 3)
    assert i[0].tolist() == [2, 5, 7]
    assert np.allclose(s, 1.0, atol=1e-6)


def test_ref_requires_2d():
    with pytest.raises(ValueError, match="2-D"):
        topk_ref(np.zeros(8, np.float32), np.zeros((4, 8), np.float32), 1)


def test_match_exact_tie_and_bad():
    ref_i, ref_s = np.array([[0, 1, 2]]), np.array([[0.9, 0.8, 0.5]])
    assert topk_match(ref_i[:, ::-1], ref_s[:, ::-1], ref_i, ref_s, 1e-5) == (True, 1, 0, 0)
    # index 3 swapped in for 2: fine when it ties at the cut-off, not when it is far below
    assert topk_match([[0, 1, 3]], [[0.9, 0.8, 0.5 - 1e-6]], ref_i, ref_s, 1e-5)[0]
    assert not topk_match([[0, 1, 3]], [[0.9, 0.8, 0.4]], ref_i, ref_s, 1e-5)[0]
    assert not topk_match([[0, 0, 1]], [[0.9, 0.9, 0.8]], ref_i, ref_s, 1e-5)[0]  # duplicate index
