// torch binding for cuda/topk_cosine.cu -> module filing_topk.
//   cosine_topk(Q, X, k) -> (scores fp32 [M, min(k, N)], indices int64 [M, min(k, N)])
//     X must already be L2-normalised (do it once with l2_normalize); Q is normalised inside.
//   l2_normalize(T) -> T / ||T|| per row, same dtype.
// Argument checks mirror cuda/filing_topk.py:check_args (the Python wrapper checks first).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

extern "C" int fi_plan(int M, int N, int D, int k, int num_sms, int* qb, int* tiles, int* rows);
extern "C" int fi_l2_normalize(const void* in, int in_half, void* out, int out_half, int rows, int D, cudaStream_t st);
extern "C" int fi_topk(const float* Qn, const void* X, int x_half, int M, int N, int D, int k, int qb, int tiles,
                       int rows, float* cand_s, int* cand_i, float* out_s, int64_t* out_i, cudaStream_t st);

static void check_float(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.dim() == 2, name, " must be 2-D");
  TORCH_CHECK(t.scalar_type() == at::kHalf || t.scalar_type() == at::kFloat, name, " must be float16 or float32");
}

torch::Tensor l2_normalize(torch::Tensor T) {
  check_float(T, "T");
  T = T.contiguous();
  auto out = torch::empty_like(T);
  if (T.numel() == 0) return out;
  const bool h = T.scalar_type() == at::kHalf;
  int err = fi_l2_normalize(T.data_ptr(), h, out.data_ptr(), h, T.size(0), T.size(1), at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(err == 0, "l2_normalize launch failed: ", cudaGetErrorString((cudaError_t)err));
  return out;
}

std::vector<torch::Tensor> cosine_topk(torch::Tensor Q, torch::Tensor X, int64_t k) {
  check_float(Q, "Q");
  check_float(X, "X");
  TORCH_CHECK(Q.device() == X.device(), "Q and X must be on the same device");
  TORCH_CHECK(Q.size(1) == X.size(1), "Q and X must have the same D");
  TORCH_CHECK(k >= 1 && k <= 64, "k must be in [1, 64]");
  const int64_t M = Q.size(0), N = X.size(0), D = X.size(1);
  TORCH_CHECK(M >= 1 && M <= 65535, "M must be in [1, 65535]");
  TORCH_CHECK(N >= 1 && N < (int64_t(1) << 31), "N must be in [1, 2^31)");
  TORCH_CHECK(D >= 1, "D must be >= 1");
  Q = Q.contiguous();
  X = X.contiguous();
  auto st = at::cuda::getCurrentCUDAStream();
  auto fopt = Q.options().dtype(at::kFloat);
  int qb, tiles, rows;
  int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  TORCH_CHECK(fi_plan(M, N, D, k, sms, &qb, &tiles, &rows) == 0, "D too large for the 48 KB shared-memory plan");
  auto Qn = torch::empty({M, D}, fopt);
  int err = fi_l2_normalize(Q.data_ptr(), Q.scalar_type() == at::kHalf, Qn.data_ptr(), 0, M, D, st);
  TORCH_CHECK(err == 0, "normalize launch failed: ", cudaGetErrorString((cudaError_t)err));
  auto cand_s = torch::empty({M * tiles * k}, fopt);
  auto cand_i = torch::empty({M * tiles * k}, fopt.dtype(at::kInt));
  const int64_t kout = std::min<int64_t>(k, N);
  auto out_s = torch::empty({M, kout}, fopt);
  auto out_i = torch::empty({M, kout}, fopt.dtype(at::kLong));
  err = fi_topk(Qn.data_ptr<float>(), X.data_ptr(), X.scalar_type() == at::kHalf, M, N, D, k, qb, tiles, rows,
                cand_s.data_ptr<float>(), cand_i.data_ptr<int>(), out_s.data_ptr<float>(), out_i.data_ptr<int64_t>(), st);
  TORCH_CHECK(err == 0, "topk launch failed: ", cudaGetErrorString((cudaError_t)err));
  return {out_s, out_i};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("cosine_topk", &cosine_topk, "fused cosine top-k (scores, indices); X must be L2-normalised");
  m.def("l2_normalize", &l2_normalize, "row-wise L2 normalisation");
}
