// Fused cosine top-k: for each query q, the k corpus rows with the largest dot(Xn[i], Qn[q]).
// X is the L2-normalised corpus [N, D] (fp16 or fp32); queries are normalised here, in fp32.
// No torch headers in this file, so it compiles stand-alone with nvcc (scripts/compile_cuda.sh);
// cuda/binding.cpp wraps it for torch.
//
// Pipeline (README "Phase 3" explains the why):
//   1. l2_normalize_kernel   one warp per row, fp32 math. Queries -> fp32 Qn [M, D].
//   2. tile_topk_kernel      grid (corpus tile, query group). A block holds QB queries in shared
//                            memory; each warp takes R=4 consecutive rows at a time (every WARPS-th
//                            group), reads them with 4-element vector loads (2 x half2 / float4),
//                            so every query value read from shared memory feeds R rows, does
//                            QB x R dot products, reduces them with warp shuffles, and lane qb
//                            inserts the R scores, in row order, into a
//                            sorted top-k list in shared memory owned by (warp, query qb).
//                            At the end the WARPS lists per query are merged into one per tile.
//   3. merge_topk_kernel     one block per query: k rounds of block-wide argmax over the heads of
//                            the per-tile lists (each already sorted) -> final top-k.
// The N x M score matrix is never written to global memory.
//
// Tie order: scores are compared as (score desc, index asc), so among equal scores the smaller
// corpus index wins, everywhere: inside a warp rows arrive in ascending order and insertion is
// strict, and both merges break ties on the index explicitly.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>

namespace fi {

constexpr int WARPS = 4;
constexpr int THREADS = WARPS * 32;
constexpr int MAX_TILES = 1024;           // merge kernel keeps one head per tile in shared memory
constexpr int SMEM_BUDGET = 48 * 1024;    // default per-block limit on every arch, no opt-in needed

__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__half v) { return __half2float(v); }
template <typename T> __device__ __forceinline__ T from_f(float v);
template <> __device__ __forceinline__ float from_f<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f<__half>(float v) { return __float2half_rn(v); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  return v;
}

// (s, i) ranks above (bs, bi)? Index -1 marks an empty slot and never wins.
__device__ __forceinline__ bool better(float s, int i, float bs, int bi) {
  if (i < 0) return false;
  if (bi < 0) return true;
  return s > bs || (s == bs && i < bi);
}

// ---- 1. normalisation: out[r] = in[r] / max(||in[r]||, 1e-12), same eps as torch F.normalize
template <typename Tin, typename Tout>
__global__ void l2_normalize_kernel(const Tin* __restrict__ in, Tout* __restrict__ out, int rows, int D) {
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const Tin* r = in + (size_t)row * D;
  float ss = 0.f;
  for (int j = lane; j < D; j += 32) { float v = to_f(r[j]); ss += v * v; }
  const float inv = 1.f / fmaxf(sqrtf(warp_sum(ss)), 1e-12f);
  Tout* o = out + (size_t)row * D;
  for (int j = lane; j < D; j += 32) o[j] = from_f<Tout>(to_f(r[j]) * inv);
}

// ---- 2. per-(tile, query group) top-k
constexpr int R = 4;  // corpus rows per warp per step: each query value read from smem feeds R rows

__device__ __forceinline__ float4 load4(const __half* p) {  // 4 halves = one 8-byte load (2 x half2)
  uint2 raw = __ldg(reinterpret_cast<const uint2*>(p));
  const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
  const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
  return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ float4 load4(const float* p) { return __ldg(reinterpret_cast<const float4*>(p)); }

// acc[r][qb] += dot(X[row0 + r], query qb) over this lane's slice of D, for r < nr.
// VEC: the lane reads 4 consecutive elements at e = 4*lane + 128*step. Corpus loads are coalesced
// (a warp reads 256 B of fp16 / 512 B of fp32 per row per step) and the float4 query reads from
// shared memory hit consecutive 16-byte words, so they are bank-conflict free.
// Scalar path (D % 4 != 0 or X misaligned): one element per lane per step.
template <int QB, bool VEC, typename T>
__device__ __forceinline__ void dot_rows(const T* X, int row0, int nr, const float* qs, int D, int lane,
                                         float (&acc)[R][QB]) {
  if (VEC) {
    for (int e = lane * 4; e < D; e += 128) {
      float4 x[R];
#pragma unroll
      for (int r = 0; r < R; ++r)
        x[r] = (r < nr) ? load4(X + (size_t)(row0 + r) * D + e) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int qb = 0; qb < QB; ++qb) {
        const float4 a = *reinterpret_cast<const float4*>(qs + qb * D + e);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r][qb] += x[r].x * a.x + x[r].y * a.y + x[r].z * a.z + x[r].w * a.w;
      }
    }
  } else {
    for (int j = lane; j < D; j += 32) {
      float x[R];
#pragma unroll
      for (int r = 0; r < R; ++r) x[r] = (r < nr) ? to_f(X[(size_t)(row0 + r) * D + j]) : 0.f;
#pragma unroll
      for (int qb = 0; qb < QB; ++qb) {
        const float a = qs[qb * D + j];
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r][qb] += x[r] * a;
      }
    }
  }
}

template <typename T, int QB, bool VEC>
__global__ void __launch_bounds__(THREADS)
tile_topk_kernel(const float* __restrict__ Qn, const T* __restrict__ X, int M, int N, int D, int k,
                 int tile_rows, float* __restrict__ cand_s, int* __restrict__ cand_i) {
  extern __shared__ __align__(16) float smem[];
  float* qs = smem;                                   // [QB][D] normalised queries
  float* ls = qs + QB * D;                            // [WARPS][QB][k] scores, sorted desc
  int* li = reinterpret_cast<int*>(ls + WARPS * QB * k);  // matching corpus indices
  const int tile = blockIdx.x, tiles = gridDim.x, q0 = blockIdx.y * QB;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;

  for (int t = threadIdx.x; t < QB * D; t += THREADS) {
    const int qb = t / D, j = t - qb * D;
    qs[t] = (q0 + qb < M) ? Qn[(size_t)(q0 + qb) * D + j] : 0.f;
  }
  for (int t = threadIdx.x; t < WARPS * QB * k; t += THREADS) { ls[t] = -INFINITY; li[t] = -1; }
  __syncthreads();

  const int r0 = tile * tile_rows;
  const int r1 = min(N, r0 + tile_rows);              // last tile may be short
  const int own = (warp * QB + (lane < QB ? lane : 0)) * k;
  float* my_s = ls + own;
  int* my_i = li + own;
  float thr = -INFINITY;                              // lane qb: current k-th best score

  // Warp w takes groups of R consecutive rows, group g = rows r0 + (g*WARPS + w)*R ... +R-1, so rows
  // reach a warp in ascending order (the tie rule relies on this).
  for (int row0 = r0 + warp * R; row0 < r1; row0 += WARPS * R) {
    const int nr = min(R, r1 - row0);
    float acc[R][QB];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
      for (int qb = 0; qb < QB; ++qb) acc[r][qb] = 0.f;
    dot_rows<QB, VEC>(X, row0, nr, qs, D, lane, acc);
    float mine[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
      mine[r] = -INFINITY;
#pragma unroll
      for (int qb = 0; qb < QB; ++qb) {
        const float s = warp_sum(acc[r][qb]);
        if (lane == qb) mine[r] = s;
      }
    }
    if (lane < QB) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        // Strict '>' keeps the earlier (smaller) index on ties; NaN never enters.
        if (r < nr && mine[r] > thr) {
          int p = k - 1;
          while (p > 0 && my_s[p - 1] < mine[r]) { my_s[p] = my_s[p - 1]; my_i[p] = my_i[p - 1]; --p; }
          my_s[p] = mine[r]; my_i[p] = row0 + r;
          thr = (my_i[k - 1] < 0) ? -INFINITY : my_s[k - 1];
        }
      }
    }
  }
  __syncthreads();

  // Merge the WARPS sorted lists of each query into this tile's candidate list.
  const int qb = threadIdx.x;
  if (qb < QB && q0 + qb < M) {
    int head[WARPS] = {0};
    const size_t out = ((size_t)(q0 + qb) * tiles + tile) * k;
    for (int r = 0; r < k; ++r) {
      int bw = -1, bi = -1; float bs = -INFINITY;
#pragma unroll
      for (int w = 0; w < WARPS; ++w) {
        if (head[w] >= k) continue;
        const int o = (w * QB + qb) * k + head[w];
        if (better(ls[o], li[o], bs, bi)) { bw = w; bs = ls[o]; bi = li[o]; }
      }
      cand_s[out + r] = bs; cand_i[out + r] = bi;
      if (bw >= 0) ++head[bw];
    }
  }
}

// ---- 3. per-query merge of the per-tile lists
__global__ void __launch_bounds__(THREADS)
merge_topk_kernel(const float* __restrict__ cand_s, const int* __restrict__ cand_i, int tiles, int k,
                  int kout, float* __restrict__ out_s, int64_t* __restrict__ out_i) {
  __shared__ int heads[MAX_TILES];
  __shared__ float ws[WARPS]; __shared__ int wi[WARPS], wt[WARPS];
  const int q = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float* cs = cand_s + (size_t)q * tiles * k;
  const int* ci = cand_i + (size_t)q * tiles * k;
  for (int t = threadIdx.x; t < tiles; t += THREADS) heads[t] = 0;
  __syncthreads();
  for (int r = 0; r < kout; ++r) {
    float bs = -INFINITY; int bi = -1, bt = -1;
    for (int t = threadIdx.x; t < tiles; t += THREADS) {
      const int h = heads[t];
      if (h < k && better(cs[t * k + h], ci[t * k + h], bs, bi)) { bs = cs[t * k + h]; bi = ci[t * k + h]; bt = t; }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float s2 = __shfl_xor_sync(0xffffffffu, bs, o);
      const int i2 = __shfl_xor_sync(0xffffffffu, bi, o), t2 = __shfl_xor_sync(0xffffffffu, bt, o);
      if (better(s2, i2, bs, bi)) { bs = s2; bi = i2; bt = t2; }
    }
    if (lane == 0) { ws[warp] = bs; wi[warp] = bi; wt[warp] = bt; }
    __syncthreads();
    if (threadIdx.x == 0) {
      for (int w = 1; w < WARPS; ++w)
        if (better(ws[w], wi[w], ws[0], wi[0])) { ws[0] = ws[w]; wi[0] = wi[w]; wt[0] = wt[w]; }
      out_s[(size_t)q * kout + r] = ws[0];
      out_i[(size_t)q * kout + r] = wi[0];
      if (wt[0] >= 0) ++heads[wt[0]];
    }
    __syncthreads();
  }
}

}  // namespace fi

// ---------------- host API (called from cuda/binding.cpp) ----------------
using namespace fi;

static size_t tile_smem(int qb, int D, int k) { return (size_t)qb * D * 4 + (size_t)WARPS * qb * k * 8; }

// Choose the query-group size QB and the corpus tiling. Returns 0, or -1 if D is too large.
// QB: the largest of 8/4/2/1 whose shared memory fits 48 KB and that is not wider than M needs.
// Tiles: enough blocks for ~8 per SM, at least 256 rows per tile, at most MAX_TILES.
extern "C" int fi_plan(int M, int N, int D, int k, int num_sms, int* qb_out, int* tiles_out, int* rows_out) {
  int qb = 8;
  while (qb > 1 && (tile_smem(qb, D, k) > SMEM_BUDGET || qb / 2 >= M)) qb /= 2;
  if (tile_smem(qb, D, k) > SMEM_BUDGET) return -1;
  const long groups = (M + qb - 1) / qb;
  long tiles = (8L * num_sms + groups - 1) / groups;
  const long max_tiles = (N + 255) / 256;
  if (tiles > max_tiles) tiles = max_tiles;
  if (tiles > MAX_TILES) tiles = MAX_TILES;
  if (tiles < 1) tiles = 1;
  const int rows = (int)((N + tiles - 1) / tiles);
  *qb_out = qb; *rows_out = rows; *tiles_out = (N + rows - 1) / rows;
  return 0;
}

extern "C" int fi_l2_normalize(const void* in, int in_half, void* out, int out_half, int rows, int D,
                               cudaStream_t st) {
  const int blocks = (rows * 32 + 255) / 256;
  if (in_half && out_half) l2_normalize_kernel<__half, __half><<<blocks, 256, 0, st>>>((const __half*)in, (__half*)out, rows, D);
  else if (in_half) l2_normalize_kernel<__half, float><<<blocks, 256, 0, st>>>((const __half*)in, (float*)out, rows, D);
  else if (out_half) l2_normalize_kernel<float, __half><<<blocks, 256, 0, st>>>((const float*)in, (__half*)out, rows, D);
  else l2_normalize_kernel<float, float><<<blocks, 256, 0, st>>>((const float*)in, (float*)out, rows, D);
  return (int)cudaGetLastError();
}

template <typename T, int QB>
static void launch_tile(bool vec, dim3 grid, size_t smem, cudaStream_t st, const float* Qn, const T* X,
                        int M, int N, int D, int k, int rows, float* cs, int* ci) {
  if (vec) tile_topk_kernel<T, QB, true><<<grid, THREADS, smem, st>>>(Qn, X, M, N, D, k, rows, cs, ci);
  else tile_topk_kernel<T, QB, false><<<grid, THREADS, smem, st>>>(Qn, X, M, N, D, k, rows, cs, ci);
}

template <typename T>
static void launch_tile_qb(int qb, bool vec, dim3 grid, size_t smem, cudaStream_t st, const float* Qn,
                           const T* X, int M, int N, int D, int k, int rows, float* cs, int* ci) {
  switch (qb) {
    case 8: launch_tile<T, 8>(vec, grid, smem, st, Qn, X, M, N, D, k, rows, cs, ci); break;
    case 4: launch_tile<T, 4>(vec, grid, smem, st, Qn, X, M, N, D, k, rows, cs, ci); break;
    case 2: launch_tile<T, 2>(vec, grid, smem, st, Qn, X, M, N, D, k, rows, cs, ci); break;
    default: launch_tile<T, 1>(vec, grid, smem, st, Qn, X, M, N, D, k, rows, cs, ci); break;
  }
}

// Qn: normalised fp32 queries [M, D]; X: corpus [N, D]; cand_*: workspace [M * tiles * k];
// out_*: [M, kout] with kout = min(k, N). Returns a cudaError_t as int.
extern "C" int fi_topk(const float* Qn, const void* X, int x_half, int M, int N, int D, int k, int qb,
                       int tiles, int rows, float* cand_s, int* cand_i, float* out_s, int64_t* out_i,
                       cudaStream_t st) {
  const dim3 grid(tiles, (M + qb - 1) / qb);
  const size_t smem = tile_smem(qb, D, k);
  const uintptr_t addr = (uintptr_t)X;  // VEC needs D % 4 == 0 and 4-element loads aligned
  if (x_half) launch_tile_qb<__half>(qb, addr % 8 == 0 && D % 4 == 0, grid, smem, st, Qn, (const __half*)X, M, N, D, k, rows, cand_s, cand_i);
  else launch_tile_qb<float>(qb, addr % 16 == 0 && D % 4 == 0, grid, smem, st, Qn, (const float*)X, M, N, D, k, rows, cand_s, cand_i);
  const int kout = k < N ? k : N;
  merge_topk_kernel<<<M, THREADS, 0, st>>>(cand_s, cand_i, tiles, k, kout, out_s, out_i);
  return (int)cudaGetLastError();
}
