// ps5_gemm16.inc - PS5 (gfx1013, RDNA1: no matrix cores, no dot instructions) prompt GEMM, FP16 operands, FP32 accumulation.
//
//   Y[T, N] (+)= X[T, K] . W[N, K]^T      X, W row-major FP16 (K contiguous), Y row-major FP32 (row stride ldy)
//
// rocBLAS's FP16 GEMM runs at ~2.4 TFLOP/s here (gfx1013 has no tuned Tensile kernels); this is the q4-lite engine's dense
// prompt GEMM design (README: 4.3-4.8 TFLOP/s): a BM x 128 tile per 256-thread block, BK = 32, the operands widened to FP32
// in LDS (k-major, so a thread reads its 4 + 4 rows and 4 + 4 columns as float4), the next K slice loaded into registers
// while the current one is multiplied.  Every product is an FP32 fma in K order, so the result is the FP32 dot of the FP16
// inputs in that order (rocBLAS sums in another order: rounding-level differences).
// Needs K % 8 == 0, 16-byte aligned rows (K % 8 == 0 and aligned bases); any T, N.
#pragma once
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstdlib>

namespace ps5g {

// XB / WB: that operand holds BF16 bits (else FP16); a BF16 value widens to FP32 exactly (a 16-bit shift).
// One BM x 128 tile of Y at (m0, n0): the body of the plain and the grouped kernels (the same arithmetic, the same bits).
template <int BM, bool XB, bool WB>
__device__ __forceinline__ void gemm16_tile(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
                                            int T, int N, int K, int ldy, int acc_in, int m0, int n0) {
    constexpr int BN = 128, BK = 32, PAD = 4;
    constexpr int RM = BM / 16;           // rows per thread: 8 (BM 128) or 4 (BM 64)
    constexpr int AL = BM / 64;           // A rows each thread loads: 2 or 1
    __shared__ __align__(16) float As[BK][BM + PAD];
    __shared__ __align__(16) float Bs[BK][BN + PAD];
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int lr = tid >> 2, lk = (tid & 3) * 8;   // loader: row lr (+64), K offset lk .. lk + 7
    float acc[RM][8];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    uint4 ra[AL], rb[2];
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    auto gload = [&](int k0) {
        const int k = k0 + lk;
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            const int m = m0 + lr + 64 * i;
            ra[i] = (m < T && k < K) ? *reinterpret_cast<const uint4*>(X + (size_t) m * K + k) : z;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int n = n0 + lr + 64 * i;
            rb[i] = (n < N && k < K) ? *reinterpret_cast<const uint4*>(W + (size_t) n * K + k) : z;
        }
    };
    auto widen8 = [](const uint4& v, float* f, bool bf) {
        if (bf) {
            const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                f[2 * q] = __uint_as_float(w[q] << 16);
                f[2 * q + 1] = __uint_as_float(w[q] & 0xffff0000u);
            }
            return;
        }
        const __half2* h = reinterpret_cast<const __half2*>(&v);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 t = __half22float2(h[q]);
            f[2 * q] = t.x;
            f[2 * q + 1] = t.y;
        }
    };
    gload(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();   // the previous slice's products are done with As / Bs
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            float f[8];
            widen8(ra[i], f, XB);
#pragma unroll
            for (int j = 0; j < 8; ++j) As[lk + j][lr + 64 * i] = f[j];
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float f[8];
            widen8(rb[i], f, WB);
#pragma unroll
            for (int j = 0; j < 8; ++j) Bs[lk + j][lr + 64 * i] = f[j];
        }
        __syncthreads();
        if (k0 + BK < K) gload(k0 + BK);   // the next slice in flight during this one's products
#pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            float a[RM], b[8];
            const float4 a0 = *reinterpret_cast<const float4*>(&As[k][ty * 4]);
            a[0] = a0.x; a[1] = a0.y; a[2] = a0.z; a[3] = a0.w;
            if constexpr (RM == 8) {
                const float4 a1 = *reinterpret_cast<const float4*>(&As[k][ty * 4 + 64]);
                a[4] = a1.x; a[5] = a1.y; a[6] = a1.z; a[7] = a1.w;
            }
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[k][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[k][tx * 4 + 64]);
            b[0] = b0.x; b[1] = b0.y; b[2] = b0.z; b[3] = b0.w; b[4] = b1.x; b[5] = b1.y; b[6] = b1.z; b[7] = b1.w;
#pragma unroll
            for (int i = 0; i < RM; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
    }
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
        if (m >= T) continue;
        float* yr = Y + (size_t) m * ldy;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < N) yr[n] = acc_in ? yr[n] + acc[i][j] : acc[i][j];
        }
    }
}

// v2 (FP16 operands only): the same tile with X and W kept 16-bit in LDS (17 KB a block instead of 34, so two blocks fit a
// CU) and multiplied with v_fma_mix_f32 - the FP32 fma of the widened halves, in the same K order: BITWISE the v1 tile
// (gemm16v2_bench: every output equal on 8 shapes; +4..6% on the large FP16 shapes, +1..9% on the expert shapes).
// STRATA_PS5_GEMM_V2=0 keeps v1.  BF16 operands stay on v1 (widening them at the multiply cost more than the LDS saved).
// (LA: the row width of the X tile's LDS array, BM + 8 or more - the caller's, so that one kernel can run either tile height)
template <int BM, int LA>
__device__ __forceinline__ void gemm16h_body(uint16_t (*As)[LA], uint16_t (*Bs)[136],
                                             const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
                                             int T, int N, int K, int ldy, int acc_in, int m0, int n0) {
    constexpr int BK = 32;
    constexpr int RM = BM / 16;
    constexpr int AL = BM / 64;
    const int tid = threadIdx.x, tx = tid & 15, ty = tid >> 4;
    const int lr = tid >> 2, lk = (tid & 3) * 8;
    float acc[RM][8];
#pragma unroll
    for (int i = 0; i < RM; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    uint4 ra[AL], rb[2];
    const uint4 z = make_uint4(0u, 0u, 0u, 0u);
    auto gload = [&](int k0) {
        const int k = k0 + lk;
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            const int m = m0 + lr + 64 * i;
            ra[i] = (m < T && k < K) ? *reinterpret_cast<const uint4*>(X + (size_t) m * K + k) : z;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int n = n0 + lr + 64 * i;
            rb[i] = (n < N && k < K) ? *reinterpret_cast<const uint4*>(W + (size_t) n * K + k) : z;
        }
    };
    auto h2f = [](uint16_t h) { return __half2float(__ushort_as_half(h)); };
    gload(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < AL; ++i) {
            const uint32_t w[4] = {ra[i].x, ra[i].y, ra[i].z, ra[i].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                As[lk + 2 * q][lr + 64 * i] = (uint16_t) (w[q] & 0xffffu);
                As[lk + 2 * q + 1][lr + 64 * i] = (uint16_t) (w[q] >> 16);
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t w[4] = {rb[i].x, rb[i].y, rb[i].z, rb[i].w};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                Bs[lk + 2 * q][lr + 64 * i] = (uint16_t) (w[q] & 0xffffu);
                Bs[lk + 2 * q + 1][lr + 64 * i] = (uint16_t) (w[q] >> 16);
            }
        }
        __syncthreads();
        if (k0 + BK < K) gload(k0 + BK);
#pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            uint16_t ah[RM], bh[8];
            const uint2 a0 = *reinterpret_cast<const uint2*>(&As[k][ty * 4]);
            ah[0] = (uint16_t) a0.x; ah[1] = (uint16_t) (a0.x >> 16); ah[2] = (uint16_t) a0.y; ah[3] = (uint16_t) (a0.y >> 16);
            if constexpr (RM == 8) {
                const uint2 a1 = *reinterpret_cast<const uint2*>(&As[k][ty * 4 + 64]);
                ah[4] = (uint16_t) a1.x; ah[5] = (uint16_t) (a1.x >> 16); ah[6] = (uint16_t) a1.y; ah[7] = (uint16_t) (a1.y >> 16);
            }
            const uint2 b0 = *reinterpret_cast<const uint2*>(&Bs[k][tx * 4]);
            const uint2 b1 = *reinterpret_cast<const uint2*>(&Bs[k][tx * 4 + 64]);
            bh[0] = (uint16_t) b0.x; bh[1] = (uint16_t) (b0.x >> 16); bh[2] = (uint16_t) b0.y; bh[3] = (uint16_t) (b0.y >> 16);
            bh[4] = (uint16_t) b1.x; bh[5] = (uint16_t) (b1.x >> 16); bh[6] = (uint16_t) b1.y; bh[7] = (uint16_t) (b1.y >> 16);
#pragma unroll
            for (int i = 0; i < RM; ++i) {
                const float a = h2f(ah[i]);
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(a, h2f(bh[j]), acc[i][j]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RM; ++i) {
        const int m = m0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + i - 4);
        if (m >= T) continue;
        float* yr = Y + (size_t) m * ldy;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int n = n0 + (j < 4 ? tx * 4 + j : 64 + tx * 4 + j - 4);
            if (n < N) yr[n] = acc_in ? yr[n] + acc[i][j] : acc[i][j];
        }
    }
}
template <int BM>
__device__ __forceinline__ void gemm16h_tile(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
                                             int T, int N, int K, int ldy, int acc_in, int m0, int n0) {
    __shared__ __align__(16) uint16_t As[32][BM + 8];
    __shared__ __align__(16) uint16_t Bs[32][136];
    gemm16h_body<BM, BM + 8>(As, Bs, X, W, Y, T, N, K, ldy, acc_in, m0, n0);
}
template <int BM>
__global__ void __launch_bounds__(256) k_gemm16h(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
                                                 int T, int N, int K, int ldy, int acc_in) {
    gemm16h_tile<BM>(X, W, Y, T, N, K, ldy, acc_in, (int) blockIdx.y * BM, (int) blockIdx.x * 128);
}
inline bool v2_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_GEMM_V2"); return v == nullptr || v[0] != '0'; }();
    return on;
}

template <int BM, bool XB, bool WB>
__global__ void __launch_bounds__(256) k_gemm16(const uint16_t* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y,
                                                int T, int N, int K, int ldy, int acc_in) {
    gemm16_tile<BM, XB, WB>(X, W, Y, T, N, K, ldy, acc_in, (int) blockIdx.y * BM, (int) blockIdx.x * 128);
}

// PS5 STRATA_PS5_EXPERT_BATCH: up to kGroupMax experts' products of the same shape in one launch (blockIdx.z = the expert);
// each expert's rows, weights and output are its own.  Row tiles past an expert's rows return at once.
constexpr int kGroupMax = 16;
struct Grouped {
    const uint16_t* x[kGroupMax];
    const uint16_t* w[kGroupMax];
    float* y[kGroupMax];
    int rows[kGroupMax];
};
template <int BM>
__global__ void __launch_bounds__(256) k_gemm16_grouped(Grouped g, int N, int K, int ldy) {
    const int e = (int) blockIdx.z;
    const int m0 = (int) blockIdx.y * BM;
    if (m0 >= g.rows[e]) return;   // (block-uniform: before any barrier)
    gemm16_tile<BM, false, false>(g.x[e], g.w[e], g.y[e], g.rows[e], N, K, ldy, 0, m0, (int) blockIdx.x * 128);
}
template <int BM>
__global__ void __launch_bounds__(256) k_gemm16h_grouped(Grouped g, int N, int K, int ldy) {
    const int e = (int) blockIdx.z;
    const int m0 = (int) blockIdx.y * BM;
    if (m0 >= g.rows[e]) return;   // (block-uniform: before any barrier)
    gemm16h_tile<BM>(g.x[e], g.w[e], g.y[e], g.rows[e], N, K, ldy, 0, m0, (int) blockIdx.x * 128);
}

// PS5 STRATA_PS5_GEMM_TAIL=1: the grouped kernel whose block with 64 rows or fewer left of its expert runs the 64-row tile: an
// expert has ~250 rows of an 8K super-chunk, so a 128-row tile spends about a fifth of its products on rows that are not there.
// Every output element is the same FP32 fma chain in K order in either tile: the same bits.
__global__ void __launch_bounds__(256) k_gemm16h_grouped_tail(Grouped g, int N, int K, int ldy) {
    __shared__ __align__(16) uint16_t As[32][136];
    __shared__ __align__(16) uint16_t Bs[32][136];
    const int e = (int) blockIdx.z;
    const int m0 = (int) blockIdx.y * 128, n0 = (int) blockIdx.x * 128;
    const int left = g.rows[e] - m0;
    if (left <= 0) return;   // (block-uniform: before any barrier)
    if (left <= 64) gemm16h_body<64, 136>(As, Bs, g.x[e], g.w[e], g.y[e], g.rows[e], N, K, ldy, 0, m0, n0);
    else gemm16h_body<128, 136>(As, Bs, g.x[e], g.w[e], g.y[e], g.rows[e], N, K, ldy, 0, m0, n0);
}
inline bool tail_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PS5_GEMM_TAIL"); return v != nullptr && v[0] == '1'; }();
    return on;
}

// false: the shape / alignment is not covered (nothing launched).  x_bf16 / w_bf16: the operand is BF16 (else FP16).
inline bool gemm16(const void* X, const void* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy, bool accumulate,
                   hipStream_t s, bool x_bf16 = false, bool w_bf16 = false, int bm = 0) {
    if (T <= 0 || N <= 0 || K <= 0 || K % 8 != 0 || ldy < N) return false;
    if (((uintptr_t) X | (uintptr_t) W) % 16 != 0) return false;
    if (T > (1 << 30) || N > (1 << 30) || K > (1 << 30)) return false;
    if (bm == 0) bm = T <= 96 ? 64 : 128;
    // fewer than 32 blocks of 128 rows (N <= 128 at T = 2048: a 36-CU GPU half idle): 64-row tiles, the same bits
    // (gemm16v2_bench SKINNY: N 128, T 2048: +61% at K 2048, +116% at K 8192; N 256 / 512 or T 4096 stay faster at 128)
    if (bm == 128 && ((N + 127) / 128) * ((T + 127) / 128) < 32) bm = 64;
    const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((T + bm - 1) / bm));
    const uint16_t* x = (const uint16_t*) X;
    const uint16_t* w = (const uint16_t*) W;
    const int a = accumulate ? 1 : 0;
#define PS5G_L(B, XB, WB) k_gemm16<B, XB, WB><<<grid, 256, 0, s>>>(x, w, Y, (int) T, (int) N, (int) K, (int) ldy, a)
    if (!x_bf16 && !w_bf16 && v2_on()) {
        if (bm == 64) k_gemm16h<64><<<grid, 256, 0, s>>>(x, w, Y, (int) T, (int) N, (int) K, (int) ldy, a);
        else k_gemm16h<128><<<grid, 256, 0, s>>>(x, w, Y, (int) T, (int) N, (int) K, (int) ldy, a);
        return hipGetLastError() == hipSuccess;
    }
    if (bm == 64) {
        if (x_bf16) { if (w_bf16) PS5G_L(64, true, true); else PS5G_L(64, true, false); }
        else { if (w_bf16) PS5G_L(64, false, true); else PS5G_L(64, false, false); }
    } else {
        if (x_bf16) { if (w_bf16) PS5G_L(128, true, true); else PS5G_L(128, true, false); }
        else { if (w_bf16) PS5G_L(128, false, true); else PS5G_L(128, false, false); }
    }
#undef PS5G_L
    return hipGetLastError() == hipSuccess;
}

// the grouped launch: n experts (rows[i] > 0), FP16 operands, beta 0.  false: not covered (nothing launched)
inline bool gemm16_grouped(const Grouped& g, int n, int64_t N, int64_t K, int64_t ldy, hipStream_t s) {
    if (n <= 0 || n > kGroupMax || N <= 0 || K <= 0 || K % 8 != 0 || ldy < N) return false;
    int max_rows = 0;
    for (int i = 0; i < n; ++i) {
        if (g.rows[i] <= 0 || (((uintptr_t) g.x[i] | (uintptr_t) g.w[i]) % 16) != 0) return false;
        max_rows = g.rows[i] > max_rows ? g.rows[i] : max_rows;
    }
    const int bm = max_rows <= 96 ? 64 : 128;
    const dim3 grid((unsigned) ((N + 127) / 128), (unsigned) ((max_rows + bm - 1) / bm), (unsigned) n);
    if (v2_on()) {
        if (bm == 64) k_gemm16h_grouped<64><<<grid, 256, 0, s>>>(g, (int) N, (int) K, (int) ldy);
        else if (tail_on()) k_gemm16h_grouped_tail<<<grid, 256, 0, s>>>(g, (int) N, (int) K, (int) ldy);
        else k_gemm16h_grouped<128><<<grid, 256, 0, s>>>(g, (int) N, (int) K, (int) ldy);
    } else if (bm == 64) k_gemm16_grouped<64><<<grid, 256, 0, s>>>(g, (int) N, (int) K, (int) ldy);
    else k_gemm16_grouped<128><<<grid, 256, 0, s>>>(g, (int) N, (int) K, (int) ldy);
    return hipGetLastError() == hipSuccess;
}

// STRATA_PS5_GEMM=1 (opt-in): the prompt path's FP16 / BF16 products on this kernel from `min_t` rows (STRATA_PS5_GEMM_MIN_T, 32)
inline bool on() { static const bool v = [] { const char* e = std::getenv("STRATA_PS5_GEMM"); return e && e[0] == '1'; }(); return v; }
// STRATA_PS5_EXPERT_BATCH=1 (opt-in, with STRATA_PS5_GEMM): the layer-major FP16 experts in groups of up to N
// (STRATA_PS5_EXPERT_BATCH=N, 2..15; 1 = 8), each group's products in one grouped launch
inline int expert_batch() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_PS5_EXPERT_BATCH");
        if (!e || !*e || e[0] == '0') return 0;
        const int n = std::atoi(e);
        return n <= 1 ? 8 : (n > kGroupMax - 1 ? kGroupMax - 1 : n);
    }();
    return on() ? v : 0;
}
inline int64_t min_t() { static const int64_t v = [] { const char* e = std::getenv("STRATA_PS5_GEMM_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 32; }(); return v; }
}  // namespace ps5g
