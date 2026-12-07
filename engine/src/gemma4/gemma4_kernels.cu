// strata-gemma4 的 CUDA kernel。數值路徑對齊 HF transformers 的 FP32 前向：BF16 權重展開成 FP32 後以 FMA 累加，
// 三角函數、tanh、exp 用完整精度版本（不開 fast-math）。
#include "gemma4_kernels.hpp"

#include <cmath>

namespace strata::gemma4::k {
namespace {

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float bf16f(uint16_t v) { return __uint_as_float(static_cast<uint32_t>(v) << 16); }

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// blockDim.x 為 32 的倍數、≤ 1024；結果廣播給整個 block
__device__ float block_sum(float v) {
    __shared__ float part[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    if (lane == 0) part[warp] = v;
    __syncthreads();
    float t = 0.f;
    for (int w = 0; w < nw; ++w) t += part[w];
    __syncthreads();
    return t;
}

// ---- GEMV：M ≤ 8。每個 warp 負責一列權重（一個輸出欄），讀一次權重乘 M 列啟動值 ----
template <int MT>
__global__ void __launch_bounds__(256) gemv_kernel(const float* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y, int N, int K) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + warp;
    if (n >= N) return;
    const uint16_t* w = W + static_cast<size_t>(n) * K;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 raw = *reinterpret_cast<const uint4*>(w + k);
        const float wf[8] = {bf16_lo(raw.x), bf16_hi(raw.x), bf16_lo(raw.y), bf16_hi(raw.y),
                             bf16_lo(raw.z), bf16_hi(raw.z), bf16_lo(raw.w), bf16_hi(raw.w)};
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const float4 a = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K + k);
            const float4 b = *reinterpret_cast<const float4*>(X + static_cast<size_t>(m) * K + k + 4);
            float t = acc[m];
            t = fmaf(wf[0], a.x, t);
            t = fmaf(wf[1], a.y, t);
            t = fmaf(wf[2], a.z, t);
            t = fmaf(wf[3], a.w, t);
            t = fmaf(wf[4], b.x, t);
            t = fmaf(wf[5], b.y, t);
            t = fmaf(wf[6], b.z, t);
            t = fmaf(wf[7], b.w, t);
            acc[m] = t;
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float v = warp_sum(acc[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * N + n] = v;
    }
}

// ---- 分塊 GEMM：block 算 128×128，K 每步 8，每個 thread 算 8×8 ----
__global__ void __launch_bounds__(256) gemm_tiled_kernel(const float* __restrict__ X, const uint16_t* __restrict__ W, float* __restrict__ Y, int M, int N,
                                                         int K) {
    __shared__ __align__(16) float As[8][128];
    __shared__ __align__(16) float Bs[8][128];
    const int tid = threadIdx.x;
    const int row0 = blockIdx.y * 128, col0 = blockIdx.x * 128;
    const int tx = tid & 15, ty = tid >> 4;
    const int lr = tid >> 1, lc = (tid & 1) * 4;
    const int arow = row0 + lr;
    const float* xa = X + static_cast<size_t>(arow < M ? arow : 0) * K + lc;
    const uint16_t* wb = W + static_cast<size_t>(col0 + lr) * K + lc;
    float acc[8][8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.f;
    for (int k0 = 0; k0 < K; k0 += 8) {
        float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
        if (arow < M) a = *reinterpret_cast<const float4*>(xa + k0);
        As[lc + 0][lr] = a.x;
        As[lc + 1][lr] = a.y;
        As[lc + 2][lr] = a.z;
        As[lc + 3][lr] = a.w;
        const uint2 b = *reinterpret_cast<const uint2*>(wb + k0);
        Bs[lc + 0][lr] = bf16_lo(b.x);
        Bs[lc + 1][lr] = bf16_hi(b.x);
        Bs[lc + 2][lr] = bf16_lo(b.y);
        Bs[lc + 3][lr] = bf16_hi(b.y);
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const float4 a0 = *reinterpret_cast<const float4*>(&As[kk][ty * 4]);
            const float4 a1 = *reinterpret_cast<const float4*>(&As[kk][64 + ty * 4]);
            const float4 b0 = *reinterpret_cast<const float4*>(&Bs[kk][tx * 4]);
            const float4 b1 = *reinterpret_cast<const float4*>(&Bs[kk][64 + tx * 4]);
            const float av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
            const float bv[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i)
#pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = row0 + (i < 4 ? ty * 4 + i : 64 + ty * 4 + (i - 4));
        if (r >= M) continue;
        float* y = Y + static_cast<size_t>(r) * N + col0;
        *reinterpret_cast<float4*>(y + tx * 4) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
        *reinterpret_cast<float4*>(y + 64 + tx * 4) = make_float4(acc[i][4], acc[i][5], acc[i][6], acc[i][7]);
    }
}

__global__ void embed_kernel(const uint16_t* __restrict__ table, const int* __restrict__ ids, float* __restrict__ out, int dim, float scale) {
    const int m = blockIdx.x;
    const uint16_t* row = table + static_cast<size_t>(ids[m]) * dim;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) out[static_cast<size_t>(m) * dim + d] = bf16f(row[d]) * scale;
}

template <bool ADD>
__global__ void rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out, int n, float eps) {
    const size_t r = blockIdx.x;
    const float* xr = x + r * n;
    float ss = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) ss = fmaf(xr[i], xr[i], ss);
    ss = block_sum(ss);
    const float inv = 1.0f / sqrtf(ss / static_cast<float>(n) + eps);
    float* o = out + r * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xr[i] * inv;
        if (w) v *= w[i];
        if (ADD) o[i] += v;
        else o[i] = v;
    }
}

__global__ void rope_kernel(float* __restrict__ x, const int* __restrict__ pos, const float* __restrict__ inv_freq, int heads, int hd) {
    const int row = blockIdx.x, m = row / heads, i = threadIdx.x, half = hd >> 1;
    if (i >= half) return;
    const float f = inv_freq[i];
    if (f == 0.f) return;
    const float ang = static_cast<float>(pos[m]) * f;
    float sn, cs;
    sincosf(ang, &sn, &cs);
    float* xr = x + static_cast<size_t>(row) * hd;
    const float x0 = xr[i], x1 = xr[i + half];
    xr[i] = x0 * cs - x1 * sn;
    xr[i + half] = x1 * cs + x0 * sn;
}

__device__ __forceinline__ float gelu_tanh(float x) {
    const float kBeta = 0.7978845608028654f;  // sqrt(2/pi)
    const float kKappa = 0.044715f;
    const float inner = kBeta * (x + kKappa * x * x * x);
    return 0.5f * x * (1.f + tanhf(inner));
}

__global__ void gelu_mul_kernel(const float* __restrict__ g, const float* __restrict__ u, int ustride, float* __restrict__ out, int M, int n) {
    const size_t total = static_cast<size_t>(M) * n;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t m = i / n, d = i % n;
        out[i] = gelu_tanh(g[i]) * u[m * ustride + d];
    }
}

__global__ void ple_combine_kernel(const float* __restrict__ proj, const uint16_t* __restrict__ tok, float* __restrict__ out, size_t n, float ts, float os) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        out[i] = (proj[i] + bf16f(tok[i]) * ts) * os;
}

__global__ void scale_kernel(float* __restrict__ x, size_t n, float a) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x) x[i] *= a;
}

// x[m, d] += a·v[d]，x 為 [rows][n]
__global__ void add_vec_rows_kernel(float* __restrict__ x, const float* __restrict__ v, size_t total, int n, float a) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] = fmaf(a, v[i % n], x[i]);
}

__global__ void softcap_kernel(float* __restrict__ x, size_t n, float cap) {
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<size_t>(gridDim.x) * blockDim.x)
        x[i] = tanhf(x[i] / cap) * cap;
}

// 一個 block 算一個 (head, 查詢列)。4 個 warp 輪流分擔鍵，各自做 online softmax，最後合併。
template <int HD>
__global__ void __launch_bounds__(128) attn_kernel(const float* __restrict__ q, const float* __restrict__ kc, const float* __restrict__ vc,
                                                   float* __restrict__ out, int pos0, int heads, int kv_heads, int window, int ring) {
    constexpr int E = HD / 32, NW = 4;
    const int h = blockIdx.x, m = blockIdx.y;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int p = pos0 + m;
    const int lo = window > 0 ? max(0, p - window + 1) : 0;
    const int kvh = h / (heads / kv_heads);
    const float* qr = q + (static_cast<size_t>(m) * heads + h) * HD;
    float qv[E], acc[E];
#pragma unroll
    for (int e = 0; e < E; ++e) {
        qv[e] = qr[lane + 32 * e];
        acc[e] = 0.f;
    }
    float mx = -INFINITY, l = 0.f;
    const size_t kstride = static_cast<size_t>(kv_heads) * HD;
    for (int j = lo + warp; j <= p; j += NW) {
        const size_t slot = ring > 0 ? static_cast<size_t>(j % ring) : static_cast<size_t>(j);
        const float* kr = kc + slot * kstride + static_cast<size_t>(kvh) * HD;
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < E; ++e) s = fmaf(qv[e], kr[lane + 32 * e], s);
        s = warp_sum(s);
        const float mn = fmaxf(mx, s);
        const float corr = expf(mx - mn);
        const float pe = expf(s - mn);
        l = l * corr + pe;
        const float* vr = vc + slot * kstride + static_cast<size_t>(kvh) * HD;
#pragma unroll
        for (int e = 0; e < E; ++e) acc[e] = fmaf(pe, vr[lane + 32 * e], acc[e] * corr);
        mx = mn;
    }
    __shared__ float sm[NW], sl[NW];
    __shared__ float sacc[NW][HD];
    if (lane == 0) {
        sm[warp] = mx;
        sl[warp] = l;
    }
#pragma unroll
    for (int e = 0; e < E; ++e) sacc[warp][lane + 32 * e] = acc[e];
    __syncthreads();
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < NW; ++w)
        if (sl[w] > 0.f) M = fmaxf(M, sm[w]);
    float sc[NW], L = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
        sc[w] = sl[w] > 0.f ? expf(sm[w] - M) : 0.f;
        L += sl[w] * sc[w];
    }
    float* o = out + (static_cast<size_t>(m) * heads + h) * HD;
    for (int d = threadIdx.x; d < HD; d += blockDim.x) {
        float v = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) v = fmaf(sacc[w][d], sc[w], v);
        o[d] = v / L;
    }
}

__global__ void argmax_kernel(const float* __restrict__ x, int n, int* __restrict__ out) {
    const float* r = x + static_cast<size_t>(blockIdx.x) * n;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        if (r[i] > bv) {
            bv = r[i];
            bi = i;
        }
    __shared__ float sv[256];
    __shared__ int si[256];
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = sv[threadIdx.x + s];
            const int oi = si[threadIdx.x + s];
            if (ov > sv[threadIdx.x] || (ov == sv[threadIdx.x] && oi < si[threadIdx.x])) {
                sv[threadIdx.x] = ov;
                si[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) out[blockIdx.x] = si[0];
}

// 一個 block 算一個 (m, j)
__global__ void lora_down_kernel(const float* __restrict__ X, const float* __restrict__ A, float* __restrict__ T, int in, int r) {
    const int m = blockIdx.x, j = blockIdx.y;
    const float* x = X + static_cast<size_t>(m) * in;
    const float* a = A + static_cast<size_t>(j) * in;
    float acc = 0.f;
    for (int i = threadIdx.x; i < in; i += blockDim.x) acc = fmaf(x[i], a[i], acc);
    acc = block_sum(acc);
    if (threadIdx.x == 0) T[static_cast<size_t>(m) * r + j] = acc;
}

__global__ void lora_up_kernel(const float* __restrict__ T, const float* __restrict__ B, float* __restrict__ Y, int M, int out, int r, float scale) {
    const size_t total = static_cast<size_t>(M) * out;
    for (size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x; i < total; i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t m = i / out, o = i % out;
        const float* t = T + m * r;
        const float* b = B + o * r;
        float acc = 0.f;
        for (int j = 0; j < r; ++j) acc = fmaf(t[j], b[j], acc);
        Y[i] += acc * scale;
    }
}

__global__ void scatter_kernel(const float* __restrict__ src, float* __restrict__ dst, int width, int pos0, int ring) {
    const int m = blockIdx.x, p = pos0 + m;
    const size_t slot = ring > 0 ? static_cast<size_t>(p % ring) : static_cast<size_t>(p);
    for (int d = threadIdx.x; d < width; d += blockDim.x) dst[slot * width + d] = src[static_cast<size_t>(m) * width + d];
}

int grid_for(size_t n) {
    const size_t g = (n + 255) / 256;
    return static_cast<int>(g > 65535 ? 65535 : (g == 0 ? 1 : g));
}

}  // namespace

void gemm_bf16w(const float* X, const uint16_t* W, float* Y, int M, int N, int K, cudaStream_t s) {
    if (M <= 0) return;
    if (M <= 8) {
        const dim3 grid((N + 7) / 8);
        switch (M) {
        case 1: gemv_kernel<1><<<grid, 256, 0, s>>>(X, W, Y, N, K); break;
        case 2: gemv_kernel<2><<<grid, 256, 0, s>>>(X, W, Y, N, K); break;
        case 3: gemv_kernel<3><<<grid, 256, 0, s>>>(X, W, Y, N, K); break;
        case 4: gemv_kernel<4><<<grid, 256, 0, s>>>(X, W, Y, N, K); break;
        case 5: gemv_kernel<5><<<grid, 256, 0, s>>>(X, W, Y, N, K); break;
        case 6: gemv_kernel<6><<<grid, 256, 0, s>>>(X, W, Y, N, K); break;
        case 7: gemv_kernel<7><<<grid, 256, 0, s>>>(X, W, Y, N, K); break;
        default: gemv_kernel<8><<<grid, 256, 0, s>>>(X, W, Y, N, K); break;
        }
        return;
    }
    const dim3 grid(N / 128, (M + 127) / 128);
    gemm_tiled_kernel<<<grid, 256, 0, s>>>(X, W, Y, M, N, K);
}

void embed_rows(const uint16_t* table, const int* ids, float* out, int M, int dim, float scale, cudaStream_t s) {
    if (M > 0) embed_kernel<<<M, 256, 0, s>>>(table, ids, out, dim, scale);
}

void rmsnorm(const float* x, const float* w, float* out, int rows, int n, float eps, cudaStream_t s) {
    if (rows > 0) rmsnorm_kernel<false><<<rows, 256, 0, s>>>(x, w, out, n, eps);
}

void rmsnorm_add(const float* x, const float* w, float* residual, int rows, int n, float eps, cudaStream_t s) {
    if (rows > 0) rmsnorm_kernel<true><<<rows, 256, 0, s>>>(x, w, residual, n, eps);
}

void rope_neox(float* x, const int* pos, const float* inv_freq, int M, int heads, int hd, cudaStream_t s) {
    if (M > 0) rope_kernel<<<M * heads, hd / 2, 0, s>>>(x, pos, inv_freq, heads, hd);
}

void gelu_mul(const float* g, const float* u, int ustride, float* out, int M, int n, cudaStream_t s) {
    const size_t total = static_cast<size_t>(M) * n;
    if (total) gelu_mul_kernel<<<grid_for(total), 256, 0, s>>>(g, u, ustride, out, M, n);
}

void ple_combine(const float* proj, const uint16_t* tok, float* out, size_t n, float tok_scale, float out_scale, cudaStream_t s) {
    if (n) ple_combine_kernel<<<grid_for(n), 256, 0, s>>>(proj, tok, out, n, tok_scale, out_scale);
}

void scale(float* x, size_t n, float a, cudaStream_t s) {
    if (n) scale_kernel<<<grid_for(n), 256, 0, s>>>(x, n, a);
}

void softcap(float* x, size_t n, float cap, cudaStream_t s) {
    if (n) softcap_kernel<<<grid_for(n), 256, 0, s>>>(x, n, cap);
}

void add_vec_rows(float* x, const float* v, int M, int n, float a, cudaStream_t s) {
    const size_t total = static_cast<size_t>(M) * n;
    if (total) add_vec_rows_kernel<<<grid_for(total), 256, 0, s>>>(x, v, total, n, a);
}

void attention(const float* q, const float* kc, const float* vc, float* out, int M, int pos0, int heads, int kv_heads, int hd, int window,
               int ring, cudaStream_t s) {
    if (M <= 0) return;
    const dim3 grid(heads, M);
    if (hd == 256) attn_kernel<256><<<grid, 128, 0, s>>>(q, kc, vc, out, pos0, heads, kv_heads, window, ring);
    else attn_kernel<512><<<grid, 128, 0, s>>>(q, kc, vc, out, pos0, heads, kv_heads, window, ring);
}

void argmax_rows(const float* x, int rows, int n, int* out, cudaStream_t s) {
    if (rows > 0) argmax_kernel<<<rows, 256, 0, s>>>(x, n, out);
}

void lora_down(const float* X, const float* A, float* T, int M, int in, int r, cudaStream_t s) {
    if (M > 0 && r > 0) lora_down_kernel<<<dim3(M, r), 256, 0, s>>>(X, A, T, in, r);
}

void lora_up(const float* T, const float* B, float* Y, int M, int out, int r, float scale, cudaStream_t s) {
    const size_t total = static_cast<size_t>(M) * out;
    if (total && r > 0) lora_up_kernel<<<grid_for(total), 256, 0, s>>>(T, B, Y, M, out, r, scale);
}

void scatter_rows(const float* src, float* dst, int M, int width, int pos0, int ring, cudaStream_t s) {
    if (M > 0) scatter_kernel<<<M, 256, 0, s>>>(src, dst, width, pos0, ring);
}

}  // namespace strata::gemma4::k
