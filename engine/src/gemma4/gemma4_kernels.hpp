// strata-gemma4 的 CUDA kernel。權重矩陣是 BF16（以 uint16_t 原始位元存放），啟動值一律 FP32、FP32 累加。
// 所有函式都只排入 stream，不同步。
#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_runtime.h>

namespace strata::gemma4::k {

// Y[M,N] = X[M,K]·W[N,K]ᵀ。W 每列 K 個 BF16 連續存放（GGUF ne=[K,N]）。需要 K % 8 == 0、N % 128 == 0。
// M ≤ 8 走逐列 GEMV（每個 warp 讀一列權重），其餘走 128×128 分塊。
void gemm_bf16w(const float* X, const uint16_t* W, float* Y, int M, int N, int K, cudaStream_t s);

// out[m,:] = table[ids[m],:]·scale（table 為 BF16，每列 dim 個值）
void embed_rows(const uint16_t* table, const int* ids, float* out, int M, int dim, float scale, cudaStream_t s);

// 逐列 RMSNorm：out = x·(mean(x²)+eps)^-0.5·w。w 為 nullptr 時不乘權重。rows 列，每列 n 個值連續存放；可 in-place。
void rmsnorm(const float* x, const float* w, float* out, int rows, int n, float eps, cudaStream_t s);

// residual += rmsnorm(x)·w
void rmsnorm_add(const float* x, const float* w, float* residual, int rows, int n, float eps, cudaStream_t s);

// NeoX 式 RoPE，in-place。x 為 [M][heads][hd]；第 i 對是 (i, i+hd/2)，角度 = pos[m]·inv_freq[i]，inv_freq[i]==0 的對不轉。
void rope_neox(float* x, const int* pos, const float* inv_freq, int M, int heads, int hd, cudaStream_t s);

// out[m,d] = gelu_tanh(g[m,d])·u[m·ustride + d]，g、out 為 [M][n]
void gelu_mul(const float* g, const float* u, int ustride, float* out, int M, int n, cudaStream_t s);

// out[i] = (proj[i] + bf16(tok[i])·tok_scale)·out_scale
void ple_combine(const float* proj, const uint16_t* tok, float* out, size_t n, float tok_scale, float out_scale, cudaStream_t s);

void scale(float* x, size_t n, float a, cudaStream_t s);

// x = cap·tanh(x/cap)
void softcap(float* x, size_t n, float cap, cudaStream_t s);

// x[m,:] += a·v，x 為 [M][n]、v 為 [n]（控制向量）
void add_vec_rows(float* x, const float* v, int M, int n, float a, cudaStream_t s);

// 因果注意力（scale 1.0，GQA）。q、out 為 [M][heads][hd]；kc、vc 為 [pos][kv_heads][hd]，已含 0..pos0+M-1。
// 第 m 列的位置 pos0+m，看得到 [lo, pos0+m]，window>0 時 lo = max(0, pos0+m-window+1)。hd 支援 256、512。
// ring>0 時快取是環狀緩衝，位置 p 存在第 p % ring 列（需 ring ≥ window + M）。
void attention(const float* q, const float* kc, const float* vc, float* out, int M, int pos0, int heads, int kv_heads, int hd, int window,
               int ring, cudaStream_t s);

// 每列的 argmax（同值取較小的 id）
void argmax_rows(const float* x, int rows, int n, int* out, cudaStream_t s);

// LoRA 的兩段低秩乘法（權重 FP32）：T[m,j] = Σ_i X[m,i]·A[j,i]（A 為 [r][in]）；Y[m,o] += scale·Σ_j T[m,j]·B[o,j]（B 為 [out][r]）
void lora_down(const float* X, const float* A, float* T, int M, int in, int r, cudaStream_t s);
void lora_up(const float* T, const float* B, float* Y, int M, int out, int r, float scale, cudaStream_t s);

// dst 的第 slot(pos0+m) 列 = src 的第 m 列；ring>0 時 slot(p) = p % ring，否則 slot(p) = p
void scatter_rows(const float* src, float* dst, int M, int width, int pos0, int ring, cudaStream_t s);

}  // namespace strata::gemma4::k
