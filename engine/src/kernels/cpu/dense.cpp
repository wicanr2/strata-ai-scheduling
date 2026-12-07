// CPU dense 運算的實作，介面見 strata/kernels/cpu/dense.hpp。
#include "strata/kernels/cpu/dense.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define SD_X86 1
#include <immintrin.h>
#define SD_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace strata::cpu {

// ---------------------------------------------------------------- 執行緒池

ThreadPool::ThreadPool(int threads) : threads_(std::max(1, threads)) {
    for (int i = 1; i < threads_; ++i) pool_.emplace_back([this, i] { worker(i); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
        ++generation_;
    }
    start_.notify_all();
    for (auto& t : pool_) t.join();
}

void ThreadPool::worker(int id) {
    uint64_t seen = 0;
    for (;;) {
        const std::function<void(int, int)>* fn = nullptr;
        int n = 0;
        {
            std::unique_lock<std::mutex> lk(mu_);
            start_.wait(lk, [&] { return generation_ != seen; });
            seen = generation_;
            if (stop_) return;
            fn = fn_;
            n = n_;
        }
        for (int i; (i = next_.fetch_add(1)) < n;) (*fn)(i, id);
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (--running_ == 0) done_.notify_one();
        }
    }
}

// 每個工作者在每一代都會醒來並遞減 running_ 一次；主執行緒等到 running_ 歸零才開下一代，所以不會有工作者跳過某一代。
void ThreadPool::parallel_for(int n, const std::function<void(int, int)>& fn) {
    if (n <= 0) return;
    if (threads_ == 1 || n == 1) {
        for (int i = 0; i < n; ++i) fn(i, 0);
        return;
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn_ = &fn;
        n_ = n;
        next_.store(0);
        running_ = threads_ - 1;
        ++generation_;
    }
    start_.notify_all();
    for (int i; (i = next_.fetch_add(1)) < n;) fn(i, 0);
    std::unique_lock<std::mutex> lk(mu_);
    done_.wait(lk, [&] { return running_ == 0; });
    fn_ = nullptr;
}

// ---------------------------------------------------------------- 基本工具

bool has_avx2_fma() {
#ifdef SD_X86
    static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
    return ok;
#else
    return false;
#endif
}

float bf16_to_f32(uint16_t v) {
    const uint32_t u = static_cast<uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {  // 次正規數：正規化尾數
            exp = 127 - 15 + 1;
            while (!(man & 0x400)) {
                man <<= 1;
                --exp;
            }
            bits = sign | (exp << 23) | ((man & 0x3ff) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x * 0.7071067811865476f)); }

// ---------------------------------------------------------------- GEMM

namespace {

constexpr int kNR = 16, kMR = 6, kKC = 512;

// panel[k * 16 + j] = W(n0 + j, k)，j ≥ nc 補 0
void pack_panel(const WRef& W, int n0, int nc, int K, float* panel) {
    if (nc < kNR) std::memset(panel, 0, sizeof(float) * static_cast<size_t>(K) * kNR);
    for (int j = 0; j < nc; ++j) {
        if (W.type == WType::BF16) {
            const uint16_t* row = static_cast<const uint16_t*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
            for (int k = 0; k < K; ++k) panel[static_cast<size_t>(k) * kNR + j] = bf16_to_f32(row[k]);
        } else if (W.type == WType::F16) {
            const uint16_t* row = static_cast<const uint16_t*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
            for (int k = 0; k < K; ++k) panel[static_cast<size_t>(k) * kNR + j] = f16_to_f32(row[k]);
        } else {
            const float* row = static_cast<const float*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
            for (int k = 0; k < K; ++k) panel[static_cast<size_t>(k) * kNR + j] = row[k];
        }
    }
}

template <int MR>
inline void micro_scalar(const float* A, int64_t lda, const float* panel, int kc, float* acc) {
    for (int k = 0; k < kc; ++k)
        for (int r = 0; r < MR; ++r) {
            const float a = A[static_cast<size_t>(r) * lda + k];
            for (int j = 0; j < kNR; ++j) acc[r * kNR + j] = std::fma(a, panel[static_cast<size_t>(k) * kNR + j], acc[r * kNR + j]);
        }
}

#ifdef SD_X86
template <int MR>
SD_AVX2 inline void micro_avx2(const float* A, int64_t lda, const float* panel, int kc, float* acc) {
    __m256 c[MR][2];
    for (int r = 0; r < MR; ++r) {
        c[r][0] = _mm256_loadu_ps(acc + r * kNR);
        c[r][1] = _mm256_loadu_ps(acc + r * kNR + 8);
    }
    for (int k = 0; k < kc; ++k) {
        const __m256 b0 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * kNR), b1 = _mm256_loadu_ps(panel + static_cast<size_t>(k) * kNR + 8);
        for (int r = 0; r < MR; ++r) {
            const __m256 a = _mm256_broadcast_ss(A + static_cast<size_t>(r) * lda + k);
            c[r][0] = _mm256_fmadd_ps(a, b0, c[r][0]);
            c[r][1] = _mm256_fmadd_ps(a, b1, c[r][1]);
        }
    }
    for (int r = 0; r < MR; ++r) {
        _mm256_storeu_ps(acc + r * kNR, c[r][0]);
        _mm256_storeu_ps(acc + r * kNR + 8, c[r][1]);
    }
}
#endif

template <int MR>
inline void micro(bool avx, const float* A, int64_t lda, const float* panel, int kc, float* acc) {
#ifdef SD_X86
    if (avx) {
        micro_avx2<MR>(A, lda, panel, kc, acc);
        return;
    }
#endif
    (void)avx;
    micro_scalar<MR>(A, lda, panel, kc, acc);
}

void micro_dispatch(bool avx, int mr, const float* A, int64_t lda, const float* panel, int kc, float* acc) {
    switch (mr) {
        case 6: micro<6>(avx, A, lda, panel, kc, acc); break;
        case 5: micro<5>(avx, A, lda, panel, kc, acc); break;
        case 4: micro<4>(avx, A, lda, panel, kc, acc); break;
        case 3: micro<3>(avx, A, lda, panel, kc, acc); break;
        case 2: micro<2>(avx, A, lda, panel, kc, acc); break;
        default: micro<1>(avx, A, lda, panel, kc, acc); break;
    }
}

}  // namespace

void gemm(ThreadPool& pool, int M, int N, int K, const float* A, int64_t lda, const WRef& W, const float* bias, float* C, int64_t ldc, bool add) {
    if (M <= 0 || N <= 0) return;
    if (add) {
        std::vector<float> tmp(static_cast<size_t>(M) * N);
        gemm(pool, M, N, K, A, lda, W, bias, tmp.data(), N, false);
        pool.parallel_for((M + 15) / 16, [&](int blk, int) {
            for (int r = blk * 16; r < std::min(M, blk * 16 + 16); ++r)
                for (int j = 0; j < N; ++j) C[static_cast<size_t>(r) * ldc + j] += tmp[static_cast<size_t>(r) * N + j];
        });
        return;
    }
    const bool avx = has_avx2_fma();
    const int np = (N + kNR - 1) / kNR;
    pool.parallel_for(np, [&](int pi, int) {
        thread_local std::vector<float> pn;
        pn.resize(static_cast<size_t>(K) * kNR);
        const int n0 = pi * kNR, nc = std::min(kNR, N - n0);
        pack_panel(W, n0, nc, K, pn.data());
        float acc[kMR * kNR];
        for (int k0 = 0; k0 < K; k0 += kKC) {
            const int kc = std::min(kKC, K - k0);
            for (int m0 = 0; m0 < M; m0 += kMR) {
                const int mr = std::min(kMR, M - m0);
                for (int r = 0; r < mr; ++r) {
                    float* crow = C + static_cast<size_t>(m0 + r) * ldc + n0;
                    for (int j = 0; j < kNR; ++j) {
                        float v = 0.0f;
                        if (j < nc) v = k0 == 0 ? (bias ? bias[n0 + j] : 0.0f) : crow[j];
                        acc[r * kNR + j] = v;
                    }
                }
                micro_dispatch(avx, mr, A + static_cast<size_t>(m0) * lda + k0, lda, pn.data() + static_cast<size_t>(k0) * kNR, kc, acc);
                for (int r = 0; r < mr; ++r) {
                    float* crow = C + static_cast<size_t>(m0 + r) * ldc + n0;
                    for (int j = 0; j < nc; ++j) crow[j] = acc[r * kNR + j];
                }
            }
        }
    });
}

// ---------------------------------------------------------------- LayerNorm、RoPE

void layer_norm_rows(ThreadPool& pool, const float* x, const float* w, const float* b, float* y, int rows, int D, float eps) {
    pool.parallel_for((rows + 31) / 32, [&](int blk, int) {
        for (int r = blk * 32; r < std::min(rows, blk * 32 + 32); ++r) {
            const float* xr = x + static_cast<size_t>(r) * D;
            double s = 0;
            for (int i = 0; i < D; ++i) s += xr[i];
            const double mu = s / D;
            double v = 0;
            for (int i = 0; i < D; ++i) v += (xr[i] - mu) * (xr[i] - mu);
            const float inv = static_cast<float>(1.0 / std::sqrt(v / D + eps));
            float* yr = y + static_cast<size_t>(r) * D;
            for (int i = 0; i < D; ++i) yr[i] = static_cast<float>(xr[i] - mu) * inv * w[i] + (b ? b[i] : 0.0f);
        }
    });
}

// 頻率與角度照 transformers 的 float32 算法：inv_freq = 1 / θ^(2i/D)，angle = pos · inv_freq
void rope_neox(ThreadPool& pool, float* x, int L, int H, int D, int64_t ld, float theta) {
    const int half = D / 2;
    std::vector<float> inv(half);
    for (int i = 0; i < half; ++i) inv[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(D));
    pool.parallel_for((L + 15) / 16, [&](int blk, int) {
        for (int p = blk * 16; p < std::min(L, blk * 16 + 16); ++p) {
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(p) * inv[i];
                const float c = std::cos(ang), s = std::sin(ang);
                for (int h = 0; h < H; ++h) {
                    float* r = x + static_cast<size_t>(p) * ld + static_cast<size_t>(h) * D;
                    const float x1 = r[i], x2 = r[i + half];
                    r[i] = x1 * c - x2 * s;
                    r[i + half] = x2 * c + x1 * s;
                }
            }
        }
    });
}

// ---------------------------------------------------------------- 注意力

namespace {

inline float dot_scalar(const float* a, const float* b, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    return s;
}

#ifdef SD_X86
SD_AVX2 inline float dot_avx2(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    alignas(32) float t[8];
    _mm256_store_ps(t, acc);
    float s = ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    for (; i < n; ++i) s += a[i] * b[i];
    return s;
}

SD_AVX2 inline void axpy_avx2(float a, const float* x, float* y, int n) {
    const __m256 va = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
    for (; i < n; ++i) y[i] += a * x[i];
}
#endif

inline float dot(bool avx, const float* a, const float* b, int n) {
#ifdef SD_X86
    if (avx) return dot_avx2(a, b, n);
#endif
    (void)avx;
    return dot_scalar(a, b, n);
}

inline void axpy(bool avx, float a, const float* x, float* y, int n) {
#ifdef SD_X86
    if (avx) {
        axpy_avx2(a, x, y, n);
        return;
    }
#endif
    (void)avx;
    for (int i = 0; i < n; ++i) y[i] += a * x[i];
}

}  // namespace

void attention_bidir(ThreadPool& pool, const float* q, const float* k, const float* v, float* out, int L, int H, int D, int64_t ld_q, int64_t ld_kv,
                     int64_t ld_out, int half_window, const uint8_t* key_valid, float scale) {
    constexpr int QB = 16;
    const bool avx = has_avx2_fma();
    const int nqb = (L + QB - 1) / QB;
    pool.parallel_for(H * nqb, [&](int task, int) {
        const int h = task / nqb, qb = task % nqb;
        thread_local std::vector<float> sc;
        sc.resize(static_cast<size_t>(L));
        for (int i = qb * QB; i < std::min(L, qb * QB + QB); ++i) {
            const int lo = half_window < 0 ? 0 : std::max(0, i - half_window);
            const int hi = half_window < 0 ? L - 1 : std::min(L - 1, i + half_window);
            const float* qi = q + static_cast<size_t>(i) * ld_q + static_cast<size_t>(h) * D;
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = lo; j <= hi; ++j) {
                if (key_valid && !key_valid[j]) {
                    sc[j] = -std::numeric_limits<float>::infinity();
                    continue;
                }
                sc[j] = dot(avx, qi, k + static_cast<size_t>(j) * ld_kv + static_cast<size_t>(h) * D, D) * scale;
                mx = std::max(mx, sc[j]);
            }
            float* oi = out + static_cast<size_t>(i) * ld_out + static_cast<size_t>(h) * D;
            std::fill(oi, oi + D, 0.0f);
            if (mx == -std::numeric_limits<float>::infinity()) continue;   // 沒有可看的鍵：輸出 0
            double sum = 0;
            for (int j = lo; j <= hi; ++j) {
                const float e = sc[j] == -std::numeric_limits<float>::infinity() ? 0.0f : std::exp(sc[j] - mx);
                sc[j] = e;
                sum += e;
            }
            const float inv = static_cast<float>(1.0 / sum);
            for (int j = lo; j <= hi; ++j)
                if (sc[j] != 0.0f) axpy(avx, sc[j] * inv, v + static_cast<size_t>(j) * ld_kv + static_cast<size_t>(h) * D, oi, D);
        }
    });
}

}  // namespace strata::cpu
