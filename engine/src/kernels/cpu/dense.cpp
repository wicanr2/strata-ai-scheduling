// CPU dense 運算的實作，介面見 strata/kernels/cpu/dense.hpp。
#include "strata/kernels/cpu/dense.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define SD_X86 1
#include <immintrin.h>
#define SD_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace strata::cpu {

// ---------------------------------------------------------------- 執行緒池

namespace {

// 自旋上限（µs）：STRATA_POOL_SPIN_US，預設 2000。伺服器逐 token 來回時，兩次前向之間有 0.3–1 ms 的 Python 處理；
// 上限短於這段空檔時，工作者每個 token 都要從 condvar 喚醒，Needle 3 的解碼在 ada 12 執行緒下從每 token 約 1.7 ms 變成 2.7–3.5 ms。
int spin_us() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_POOL_SPIN_US");
        const long x = e && *e ? std::strtol(e, nullptr, 10) : 2000;
        return static_cast<int>(std::clamp(x, 0L, 1000000L));
    }();
    return v;
}

// 自旋等 pred 成立，最多 spin_us() µs（每 64 次 pause 看一次時間）；逾時回傳 false，由呼叫端改用 condvar 睡眠
template <class Pred>
bool spin_until(Pred pred) {
    const auto t0 = std::chrono::steady_clock::now();
    const auto limit = std::chrono::microseconds(spin_us());
    for (unsigned i = 0;; ++i) {
        if (pred()) return true;
#ifdef SD_X86
        _mm_pause();
#endif
        if ((i & 63) == 63 && std::chrono::steady_clock::now() - t0 > limit) return false;
    }
}

}  // namespace

ThreadPool::ThreadPool(int threads) : threads_(std::max(1, threads)) {
    busy_.assign(static_cast<size_t>(threads_), 0.0);
    for (int i = 1; i < threads_; ++i) pool_.emplace_back([this, i] { worker(i); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
    }
    start_.notify_all();
    for (auto& t : pool_) t.join();
}

void ThreadPool::worker(int id) {
    uint64_t seen = 0;
    for (;;) {
        auto fresh = [&] { return generation_.load(std::memory_order_acquire) != seen; };
        if (!spin_until(fresh)) {
            std::unique_lock<std::mutex> lk(mu_);
            start_.wait(lk, fresh);
        }
        seen = generation_.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_relaxed)) return;
        const std::function<void(int, int)>* fn = fn_;
        const int n = n_;
        const bool prof = profile().on;  // P4 診斷用
        const auto a = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        for (int i; (i = next_.fetch_add(1)) < n;) (*fn)(i, id);
        if (prof) busy_[static_cast<size_t>(id)] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        if (running_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
            std::lock_guard<std::mutex> lk(mu_);
            done_.notify_one();
        }
    }
}

// 每個工作者在每一代都會醒來並遞減 running_ 一次；主執行緒等到 running_ 歸零才開下一代，所以不會有工作者跳過某一代，
// 也不會有上一代的工作者還在讀 fn_、n_、next_。
void ThreadPool::parallel_for(int n, const std::function<void(int, int)>& fn) {
    if (n <= 0) return;
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
    if (threads_ == 1 || n == 1) {
        const bool prof = profile().on && threads_ > 1;  // P4 診斷用：其他執行緒閒著
        const auto a = prof ? clk::now() : clk::time_point{};
        for (int i = 0; i < n; ++i) fn(i, 0);
        if (prof) {
            const double w = ms(clk::now() - a);
            profile().pfor_busy += w, profile().pfor_span += w * threads_;
        }
        return;
    }
    const bool prof = profile().on;
    if (prof) ++profile().pfor_calls;
    const auto t0 = prof ? clk::now() : clk::time_point{};
    {
        std::lock_guard<std::mutex> lk(mu_);
        fn_ = &fn;
        n_ = n;
        next_.store(0, std::memory_order_relaxed);
        running_.store(threads_ - 1, std::memory_order_relaxed);
        generation_.fetch_add(1, std::memory_order_release);
    }
    start_.notify_all();
    const auto ta = prof ? clk::now() : clk::time_point{};
    for (int i; (i = next_.fetch_add(1)) < n;) fn(i, 0);
    const auto tb = prof ? clk::now() : clk::time_point{};
    auto done = [&] { return running_.load(std::memory_order_acquire) == 0; };
    if (!spin_until(done)) {
        std::unique_lock<std::mutex> lk(mu_);
        done_.wait(lk, done);
    }
    if (prof) {
        double b = ms(tb - ta);
        for (int i = 1; i < threads_; ++i) b += busy_[static_cast<size_t>(i)];
        profile().pfor_busy += b, profile().pfor_span += ms(clk::now() - t0) * threads_;
    }
    fn_ = nullptr;
}

// ---------------------------------------------------------------- 量測

Profile& profile() {
    static Profile p;
    return p;
}

namespace {

// STRATA_DENSE_REF=1：GEMM、打包與注意力改走原本的實作（對照與量測用）
bool use_ref() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_DENSE_REF");
        return e && *e && *e != '0';
    }();
    return v;
}

// 最外層的入口才計時：gemm(add) 內部再呼叫 gemm 時不重複累計
struct Timed {
    static inline thread_local int depth = 0;
    double* acc = nullptr;
    std::chrono::steady_clock::time_point t0;
    explicit Timed(double Profile::*field) {
        if (depth++ == 0 && profile().on) {
            acc = &(profile().*field);
            t0 = std::chrono::steady_clock::now();
        }
    }
    ~Timed() {
        --depth;
        if (acc) *acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
};

}  // namespace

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

#ifdef SD_X86
namespace {
SD_AVX2 __m256 exp256(__m256 x);
}

// PyTorch 的 Vectorized<float>::erf（aten/src/ATen/cpu/vec/vec256/vec256_float.h）同款：
// erf(|x|) = 1 − t·(a1 + t·(a2 + t·(a3 + t·(a4 + t·a5))))·exp(−x²)，t = 1 / (1 + p·|x|)，再補回正負號
SD_AVX2 static void gelu_mul_avx2(const float* u, const float* gate, float* out, int n) {
    const __m256 sign_mask = _mm256_set1_ps(-0.0f), one = _mm256_set1_ps(1.0f), half = _mm256_set1_ps(0.5f), rs2 = _mm256_set1_ps(0.7071067811865476f);
    const __m256 p = _mm256_set1_ps(0.3275911f), a1 = _mm256_set1_ps(0.254829592f), a2 = _mm256_set1_ps(-0.284496736f),
                 a3 = _mm256_set1_ps(1.421413741f), a4 = _mm256_set1_ps(-1.453152027f), a5 = _mm256_set1_ps(1.061405429f);
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 x = _mm256_loadu_ps(u + i);
        const __m256 z = _mm256_mul_ps(x, rs2);
        const __m256 sgn = _mm256_and_ps(z, sign_mask), az = _mm256_andnot_ps(sign_mask, z);
        const __m256 t = _mm256_div_ps(one, _mm256_fmadd_ps(p, az, one));
        __m256 r = _mm256_fmadd_ps(a5, t, a4);
        r = _mm256_fmadd_ps(r, t, a3);
        r = _mm256_fmadd_ps(r, t, a2);
        r = _mm256_fmadd_ps(r, t, a1);
        r = _mm256_mul_ps(r, t);
        const __m256 e = exp256(_mm256_xor_ps(_mm256_mul_ps(az, az), sign_mask));
        const __m256 erf = _mm256_xor_ps(_mm256_fnmadd_ps(r, e, one), sgn);
        const __m256 g = _mm256_mul_ps(_mm256_mul_ps(half, x), _mm256_add_ps(one, erf));
        _mm256_storeu_ps(out + i, _mm256_mul_ps(g, _mm256_loadu_ps(gate + i)));
    }
    for (; i < n; ++i) out[i] = gelu_erf(u[i]) * gate[i];
}
#endif

void gelu_mul(const float* u, const float* gate, float* out, int n) {
#ifdef SD_X86
    if (has_avx2_fma() && !use_ref()) {
        gelu_mul_avx2(u, gate, out, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) out[i] = gelu_erf(u[i]) * gate[i];
}

#ifdef SD_X86
namespace {
SD_AVX2 inline __m256 sigmoid256(__m256 v) {
    const __m256 one = _mm256_set1_ps(1.0f);
    return _mm256_div_ps(one, _mm256_add_ps(one, exp256(_mm256_xor_ps(v, _mm256_set1_ps(-0.0f)))));
}
SD_AVX2 void sigmoid_mul_avx2(const float* g, float* x, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), sigmoid256(_mm256_loadu_ps(g + i))));
    for (; i < n; ++i) x[i] *= 1.0f / (1.0f + std::exp(-g[i]));
}
SD_AVX2 void silu_avx2(const float* x, float* y, int n) {
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(y + i, _mm256_mul_ps(v, sigmoid256(v)));
    }
    for (; i < n; ++i) y[i] = x[i] * (1.0f / (1.0f + std::exp(-x[i])));
}
}  // namespace
#endif

void sigmoid_mul(const float* g, float* x, int n) {
#ifdef SD_X86
    if (has_avx2_fma() && !use_ref()) {
        sigmoid_mul_avx2(g, x, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) x[i] *= 1.0f / (1.0f + std::exp(-g[i]));
}

void silu(const float* x, float* y, int n) {
#ifdef SD_X86
    if (has_avx2_fma() && !use_ref()) {
        silu_avx2(x, y, n);
        return;
    }
#endif
    for (int i = 0; i < n; ++i) y[i] = x[i] * (1.0f / (1.0f + std::exp(-x[i])));
}

// ---------------------------------------------------------------- CQ

namespace {

// 第 k 個索引：LSB 先的位元流，佔位元 [k*bits, (k+1)*bits)
inline int cq_index(const uint8_t* row, int64_t k, int bits, int64_t row_bytes) {
    switch (bits) {
        case 1: return (row[k >> 3] >> (k & 7)) & 1;
        case 2: return (row[k >> 2] >> ((k & 3) * 2)) & 3;
        case 4: return (row[k >> 1] >> ((k & 1) * 4)) & 15;
        default: {
            const int64_t bit = k * bits, b = bit >> 3;
            unsigned v = row[b];
            if (b + 1 < row_bytes) v |= static_cast<unsigned>(row[b + 1]) << 8;
            return static_cast<int>((v >> (bit & 7)) & ((1u << bits) - 1));
        }
    }
}

}  // namespace

#ifdef SD_X86
namespace {
// group 是 8 的倍數時的 AVX2 版：h = 1、2、4 的蝶形在暫存器內以置換完成，h ≥ 8 逐 8 個做；
// 每個蝶形仍是同一對元素的 a + b 與 a − b，最後乘 s，結果與純量版逐位元相同。
SD_AVX2 void hadamard_groups_avx2(float* x, int n, int group, float s) {
    const __m256 sv = _mm256_set1_ps(s);
    for (int g0 = 0; g0 < n; g0 += group) {
        float* z = x + g0;
        for (int j = 0; j < group; j += 8) {
            __m256 v = _mm256_loadu_ps(z + j);
            __m256 y = _mm256_permute_ps(v, 0xB1);                                    // h = 1：交換相鄰
            v = _mm256_blend_ps(_mm256_add_ps(v, y), _mm256_sub_ps(y, v), 0xAA);
            y = _mm256_permute_ps(v, 0x4E);                                           // h = 2
            v = _mm256_blend_ps(_mm256_add_ps(v, y), _mm256_sub_ps(y, v), 0xCC);
            y = _mm256_permute2f128_ps(v, v, 1);                                      // h = 4
            v = _mm256_blend_ps(_mm256_add_ps(v, y), _mm256_sub_ps(y, v), 0xF0);
            _mm256_storeu_ps(z + j, v);
        }
        for (int h = 8; h < group; h *= 2)
            for (int i = 0; i < group; i += 2 * h)
                for (int j = i; j < i + h; j += 8) {
                    const __m256 a = _mm256_loadu_ps(z + j), b = _mm256_loadu_ps(z + j + h);
                    _mm256_storeu_ps(z + j, _mm256_add_ps(a, b));
                    _mm256_storeu_ps(z + j + h, _mm256_sub_ps(a, b));
                }
        for (int j = 0; j < group; j += 8) _mm256_storeu_ps(z + j, _mm256_mul_ps(_mm256_loadu_ps(z + j), sv));
    }
}
}  // namespace
#endif

void hadamard_groups(float* x, int n, int group) {
    const float s = static_cast<float>(1.0 / std::sqrt(static_cast<double>(group)));
#ifdef SD_X86
    if (group % 8 == 0 && has_avx2_fma() && !use_ref()) {
        hadamard_groups_avx2(x, n, group, s);
        return;
    }
#endif
    for (int g0 = 0; g0 < n; g0 += group) {
        float* z = x + g0;
        for (int h = 1; h < group; h *= 2)
            for (int i = 0; i < group; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float a = z[j], b = z[j + h];
                    z[j] = a + b;
                    z[j + h] = a - b;
                }
        for (int j = 0; j < group; ++j) z[j] *= s;
    }
}

WRef cq_rows(const WRef& W, int64_t row0) {
    WRef r = W;
    r.p = static_cast<const uint8_t*>(W.p) + row0 * W.ld;
    const int64_t groups_per_row = W.ld * 8 / W.bits / W.group;
    r.norms = W.norms + row0 * groups_per_row;
    return r;
}

void cq_dequant_row(const WRef& W, int64_t row, int K, float* out) {
    const int G = W.group, Kp = (K + G - 1) / G * G;
    const uint8_t* r = static_cast<const uint8_t*>(W.p) + row * W.ld;
    const uint16_t* nr = W.norms + row * (Kp / G);
    thread_local std::vector<float> tmp;
    tmp.resize(static_cast<size_t>(Kp));
    for (int g = 0; g < Kp / G; ++g) {
        const float s = f16_to_f32(nr[g]);
        for (int t = 0; t < G; ++t) tmp[static_cast<size_t>(g) * G + t] = W.codebook[cq_index(r, static_cast<int64_t>(g) * G + t, W.bits, W.ld)] * s;
    }
    hadamard_groups(tmp.data(), Kp, G);
    std::memcpy(out, tmp.data(), sizeof(float) * static_cast<size_t>(K));
}


// ---------------------------------------------------------------- CQ 小 M（解碼）
//
// M ≤ 4 時不打包 panel：直接讀每列的索引，在暫存器裡查碼本、乘旋轉後的 activation。
//   M = 1：一次 4 列，組範數先乘進碼本（與 panel 路徑的 codebook[idx]·s 相同），每列一個累加器；
//          2-bit 每 16 個索引從記憶體廣播一次 32 位元，4-bit 每 8 個。
//   M = 2–4：逐列，組內累加後乘組範數。
// 2-bit 與 4-bit 走 AVX2，累加順序與 panel 路徑不同，結果不逐位元相同（差在捨入）。

#ifdef SD_X86
namespace {

SD_AVX2 inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

SD_AVX2 inline __m256i bcast32(const uint8_t* p) { return _mm256_castps_si256(_mm256_broadcast_ss(reinterpret_cast<const float*>(p))); }

// 列 n 的 M 個輸出。A 是旋轉後的 activation（M 列、列距 lda、長 Kp）。
template <int BITS>
SD_AVX2 void cq_row_dot(const WRef& W, int64_t n, int Kp, const float* A, int64_t lda, int M, float* out) {
    const int G = W.group, ng = Kp / G;
    const uint8_t* row = static_cast<const uint8_t*>(W.p) + n * W.ld;
    const uint16_t* nr = W.norms + n * ng;
    alignas(32) float cb[16] = {};
    for (int i = 0; i < (1 << BITS); ++i) cb[i] = W.codebook[i];
    const __m256 cb0 = _mm256_load_ps(cb), cb1 = _mm256_load_ps(cb + 8);
    const __m256i sh = BITS == 2 ? _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14) : _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i mask = _mm256_set1_epi32((1 << BITS) - 1);
    __m256 acc[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    for (int g = 0; g < ng; ++g) {
        __m256 part[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
        for (int k = g * G; k < (g + 1) * G; k += 8) {
            uint32_t bits;
            if (BITS == 2) {
                uint16_t v;
                std::memcpy(&v, row + k / 4, 2);
                bits = v;
            } else {
                std::memcpy(&bits, row + k / 2, 4);
            }
            const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(bits)), sh), mask);
            __m256 w = _mm256_permutevar8x32_ps(cb0, idx);
            if (BITS == 4) w = _mm256_blendv_ps(w, _mm256_permutevar8x32_ps(cb1, idx), _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)));
            for (int m = 0; m < M; ++m) part[m] = _mm256_fmadd_ps(_mm256_loadu_ps(A + m * lda + k), w, part[m]);
        }
        const __m256 s = _mm256_set1_ps(f16_to_f32(nr[g]));
        for (int m = 0; m < M; ++m) acc[m] = _mm256_fmadd_ps(part[m], s, acc[m]);
    }
    for (int m = 0; m < M; ++m) out[m] = hsum8(acc[m]);
}

// M = 1：列 n0 .. n0+3 的輸出（nr < 4 時重複最後一列，只寫前 nr 個）。a 是旋轉後的 activation，長 Kp。
template <int BITS>
SD_AVX2 void cq_dot4(const WRef& W, int64_t n0, int nr, int Kp, const float* a, float* out) {
    const int G = W.group, ng = Kp / G;
    const uint8_t* row[4];
    const uint16_t* nrm[4];
    for (int r = 0; r < 4; ++r) {
        const int64_t n = n0 + std::min(r, nr - 1);
        row[r] = static_cast<const uint8_t*>(W.p) + n * W.ld;
        nrm[r] = W.norms + n * ng;
    }
    alignas(32) float cb[16] = {};
    for (int i = 0; i < (1 << BITS); ++i) cb[i] = W.codebook[i];
    const __m256 cb0 = _mm256_load_ps(cb), cb1 = _mm256_load_ps(cb + 8);
    const __m256i mask = _mm256_set1_epi32((1 << BITS) - 1);
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps(), acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
    if (BITS == 2) {
        const __m256i sh0 = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14), sh1 = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        for (int g = 0; g < ng; ++g) {
            const __m256 c0 = _mm256_mul_ps(cb0, _mm256_set1_ps(f16_to_f32(nrm[0][g])));
            const __m256 c1 = _mm256_mul_ps(cb0, _mm256_set1_ps(f16_to_f32(nrm[1][g])));
            const __m256 c2 = _mm256_mul_ps(cb0, _mm256_set1_ps(f16_to_f32(nrm[2][g])));
            const __m256 c3 = _mm256_mul_ps(cb0, _mm256_set1_ps(f16_to_f32(nrm[3][g])));
            for (int k = g * G; k < (g + 1) * G; k += 16) {
                const __m256 a0 = _mm256_loadu_ps(a + k), a1 = _mm256_loadu_ps(a + k + 8);
#define SD_CQ2_ROW(R, C, ACC)                                                                                          \
    {                                                                                                                  \
        const __m256i b = bcast32(row[R] + k / 4);                                                                     \
        ACC = _mm256_fmadd_ps(a0, _mm256_permutevar8x32_ps(C, _mm256_and_si256(_mm256_srlv_epi32(b, sh0), mask)), ACC); \
        ACC = _mm256_fmadd_ps(a1, _mm256_permutevar8x32_ps(C, _mm256_and_si256(_mm256_srlv_epi32(b, sh1), mask)), ACC); \
    }
                SD_CQ2_ROW(0, c0, acc0)
                SD_CQ2_ROW(1, c1, acc1)
                SD_CQ2_ROW(2, c2, acc2)
                SD_CQ2_ROW(3, c3, acc3)
#undef SD_CQ2_ROW
            }
        }
    } else {
        const __m256i sh = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        __m256* accs[4] = {&acc0, &acc1, &acc2, &acc3};
        for (int g = 0; g < ng; ++g) {
            for (int r = 0; r < 4; ++r) {
                const __m256 s = _mm256_set1_ps(f16_to_f32(nrm[r][g]));
                const __m256 c0 = _mm256_mul_ps(cb0, s), c1 = _mm256_mul_ps(cb1, s);
                __m256 acc = *accs[r];
                for (int k = g * G; k < (g + 1) * G; k += 8) {
                    const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(bcast32(row[r] + k / 2), sh), mask);
                    const __m256 w = _mm256_blendv_ps(_mm256_permutevar8x32_ps(c0, idx), _mm256_permutevar8x32_ps(c1, idx),
                                                      _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)));
                    acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), w, acc);
                }
                *accs[r] = acc;
            }
        }
    }
    const float o[4] = {hsum8(acc0), hsum8(acc1), hsum8(acc2), hsum8(acc3)};
    for (int r = 0; r < nr; ++r) out[r] = o[r];
}

}  // namespace
#endif

namespace {

bool cq_gemv_ok(const WRef& W, int M) {
#ifdef SD_X86
    return M <= 4 && W.type == WType::CQ && (W.bits == 2 || W.bits == 4) && W.group % 16 == 0 && has_avx2_fma() && !use_ref();
#else
    (void)W, (void)M;
    return false;
#endif
}

// A 的 M 列複製到 rot（列距 Kp，K 之後補 0）並每 G 個乘 Hadamard
void cq_rotate(ThreadPool& pool, int M, int K, int Kp, int G, const float* A, int64_t lda, float* rot) {
    pool.parallel_for((M + 7) / 8, [&](int blk, int) {
        for (int r = blk * 8; r < std::min(M, blk * 8 + 8); ++r) {
            float* d = rot + static_cast<size_t>(r) * Kp;
            std::memcpy(d, A + static_cast<size_t>(r) * lda, sizeof(float) * static_cast<size_t>(K));
            std::fill(d + K, d + Kp, 0.0f);
            hadamard_groups(d, Kp, G);
        }
    });
}

// 多個 CQ 權重共用同一個已旋轉的輸入（M 列、列距 Kp）：所有輸出列切成一組工作，一次分派。
void cq_gemv_multi(ThreadPool& pool, int M, int Kp, const float* rot, const GemmOut* outs, int n_outs) {
#ifdef SD_X86
    int rows = 0;
    for (int i = 0; i < n_outs; ++i) rows += outs[i].N;
    // 每個工作的列數：4 的倍數，讓每條執行緒約有 4 個工作，上限 64
    const int want = std::max(1, pool.size() * 4);
    const int per = std::min(64, std::max(4, ((rows + want - 1) / want + 3) / 4 * 4));
    struct Task {
        int out, n0, nr;
    };
    std::vector<Task> tasks;
    for (int i = 0; i < n_outs; ++i)
        for (int n0 = 0; n0 < outs[i].N; n0 += per) tasks.push_back({i, n0, std::min(per, outs[i].N - n0)});
    pool.parallel_for(static_cast<int>(tasks.size()), [&](int ti, int) {
        const Task& t = tasks[static_cast<size_t>(ti)];
        const GemmOut& o = outs[t.out];
        const WRef& W = o.W;
        if (M == 1) {
            float v[4];
            for (int n = t.n0; n < t.n0 + t.nr; n += 4) {
                const int nr = std::min(4, t.n0 + t.nr - n);
                if (W.bits == 2) cq_dot4<2>(W, n, nr, Kp, rot, v);
                else cq_dot4<4>(W, n, nr, Kp, rot, v);
                for (int r = 0; r < nr; ++r) o.C[n + r] = v[r] + (o.bias ? o.bias[n + r] : 0.0f);
            }
        } else {
            float v[4];
            for (int n = t.n0; n < t.n0 + t.nr; ++n) {
                if (W.bits == 2) cq_row_dot<2>(W, n, Kp, rot, Kp, M, v);
                else cq_row_dot<4>(W, n, Kp, rot, Kp, M, v);
                for (int m = 0; m < M; ++m) o.C[static_cast<size_t>(m) * o.ldc + n] = v[m] + (o.bias ? o.bias[n] : 0.0f);
            }
        }
    });
#else
    (void)pool, (void)M, (void)Kp, (void)rot, (void)outs, (void)n_outs;
#endif
}

}  // namespace

// ---------------------------------------------------------------- GEMM

namespace {

constexpr int kNR = 16, kMR = 6, kKC = 512;

// panel[k * 16 + j] = W(n0 + j, k)，j ≥ nc 補 0。CQ 時是旋轉域的權重 codebook[idx] · norm（K 已補到 group 的倍數）。
void pack_panel_ref(const WRef& W, int n0, int nc, int K, float* panel) {
    if (nc < kNR) std::memset(panel, 0, sizeof(float) * static_cast<size_t>(K) * kNR);
    for (int j = 0; j < nc; ++j) {
        if (W.type == WType::CQ) {
            const uint8_t* row = static_cast<const uint8_t*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
            const int G = W.group;
            const uint16_t* nr = W.norms + static_cast<size_t>(n0 + j) * (K / G);
            for (int g = 0; g < K / G; ++g) {
                const float s = f16_to_f32(nr[g]);
                for (int t = 0; t < G; ++t) {
                    const int k = g * G + t;
                    panel[static_cast<size_t>(k) * kNR + j] = W.codebook[cq_index(row, k, W.bits, W.ld)] * s;
                }
            }
        } else if (W.type == WType::BF16) {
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

#ifdef SD_X86
bool has_f16c() {
    static const bool ok = __builtin_cpu_supports("f16c");
    return ok;
}

// 8 列 × 8 欄的 r[0..8)（第 i 列是 r[i]）原地轉置成第 i 欄
__attribute__((target("avx2,fma,f16c"))) inline void transpose8(__m256* r) {
    const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]), t1 = _mm256_unpackhi_ps(r[0], r[1]);
    const __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]), t3 = _mm256_unpackhi_ps(r[2], r[3]);
    const __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]), t5 = _mm256_unpackhi_ps(r[4], r[5]);
    const __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]), t7 = _mm256_unpackhi_ps(r[6], r[7]);
    const __m256 u0 = _mm256_shuffle_ps(t0, t2, 0x44), u1 = _mm256_shuffle_ps(t0, t2, 0xee);
    const __m256 u2 = _mm256_shuffle_ps(t1, t3, 0x44), u3 = _mm256_shuffle_ps(t1, t3, 0xee);
    const __m256 u4 = _mm256_shuffle_ps(t4, t6, 0x44), u5 = _mm256_shuffle_ps(t4, t6, 0xee);
    const __m256 u6 = _mm256_shuffle_ps(t5, t7, 0x44), u7 = _mm256_shuffle_ps(t5, t7, 0xee);
    r[0] = _mm256_permute2f128_ps(u0, u4, 0x20), r[1] = _mm256_permute2f128_ps(u1, u5, 0x20);
    r[2] = _mm256_permute2f128_ps(u2, u6, 0x20), r[3] = _mm256_permute2f128_ps(u3, u7, 0x20);
    r[4] = _mm256_permute2f128_ps(u0, u4, 0x31), r[5] = _mm256_permute2f128_ps(u1, u5, 0x31);
    r[6] = _mm256_permute2f128_ps(u2, u6, 0x31), r[7] = _mm256_permute2f128_ps(u3, u7, 0x31);
}

// pack_panel 的 AVX2 版（F32、F16、BF16、2／4-bit CQ，且 nc == kNR）：每 8 個 k 讀 16 列、轉成 float、轉置後連續寫出。
// F16 用 F16C 的 vcvtph2ps，對次正規數、無窮大與一般值都是精確轉換，與 f16_to_f32 相同；K 的尾數交給純量迴圈。
// CQ 的 8 個索引以位移與遮罩取出、permutevar 查碼本，再乘組範數，與 pack_panel_ref 的 codebook[idx]·s 相同（K 已補到 group 的倍數，group 是 8 的倍數）。
__attribute__((target("avx2,fma,f16c"))) void pack_panel16_avx2(const WRef& W, int n0, int K, float* panel) {
    const int K8 = K / 8 * 8;
    __m256 cb0 = _mm256_setzero_ps(), cb1 = _mm256_setzero_ps();
    __m256i sh = _mm256_setzero_si256(), mask = _mm256_setzero_si256();
    if (W.type == WType::CQ) {
        alignas(32) float cb[16] = {};
        for (int i = 0; i < (1 << W.bits); ++i) cb[i] = W.codebook[i];
        cb0 = _mm256_load_ps(cb), cb1 = _mm256_load_ps(cb + 8);
        sh = W.bits == 2 ? _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14) : _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
        mask = _mm256_set1_epi32((1 << W.bits) - 1);
    }
    for (int k = 0; k < K8; k += 8) {
        __m256 r[16];
        for (int j = 0; j < 16; ++j) {
            const size_t off = static_cast<size_t>(n0 + j) * W.ld + k;
            if (W.type == WType::CQ) {
                const uint8_t* row = static_cast<const uint8_t*>(W.p) + static_cast<size_t>(n0 + j) * W.ld;
                uint32_t bits = 0;
                if (W.bits == 2) {
                    uint16_t v;
                    std::memcpy(&v, row + k / 4, 2);
                    bits = v;
                } else {
                    std::memcpy(&bits, row + k / 2, 4);
                }
                const __m256i idx = _mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(bits)), sh), mask);
                __m256 w = _mm256_permutevar8x32_ps(cb0, idx);
                if (W.bits == 4) w = _mm256_blendv_ps(w, _mm256_permutevar8x32_ps(cb1, idx), _mm256_castsi256_ps(_mm256_slli_epi32(idx, 28)));
                const float s = f16_to_f32(W.norms[static_cast<size_t>(n0 + j) * (K / W.group) + k / W.group]);
                r[j] = _mm256_mul_ps(w, _mm256_set1_ps(s));
            } else if (W.type == WType::F16) {
                r[j] = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const uint16_t*>(W.p) + off)));
            } else if (W.type == WType::BF16) {
                const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const uint16_t*>(W.p) + off));
                r[j] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
            } else {
                r[j] = _mm256_loadu_ps(static_cast<const float*>(W.p) + off);
            }
        }
        transpose8(r);
        transpose8(r + 8);
        for (int t = 0; t < 8; ++t) {
            _mm256_storeu_ps(panel + static_cast<size_t>(k + t) * kNR, r[t]);
            _mm256_storeu_ps(panel + static_cast<size_t>(k + t) * kNR + 8, r[8 + t]);
        }
    }
    for (int j = 0; j < 16; ++j)
        for (int k = K8; k < K; ++k) {
            const size_t off = static_cast<size_t>(n0 + j) * W.ld + k;
            panel[static_cast<size_t>(k) * kNR + j] = W.type == WType::F16    ? f16_to_f32(static_cast<const uint16_t*>(W.p)[off])
                                                      : W.type == WType::BF16 ? bf16_to_f32(static_cast<const uint16_t*>(W.p)[off])
                                                                              : static_cast<const float*>(W.p)[off];
        }
}
#endif

void pack_panel(const WRef& W, int n0, int nc, int K, float* panel) {
#ifdef SD_X86
    const bool cq_ok = W.type != WType::CQ || ((W.bits == 2 || W.bits == 4) && W.group % 8 == 0 && K % W.group == 0);
    if (nc == kNR && cq_ok && has_avx2_fma() && has_f16c() && !use_ref()) {
        pack_panel16_avx2(W, n0, K, panel);
        return;
    }
#endif
    pack_panel_ref(W, n0, nc, K, panel);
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

void gemm_core(ThreadPool& pool, int M, int N, int K, const float* A, int64_t lda, const WRef& W, const float* bias, float* C, int64_t ldc);
void gemm_packed(ThreadPool& pool, int M, int N, int K, const float* A, int64_t lda, const WRef& W, const float* bias, float* C, int64_t ldc,
                 bool add);
bool packed_ok(int M);

}  // namespace

void gemm(ThreadPool& pool, int M, int N, int K, const float* A, int64_t lda, const WRef& W, const float* bias, float* C, int64_t ldc, bool add) {
    const Timed timed(&Profile::gemm);
    if (Timed::depth == 1 && profile().on) ++profile().gemm_calls;
    if (M <= 0 || N <= 0) return;
    if (add && W.type != WType::CQ && packed_ok(M)) {
        gemm_packed(pool, M, N, K, A, lda, W, bias, C, ldc, true);
        return;
    }
    if (add) {
        std::vector<float> tmp(static_cast<size_t>(M) * N);
        gemm(pool, M, N, K, A, lda, W, bias, tmp.data(), N, false);
        pool.parallel_for((M + 15) / 16, [&](int blk, int) {
            for (int r = blk * 16; r < std::min(M, blk * 16 + 16); ++r)
                for (int j = 0; j < N; ++j) C[static_cast<size_t>(r) * ldc + j] += tmp[static_cast<size_t>(r) * N + j];
        });
        return;
    }
    if (W.type == WType::CQ) {
        const int G = W.group, Kp = (K + G - 1) / G * G;
        std::vector<float> rot(static_cast<size_t>(M) * Kp);
        cq_rotate(pool, M, K, Kp, G, A, lda, rot.data());
        if (cq_gemv_ok(W, M)) {
            const GemmOut o{W, N, bias, C, ldc};
            cq_gemv_multi(pool, M, Kp, rot.data(), &o, 1);
        }
        else if (packed_ok(M)) gemm_packed(pool, M, N, Kp, rot.data(), Kp, W, bias, C, ldc, false);
        else gemm_core(pool, M, N, Kp, rot.data(), Kp, W, bias, C, ldc);
        return;
    }
    if (packed_ok(M)) gemm_packed(pool, M, N, K, A, lda, W, bias, C, ldc, false);
    else gemm_core(pool, M, N, K, A, lda, W, bias, C, ldc);
}

void gemm_multi(ThreadPool& pool, int M, int K, const float* A, int64_t lda, const GemmOut* outs, int n_outs) {
    if (M <= 0 || n_outs <= 0) return;
    bool fused = outs[0].W.type == WType::CQ;
    for (int i = 0; i < n_outs && fused; ++i) fused = cq_gemv_ok(outs[i].W, M) && outs[i].W.group == outs[0].W.group;
    if (!fused) {
        for (int i = 0; i < n_outs; ++i) gemm(pool, M, outs[i].N, K, A, lda, outs[i].W, outs[i].bias, outs[i].C, outs[i].ldc, false);
        return;
    }
    const Timed timed(&Profile::gemm);
    if (Timed::depth == 1 && profile().on) ++profile().gemm_calls;
    const int G = outs[0].W.group, Kp = (K + G - 1) / G * G;
    std::vector<float> rot(static_cast<size_t>(M) * Kp);
    cq_rotate(pool, M, K, Kp, G, A, lda, rot.data());
    cq_gemv_multi(pool, M, Kp, rot.data(), outs, n_outs);
}

namespace {

void gemm_core(ThreadPool& pool, int M, int N, int K, const float* A, int64_t lda, const WRef& W, const float* bias, float* C, int64_t ldc) {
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

}  // namespace

// ---------------------------------------------------------------- 打包 GEMM 與分塊注意力（AVX2）
//
// gemm：M ≥ 16 且有 AVX2 時，A 依 6 列一組打包成 [k][6]，W 依 16 欄一組打包成 [k][16]（各一次），
// 再沿 M、N 兩維切成任務；任務內 K 每 256 一段，B 的一段（16 KB）留在 L1、A 的區塊留在 L2。
// 每個輸出元素仍是從 bias 起、沿 k 依序 FMA，與 gemm_core 的運算順序相同，結果逐位元一致。
// attention_bidir：每頭每 24 個查詢一塊，QKᵀ 與 PV 都用同一個 6×16 微核心；softmax 用向量化 exp。
// STRATA_DENSE_REF=1 時改走原本的實作（對照與量測用）。

namespace {


constexpr int kKB = 256;  // 打包 GEMM 的 K 分段

#ifdef SD_X86
// C[r][0..16) (r < mr、欄 < nc) = init + Σ_k Ap[k*6 + r] · B[k*ldb + j]
// init：accumulate 時為 C 原值，否則為 bias（可為 nullptr，即 0）
SD_AVX2 void kern6x16(int kc, const float* Ap, const float* B, int64_t ldb, float* C, int64_t ldc, int mr, int nc, bool accumulate,
                      const float* bias) {
    // 累加器用 12 個具名變數：寫成陣列時 GCC 會給它堆疊位址，內層迴圈每次 FMA 後都寫回堆疊
    alignas(32) float tmp[6 * 16];
    alignas(32) float bb[16] = {};
    const bool edge = mr < 6 || nc < 16;
    const float* src;
    int64_t ls;
    if (accumulate) {
        if (edge) {
            std::memset(tmp, 0, sizeof tmp);
            for (int r = 0; r < mr; ++r) std::memcpy(tmp + r * 16, C + static_cast<size_t>(r) * ldc, sizeof(float) * nc);
            src = tmp, ls = 16;
        } else {
            src = C, ls = ldc;
        }
    } else {
        if (bias) std::memcpy(bb, bias, sizeof(float) * nc);
        src = bb, ls = 0;
    }
#define SD_LD(r) \
    __m256 c##r##0 = _mm256_loadu_ps(src + (r) * ls), c##r##1 = _mm256_loadu_ps(src + (r) * ls + 8);
    SD_LD(0) SD_LD(1) SD_LD(2) SD_LD(3) SD_LD(4) SD_LD(5)
#undef SD_LD
    for (int k = 0; k < kc; ++k) {
        const float* b = B + static_cast<size_t>(k) * ldb;
        const __m256 b0 = _mm256_loadu_ps(b), b1 = _mm256_loadu_ps(b + 8);
        const float* a = Ap + static_cast<size_t>(k) * 6;
#define SD_FMA(r)                                  \
    {                                              \
        const __m256 x = _mm256_broadcast_ss(a + (r)); \
        c##r##0 = _mm256_fmadd_ps(x, b0, c##r##0);   \
        c##r##1 = _mm256_fmadd_ps(x, b1, c##r##1);   \
    }
        SD_FMA(0) SD_FMA(1) SD_FMA(2) SD_FMA(3) SD_FMA(4) SD_FMA(5)
#undef SD_FMA
    }
    float* dst = edge ? tmp : C;
    const int64_t ld = edge ? 16 : ldc;
#define SD_ST(r) _mm256_storeu_ps(dst + (r) * ld, c##r##0), _mm256_storeu_ps(dst + (r) * ld + 8, c##r##1);
    SD_ST(0) SD_ST(1) SD_ST(2) SD_ST(3) SD_ST(4) SD_ST(5)
#undef SD_ST
    if (edge)
        for (int r = 0; r < mr; ++r) std::memcpy(C + static_cast<size_t>(r) * ldc, tmp + r * 16, sizeof(float) * nc);
}

// exp：Cephes 的多項式（avx_mathfun 同款），相對誤差約 2 ulp；x 先夾在 [-88.38, 88.38]
SD_AVX2 __m256 exp256(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-88.3762626647949f)), _mm256_set1_ps(88.3762626647949f));
    __m256 fx = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), _mm256_set1_ps(0.5f));
    fx = _mm256_floor_ps(fx);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(0.693359375f), x);
    x = _mm256_fnmadd_ps(fx, _mm256_set1_ps(-2.12194440e-4f), x);
    __m256 y = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(x, x), _mm256_add_ps(x, _mm256_set1_ps(1.0f)));
    const __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvttps_epi32(fx), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(e));
}

SD_AVX2 inline float hmax256(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

SD_AVX2 inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

// p[0..n) = valid ? exp(scale·s - max) / Σ : 0；valid 為 [lo, hi] 且 key_valid（可為 nullptr）。全部無效時全為 0。
SD_AVX2 void softmax_row(float* s, int n, int lo, int hi, const uint8_t* kv, float scale) {
    const float ninf = -std::numeric_limits<float>::infinity();
    for (int j = 0; j < n; ++j) {
        const bool ok = j >= lo && j <= hi && (!kv || kv[j]);
        s[j] = ok ? s[j] * scale : ninf;
    }
    __m256 vm = _mm256_set1_ps(ninf);
    int j = 0;
    for (; j + 8 <= n; j += 8) vm = _mm256_max_ps(vm, _mm256_loadu_ps(s + j));
    float mx = hmax256(vm);
    for (; j < n; ++j) mx = std::max(mx, s[j]);
    if (mx == ninf) {
        std::fill(s, s + n, 0.0f);
        return;
    }
    const __m256 m8 = _mm256_set1_ps(mx), neg = _mm256_set1_ps(ninf);
    __m256 acc = _mm256_setzero_ps();
    for (j = 0; j + 8 <= n; j += 8) {
        const __m256 x = _mm256_loadu_ps(s + j);
        const __m256 e = _mm256_and_ps(exp256(_mm256_sub_ps(x, m8)), _mm256_cmp_ps(x, neg, _CMP_NEQ_OQ));
        _mm256_storeu_ps(s + j, e);
        acc = _mm256_add_ps(acc, e);
    }
    double sum = hsum256(acc);
    for (; j < n; ++j) {
        const float e = s[j] == ninf ? 0.0f : std::exp(s[j] - mx);
        s[j] = e;
        sum += e;
    }
    const __m256 inv = _mm256_set1_ps(static_cast<float>(1.0 / sum));
    for (j = 0; j + 8 <= n; j += 8) _mm256_storeu_ps(s + j, _mm256_mul_ps(_mm256_loadu_ps(s + j), inv));
    for (; j < n; ++j) s[j] *= static_cast<float>(1.0 / sum);
}
#endif

// rows 列（從 A 起、列距 lda）的前 K 欄打包成 [k][6]，不足 6 列補 0
void pack_a6(const float* A, int64_t lda, int rows, int K, float* out) {
    for (int k = 0; k < K; ++k)
        for (int r = 0; r < 6; ++r) out[static_cast<size_t>(k) * 6 + r] = r < rows ? A[static_cast<size_t>(r) * lda + k] : 0.0f;
}

// gemm_packed 的任務切法：MB 個 6 列組 × PB 個 16 欄組。
// MB 先取到 A 區塊（MB·6·K 個 float）約 1 MB、留得住 L2 的大小；PB = 1 時任務數仍不到執行緒數的 4 倍才縮 MB。
// PB 在 1 到 8 之間挑：任務依編號由最早空出的執行緒取用（ThreadPool 的動態分配），模擬各 PB 的完成時間，
// 每個 panel 的工作量算成「打包 1 份 + 6 列組數份 6×16×K 微核心」。取完成時間最短的；相差 0.5% 以內時，
// 取任務數至少是執行緒數 2 倍的最大 PB，都不到 2 倍就取最大 PB。
// 只依任務數縮 PB 時，例如 M = 260、N = 2304 在 8 條執行緒得到 36 個同大小的任務，最後一輪只有 4 條執行緒有事做。
struct GemmPart {
    int MB, PB;
};
GemmPart gemm_part(int M, int N, int K, int threads) {
    struct Entry {
        int M, N, K, threads;
        GemmPart part;
    };
    // P4 診斷用（不併入）：STRATA_GEMM_OLDPART=1 改回原本的切法（PB 從 8 減半到任務數至少是執行緒數的 4 倍，不夠才縮 MB）
    static const bool old = [] {
        const char* e = std::getenv("STRATA_GEMM_OLDPART");
        return e && *e && *e != '0';
    }();
    if (old) {
        const int nmb = (M + 5) / 6, np = (N + kNR - 1) / kNR;
        int MB = std::max(1, std::min(nmb, (1 << 20) / (6 * K * 4))), PB = 8;
        auto ntask = [&] { return ((nmb + MB - 1) / MB) * ((np + PB - 1) / PB); };
        while (ntask() < 4 * threads && PB > 1) PB /= 2;
        while (ntask() < 4 * threads && MB > 1) MB = (MB + 1) / 2;
        return {MB, PB};
    }
    static thread_local std::vector<Entry> cache;
    for (const Entry& e : cache)
        if (e.M == M && e.N == N && e.K == K && e.threads == threads) return e.part;
    const int nmb = (M + 5) / 6, np = (N + kNR - 1) / kNR;
    int MB = std::max(1, std::min(nmb, (1 << 20) / (6 * K * 4)));
    while (((nmb + MB - 1) / MB) * np < 4 * threads && MB > 1) MB = (MB + 1) / 2;
    const int tm = (nmb + MB - 1) / MB;
    std::vector<double> finish(static_cast<size_t>(threads));
    double span[9] = {};
    int ntask[9] = {};
    for (int PB = 1; PB <= 8; ++PB) {
        const int tn = (np + PB - 1) / PB;
        std::fill(finish.begin(), finish.end(), 0.0);
        for (int t = 0; t < tm * tn; ++t) {
            const int mb0 = (t / tn) * MB, mbs = std::min(nmb, mb0 + MB) - mb0, p0 = (t % tn) * PB, ps = std::min(np, p0 + PB) - p0;
            auto it = std::min_element(finish.begin(), finish.end());
            *it += static_cast<double>(ps) * (1 + mbs);
        }
        span[PB] = *std::max_element(finish.begin(), finish.end());
        ntask[PB] = tm * tn;
    }
    const double best = *std::min_element(span + 1, span + 9);
    int pick = 0, pick_any = 0;
    for (int PB = 1; PB <= 8; ++PB) {
        if (span[PB] > best * 1.005) continue;
        pick_any = PB;
        if (ntask[PB] >= 2 * threads) pick = PB;
    }
    const GemmPart part{MB, pick ? pick : pick_any};
    if (cache.size() >= 32) cache.clear();  // Needle 3 的 prefill 長度每次不同，快取不讓它無限長
    cache.push_back({M, N, K, threads, part});
    return part;
}

void gemm_packed(ThreadPool& pool, int M, int N, int K, const float* A, int64_t lda, const WRef& W, const float* bias, float* C, int64_t ldc,
                 bool add) {
#ifdef SD_X86
    const int nmb = (M + 5) / 6, np = (N + kNR - 1) / kNR;
    // 任務切法見 gemm_part。
    // 每個任務自己打包要用的 B panel（K×16），打包完就在 L1／L2 裡用掉，不把整個 W 展開成 FP32 寫回記憶體；
    // M 切成 tm 塊時同一個 panel 會打包 tm 次，來源是 L3 裡的原始權重。
    // add 時乘積先在任務自己的 6×16 區塊緩衝累加，K 全部做完才加進 C（與先算進暫存陣列再加的結果逐位元相同）。
    const GemmPart part = gemm_part(M, N, K, pool.size());
    const int MB = part.MB, PB = part.PB;
    const int tm = (nmb + MB - 1) / MB, tn = (np + PB - 1) / PB;
    static thread_local std::vector<float> Ap;
    if (profile().on) profile().last_mb = MB, profile().last_pb = PB, profile().last_tasks = tm * tn;  // P4 診斷用
    Ap.resize(static_cast<size_t>(nmb) * K * 6);
    float* const ap = Ap.data();  // Ap 是呼叫端執行緒的 thread_local，工作執行緒只能經由這個指標存取
    pool.parallel_for((nmb + 7) / 8, [&](int t, int) {
        for (int mb = t * 8; mb < std::min(nmb, t * 8 + 8); ++mb)
            pack_a6(A + static_cast<size_t>(mb) * 6 * lda, lda, std::min(6, M - mb * 6), K, ap + static_cast<size_t>(mb) * K * 6);
    });
    // 任務編號先走 N：同時執行的任務共用同一個 A 區塊
    pool.parallel_for(tm * tn, [&](int t, int) {
        const int mb0 = (t / tn) * MB, mb1 = std::min(nmb, mb0 + MB), p0 = (t % tn) * PB, p1 = std::min(np, p0 + PB);
        thread_local std::vector<float> lb, tb;  // 這個工作執行緒自己的 panel 與 add 用的區塊緩衝
        lb.resize(static_cast<size_t>(K) * kNR);
        if (add) tb.resize(static_cast<size_t>(mb1 - mb0) * 6 * kNR);
        for (int p = p0; p < p1; ++p) {
            const int n0 = p * kNR, nc = std::min(kNR, N - n0);
            pack_panel(W, n0, nc, K, lb.data());
            for (int k0 = 0; k0 < K; k0 += kKB) {
                const int kc = std::min(kKB, K - k0);
                for (int mb = mb0; mb < mb1; ++mb) {
                    const int mr = std::min(6, M - mb * 6);
                    float* dst = add ? tb.data() + static_cast<size_t>(mb - mb0) * 6 * kNR : C + static_cast<size_t>(mb) * 6 * ldc + n0;
                    kern6x16(kc, ap + static_cast<size_t>(mb) * K * 6 + static_cast<size_t>(k0) * 6, lb.data() + static_cast<size_t>(k0) * kNR, kNR, dst,
                             add ? kNR : ldc, add ? 6 : mr, nc, k0 > 0, k0 == 0 && bias ? bias + n0 : nullptr);
                }
            }
            if (add)
                for (int mb = mb0; mb < mb1; ++mb)
                    for (int r = 0; r < std::min(6, M - mb * 6); ++r) {
                        float* c = C + static_cast<size_t>(mb * 6 + r) * ldc + n0;
                        const float* s = tb.data() + static_cast<size_t>(mb - mb0) * 6 * kNR + static_cast<size_t>(r) * kNR;
                        for (int j = 0; j < nc; ++j) c[j] += s[j];
                    }
        }
    });
#else
    (void)pool, (void)M, (void)N, (void)K, (void)A, (void)lda, (void)W, (void)bias, (void)C, (void)ldc, (void)add;
#endif
}

bool packed_ok(int M) {
#ifdef SD_X86
    return M >= 16 && has_avx2_fma() && !use_ref();
#else
    (void)M;
    return false;
#endif
}

void attention_bidir_ref(ThreadPool& pool, const float* q, const float* k, const float* v, float* out, int L, int H, int D, int64_t ld_q,
                         int64_t ld_kv, int64_t ld_out, int half_window, const uint8_t* key_valid, float scale);

}  // namespace

void attention_bidir(ThreadPool& pool, const float* q, const float* k, const float* v, float* out, int L, int H, int D, int64_t ld_q, int64_t ld_kv,
                     int64_t ld_out, int half_window, const uint8_t* key_valid, float scale) {
    const Timed timed(&Profile::attention);
#ifdef SD_X86
    if (L >= 16 && D % 16 == 0 && has_avx2_fma() && !use_ref()) {
        constexpr int QB = 24;
        const int Lp = (L + 15) / 16 * 16 + 16;
        static thread_local std::vector<float> KT;
        KT.resize(static_cast<size_t>(H) * D * Lp + 32);
        float* const ktall = KT.data();  // 同上：thread_local 只在呼叫端執行緒有效
        // 每頭的 Kᵀ：KT[h][d][j]，j ≥ L 補 0
        pool.parallel_for(H, [&](int h, int) {
            float* kt = ktall + static_cast<size_t>(h) * D * Lp;
            for (int d = 0; d < D; ++d) std::fill(kt + static_cast<size_t>(d) * Lp + L, kt + static_cast<size_t>(d + 1) * Lp, 0.0f);
            for (int j = 0; j < L; ++j) {
                const float* kj = k + static_cast<size_t>(j) * ld_kv + static_cast<size_t>(h) * D;
                for (int d = 0; d < D; ++d) kt[static_cast<size_t>(d) * Lp + j] = kj[d];
            }
        });
        const int nqb = (L + QB - 1) / QB;
        pool.parallel_for(H * nqb, [&](int task, int) {
            const int h = task / nqb, q0 = (task % nqb) * QB, q1 = std::min(L, q0 + QB), nq = q1 - q0;
            const int j0 = half_window < 0 ? 0 : std::max(0, q0 - half_window);
            const int j1 = half_window < 0 ? L : std::min(L, q1 + half_window);
            const int nk = j1 - j0, nkp = (nk + 15) / 16 * 16;
            thread_local std::vector<float> S, Qp, Pp;
            S.resize(static_cast<size_t>(QB) * nkp);
            Qp.resize(static_cast<size_t>(D) * 6);
            Pp.resize(static_cast<size_t>(nkp) * 6);
            const float* kt = ktall + static_cast<size_t>(h) * D * Lp + j0;
            // S = Q Kᵀ（未乘 scale）
            for (int r0 = 0; r0 < nq; r0 += 6) {
                const int mr = std::min(6, nq - r0);
                pack_a6(q + static_cast<size_t>(q0 + r0) * ld_q + static_cast<size_t>(h) * D, ld_q, mr, D, Qp.data());
                for (int c0 = 0; c0 < nkp; c0 += 16)
                    kern6x16(D, Qp.data(), kt + c0, Lp, S.data() + static_cast<size_t>(r0) * nkp + c0, nkp, mr, 16, false, nullptr);
            }
            for (int r = 0; r < nq; ++r) {
                const int i = q0 + r;
                const int lo = half_window < 0 ? 0 : std::max(0, i - half_window) - j0;
                const int hi = half_window < 0 ? L - 1 - j0 : std::min(L - 1, i + half_window) - j0;
                softmax_row(S.data() + static_cast<size_t>(r) * nkp, nk, lo, hi, key_valid ? key_valid + j0 : nullptr, scale);
            }
            // O = P V
            for (int r0 = 0; r0 < nq; r0 += 6) {
                const int mr = std::min(6, nq - r0);
                pack_a6(S.data() + static_cast<size_t>(r0) * nkp, nkp, mr, nk, Pp.data());
                for (int d0 = 0; d0 < D; d0 += 16)
                    kern6x16(nk, Pp.data(), v + static_cast<size_t>(j0) * ld_kv + static_cast<size_t>(h) * D + d0, ld_kv,
                             out + static_cast<size_t>(q0 + r0) * ld_out + static_cast<size_t>(h) * D + d0, ld_out, mr, 16, false, nullptr);
            }
        });
        return;
    }
#endif
    attention_bidir_ref(pool, q, k, v, out, L, H, D, ld_q, ld_kv, ld_out, half_window, key_valid, scale);
}

// ---------------------------------------------------------------- LayerNorm、RoPE

void layer_norm_rows(ThreadPool& pool, const float* x, const float* w, const float* b, float* y, int rows, int D, float eps) {
    const Timed timed(&Profile::norm);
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
void rope_neox(ThreadPool& pool, float* x, int L, int H, int D, int64_t ld, float theta, int pos0) {
    const Timed timed(&Profile::rope);
    const int half = D / 2;
    std::vector<float> inv(half);
    for (int i = 0; i < half; ++i) inv[i] = 1.0f / std::pow(theta, static_cast<float>(2 * i) / static_cast<float>(D));
    pool.parallel_for((L + 15) / 16, [&](int blk, int) {
        for (int p = blk * 16; p < std::min(L, blk * 16 + 16); ++p) {
            for (int i = 0; i < half; ++i) {
                const float ang = static_cast<float>(pos0 + p) * inv[i];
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

namespace {

void attention_bidir_ref(ThreadPool& pool, const float* q, const float* k, const float* v, float* out, int L, int H, int D, int64_t ld_q,
                         int64_t ld_kv, int64_t ld_out, int half_window, const uint8_t* key_valid, float scale) {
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

}  // namespace

#ifdef SD_X86
namespace {
// 解碼（Tq = 1）：鍵範圍切成 kDecChunk 個一塊，每個工作處理一個鍵值頭的一塊、共用它的全部查詢頭，
// 算出每個查詢頭在這塊的最大分數、exp 和與加權的值，最後逐頭合併（log-sum-exp 的分塊合併）。
constexpr int kDecChunk = 64;

SD_AVX2 void attention_decode_chunk(const float* q, int64_t ld_q_head, const float* k, int64_t ld_k, const float* v, int64_t ld_v, int j0, int j1, int heads,
                                    int Dqk, int Dv, float scale, float* pm, float* ps, float* pacc) {
    alignas(32) float sc[kDecChunk];
    const int n = j1 - j0;
    for (int g = 0; g < heads; ++g) {
        const float* qg = q + g * ld_q_head;
        float mx = -std::numeric_limits<float>::infinity();
        for (int j = 0; j < n; ++j) {
            const float* kj = k + static_cast<size_t>(j0 + j) * ld_k;
            __m256 a = _mm256_mul_ps(_mm256_loadu_ps(qg), _mm256_loadu_ps(kj));
            for (int d = 8; d < Dqk; d += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(qg + d), _mm256_loadu_ps(kj + d), a);
            sc[j] = hsum8(a) * scale;
            mx = std::max(mx, sc[j]);
        }
        const __m256 m8 = _mm256_set1_ps(mx);
        __m256 s8 = _mm256_setzero_ps();
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            const __m256 e = exp256(_mm256_sub_ps(_mm256_load_ps(sc + j), m8));
            _mm256_store_ps(sc + j, e);
            s8 = _mm256_add_ps(s8, e);
        }
        float s = hsum8(s8);
        for (; j < n; ++j) {
            sc[j] = std::exp(sc[j] - mx);
            s += sc[j];
        }
        float* acc = pacc + static_cast<size_t>(g) * Dv;
        for (int d = 0; d < Dv; d += 8) {
            __m256 o = _mm256_setzero_ps();
            for (int jj = 0; jj < n; ++jj) o = _mm256_fmadd_ps(_mm256_set1_ps(sc[jj]), _mm256_loadu_ps(v + static_cast<size_t>(j0 + jj) * ld_v + d), o);
            _mm256_storeu_ps(acc + d, o);
        }
        pm[g] = mx;
        ps[g] = s;
    }
}

void attention_decode(ThreadPool& pool, const float* q, const float* k, int64_t ld_k, const float* v, int64_t ld_v, float* out, int p0, int Hq, int Hkv,
                      int Dqk, int Dv, int window, float scale) {
    const int group = Hq / Hkv, lo = window > 0 ? std::max(0, p0 - window + 1) : 0, nk = p0 - lo + 1;
    const int nch = (nk + kDecChunk - 1) / kDecChunk;
    std::vector<float> pm(static_cast<size_t>(Hq) * nch), ps(static_cast<size_t>(Hq) * nch), pacc(static_cast<size_t>(Hq) * nch * Dv);
    pool.parallel_for(Hkv * nch, [&](int task, int) {
        const int hk = task / nch, c = task % nch, j0 = lo + c * kDecChunk, j1 = std::min(p0 + 1, j0 + kDecChunk);
        const size_t slot = static_cast<size_t>(hk) * nch + c;  // 依（鍵值頭、塊）排列，每格 group 個查詢頭
        attention_decode_chunk(q + static_cast<size_t>(hk) * group * Dqk, Dqk, k + static_cast<size_t>(hk) * Dqk, ld_k, v + static_cast<size_t>(hk) * Dv, ld_v,
                               j0, j1, group, Dqk, Dv, scale, pm.data() + slot * group, ps.data() + slot * group, pacc.data() + slot * group * Dv);
    });
    for (int h = 0; h < Hq; ++h) {
        const int hk = h / group, g = h % group;
        auto at = [&](int c) { return (static_cast<size_t>(hk) * nch + c) * group + g; };
        float M = -std::numeric_limits<float>::infinity();
        for (int c = 0; c < nch; ++c) M = std::max(M, pm[at(c)]);
        double S = 0;
        float* o = out + static_cast<size_t>(h) * Dv;
        std::fill(o, o + Dv, 0.0f);
        for (int c = 0; c < nch; ++c) {
            const float f = std::exp(pm[at(c)] - M);
            S += static_cast<double>(f) * ps[at(c)];
            const float* a = pacc.data() + at(c) * Dv;
            for (int d = 0; d < Dv; ++d) o[d] += f * a[d];
        }
        const float inv = static_cast<float>(1.0 / S);
        for (int d = 0; d < Dv; ++d) o[d] *= inv;
    }
}

// prefill（Tq > 1）：結果與 attention_causal 原本逐查詢的寫法逐位元相同，只改資料的走法（P4，docs/31）。
// 1. QKᵀ：每個鍵值頭的 K 先轉置成 KT[d][j]（j 補到 8 的倍數、補的欄為 0），一次算 8 個鍵。
//    dot_avx2 的 lane l 依序累加 d = l, l+8, …（第一次是與 0 的 FMA），最後以 ((t0+t1)+(t2+t3))+((t4+t5)+(t6+t7)) 相加；
//    這裡 p_l 的第 jj 格就是第 jj 個鍵的 t_l，FMA 與加法都照同樣的順序，再乘 scale。
// 2. 最大值、exp 與 double 累加照原本的純量寫法與順序。
// 3. P·V：輸出每 8 個 float 一個累加器、留在暫存器，每個 lane 依 j 的順序做 FMA，與 std::fill 0 後逐 j 呼叫 axpy_avx2 相同。
SD_AVX2 void causal_prefill_row(const float* qi, const float* kt, int64_t Lp, const float* v, int64_t ld_v, int lo, int pos, int Dqk, int Dv, float scale,
                                float* sc, float* oi) {
    const __m256 vs = _mm256_set1_ps(scale);
    for (int jb = lo & ~7; jb <= pos; jb += 8) {
        __m256 p0 = _mm256_setzero_ps(), p1 = p0, p2 = p0, p3 = p0, p4 = p0, p5 = p0, p6 = p0, p7 = p0;
        for (int m = 0; m < Dqk; m += 8) {
            const float* r = kt + static_cast<size_t>(m) * Lp + jb;
            const float* a = qi + m;
            p0 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 0), _mm256_loadu_ps(r), p0);
            p1 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 1), _mm256_loadu_ps(r + Lp), p1);
            p2 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 2), _mm256_loadu_ps(r + 2 * Lp), p2);
            p3 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 3), _mm256_loadu_ps(r + 3 * Lp), p3);
            p4 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 4), _mm256_loadu_ps(r + 4 * Lp), p4);
            p5 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 5), _mm256_loadu_ps(r + 5 * Lp), p5);
            p6 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 6), _mm256_loadu_ps(r + 6 * Lp), p6);
            p7 = _mm256_fmadd_ps(_mm256_broadcast_ss(a + 7), _mm256_loadu_ps(r + 7 * Lp), p7);
        }
        const __m256 s = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(p0, p1), _mm256_add_ps(p2, p3)), _mm256_add_ps(_mm256_add_ps(p4, p5), _mm256_add_ps(p6, p7)));
        _mm256_storeu_ps(sc + jb, _mm256_mul_ps(s, vs));
    }
    float mx = -std::numeric_limits<float>::infinity();
    for (int j = lo; j <= pos; ++j) mx = std::max(mx, sc[j]);
    double sum = 0;
    for (int j = lo; j <= pos; ++j) {
        sc[j] = std::exp(sc[j] - mx);
        sum += sc[j];
    }
    const float inv = static_cast<float>(1.0 / sum);
    int d0 = 0;
    for (; d0 + 64 <= Dv; d0 += 64) {
        __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0, o4 = o0, o5 = o0, o6 = o0, o7 = o0;
        for (int j = lo; j <= pos; ++j) {
            const __m256 a = _mm256_set1_ps(sc[j] * inv);
            const float* x = v + static_cast<size_t>(j) * ld_v + d0;
            o0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(x), o0);
            o1 = _mm256_fmadd_ps(a, _mm256_loadu_ps(x + 8), o1);
            o2 = _mm256_fmadd_ps(a, _mm256_loadu_ps(x + 16), o2);
            o3 = _mm256_fmadd_ps(a, _mm256_loadu_ps(x + 24), o3);
            o4 = _mm256_fmadd_ps(a, _mm256_loadu_ps(x + 32), o4);
            o5 = _mm256_fmadd_ps(a, _mm256_loadu_ps(x + 40), o5);
            o6 = _mm256_fmadd_ps(a, _mm256_loadu_ps(x + 48), o6);
            o7 = _mm256_fmadd_ps(a, _mm256_loadu_ps(x + 56), o7);
        }
        float* o = oi + d0;
        _mm256_storeu_ps(o, o0), _mm256_storeu_ps(o + 8, o1), _mm256_storeu_ps(o + 16, o2), _mm256_storeu_ps(o + 24, o3);
        _mm256_storeu_ps(o + 32, o4), _mm256_storeu_ps(o + 40, o5), _mm256_storeu_ps(o + 48, o6), _mm256_storeu_ps(o + 56, o7);
    }
    for (; d0 < Dv; d0 += 8) {
        __m256 o = _mm256_setzero_ps();
        for (int j = lo; j <= pos; ++j) o = _mm256_fmadd_ps(_mm256_set1_ps(sc[j] * inv), _mm256_loadu_ps(v + static_cast<size_t>(j) * ld_v + d0), o);
        _mm256_storeu_ps(oi + d0, o);
    }
}

void attention_causal_prefill(ThreadPool& pool, const float* q, int64_t ld_q, const float* k, int64_t ld_k, const float* v, int64_t ld_v, float* out,
                              int64_t ld_out, int Tq, int p0, int Hq, int Hkv, int Dqk, int Dv, int window, float scale) {
    constexpr int QB = 8, JB = 64;
    const int L = p0 + Tq, Lp = (L + 7) / 8 * 8, njb = (Lp + JB - 1) / JB;
    static thread_local std::vector<float> KT;
    KT.resize(static_cast<size_t>(Hkv) * Dqk * Lp);
    float* const ktall = KT.data();  // thread_local 只在呼叫端執行緒有效，工作執行緒經由這個指標存取
    pool.parallel_for(Hkv * njb, [&](int task, int) {
        const int hk = task / njb, j0 = (task % njb) * JB, j1 = std::min(Lp, j0 + JB);
        float* kt = ktall + static_cast<size_t>(hk) * Dqk * Lp;
        for (int j = j0; j < j1; ++j) {
            if (j < L) {
                const float* kj = k + static_cast<size_t>(j) * ld_k + static_cast<size_t>(hk) * Dqk;
                for (int d = 0; d < Dqk; ++d) kt[static_cast<size_t>(d) * Lp + j] = kj[d];
            } else {
                for (int d = 0; d < Dqk; ++d) kt[static_cast<size_t>(d) * Lp + j] = 0.0f;
            }
        }
    });
    const int group = Hq / Hkv, nqb = (Tq + QB - 1) / QB;
    pool.parallel_for(Hq * nqb, [&](int task, int) {
        const int h = task / nqb, qb = task % nqb, hk = h / group;
        const float* kt = ktall + static_cast<size_t>(hk) * Dqk * Lp;
        thread_local std::vector<float> sc;
        sc.resize(static_cast<size_t>(Lp));
        for (int i = qb * QB; i < std::min(Tq, qb * QB + QB); ++i) {
            const int pos = p0 + i, lo = window > 0 ? std::max(0, pos - window + 1) : 0;
            causal_prefill_row(q + static_cast<size_t>(i) * ld_q + static_cast<size_t>(h) * Dqk, kt, Lp, v + static_cast<size_t>(hk) * Dv, ld_v, lo, pos, Dqk, Dv,
                               scale, sc.data(), out + static_cast<size_t>(i) * ld_out + static_cast<size_t>(h) * Dv);
        }
    });
}
}  // namespace
#endif

void attention_causal(ThreadPool& pool, const float* q, int64_t ld_q, const float* k, int64_t ld_k, const float* v, int64_t ld_v, float* out,
                      int64_t ld_out, int Tq, int p0, int Hq, int Hkv, int Dqk, int Dv, int window, float scale) {
    const Timed timed(&Profile::attention);
    constexpr int QB = 8;
    const bool avx = has_avx2_fma();
#ifdef SD_X86
    if (Tq == 1 && avx && Dqk % 8 == 0 && Dv % 8 == 0 && !use_ref()) {
        attention_decode(pool, q, k, ld_k, v, ld_v, out, p0, Hq, Hkv, Dqk, Dv, window, scale);
        return;
    }
    if (Tq > 1 && avx && Dqk % 8 == 0 && Dv % 8 == 0 && !use_ref()) {
        attention_causal_prefill(pool, q, ld_q, k, ld_k, v, ld_v, out, ld_out, Tq, p0, Hq, Hkv, Dqk, Dv, window, scale);
        return;
    }
#endif
    const int group = Hq / Hkv, nqb = (Tq + QB - 1) / QB;
    pool.parallel_for(Hq * nqb, [&](int task, int) {
        const int h = task / nqb, qb = task % nqb, hk = h / group;
        thread_local std::vector<float> sc;
        sc.resize(static_cast<size_t>(p0 + Tq));
        for (int i = qb * QB; i < std::min(Tq, qb * QB + QB); ++i) {
            const int pos = p0 + i, lo = window > 0 ? std::max(0, pos - window + 1) : 0;
            const float* qi = q + static_cast<size_t>(i) * ld_q + static_cast<size_t>(h) * Dqk;
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = lo; j <= pos; ++j) {
                sc[j] = dot(avx, qi, k + static_cast<size_t>(j) * ld_k + static_cast<size_t>(hk) * Dqk, Dqk) * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (int j = lo; j <= pos; ++j) {
                sc[j] = std::exp(sc[j] - mx);
                sum += sc[j];
            }
            const float inv = static_cast<float>(1.0 / sum);
            float* oi = out + static_cast<size_t>(i) * ld_out + static_cast<size_t>(h) * Dv;
            std::fill(oi, oi + Dv, 0.0f);
            for (int j = lo; j <= pos; ++j) axpy(avx, sc[j] * inv, v + static_cast<size_t>(j) * ld_v + static_cast<size_t>(hk) * Dv, oi, Dv);
        }
    });
}

}  // namespace strata::cpu
