// 打包 GEMM 與分塊注意力（dense.cpp）的單元測試。
//   attention_causal 的 prefill（Tq > 1）：與原本逐查詢的寫法逐位元相同（含滑動視窗、GQA、Dv 非 64 的倍數）。
//   gemm：每個輸出元素應等於「從 bias 起、沿 k 依序 fmaf」的結果，逐位元相同（F32、F16、BF16 權重，邊界大小）。
//   CQ 權重：與 double 精度比，相對誤差 ≤ 1e-5（M ≤ 4 的 GEMV 與 M = 5 的 panel 路徑）。
//   gemm_multi：與逐個 gemm 逐位元相同。
//   hadamard_groups：與純量蝶形逐位元相同。
//   attention_causal 的解碼路徑（Tq = 1）：與 double 精度比，誤差 ≤ 1e-5·max|v|。
//   gelu_mul：與 double 精度比，誤差 ≤ 1e-6·max(1, |x|)·|gate|。
//   ThreadPool：連續大量 parallel_for，每個任務恰好執行一次。
//   attention_bidir：與 double 精度的直接計算比，最大絕對誤差 ≤ 1e-5（全域、滑動視窗、部分鍵無效）。
// 用法：strata-dense-test [threads]，全部通過時印 PASS 並以 0 結束。
//       strata-dense-test bench M N K threads iters [coff [add]]：量 F16 權重 gemm 的速率（參數見 gemm_bench）。
#include "strata/kernels/cpu/dense.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace strata::cpu;

namespace {

uint16_t to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000;
    int e = static_cast<int>((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff;
    if (e <= 0) return static_cast<uint16_t>(sign);
    if (e >= 31) return static_cast<uint16_t>(sign | 0x7c00);
    return static_cast<uint16_t>(sign | (e << 10) | (m >> 13));
}

uint16_t to_bf16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    return static_cast<uint16_t>(x >> 16);
}

int fails = 0;

void check_gemm(ThreadPool& pool, std::mt19937& rng, WType t, int M, int N, int K, bool use_bias, bool add) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> A(static_cast<size_t>(M) * K), Wf(static_cast<size_t>(N) * K), bias(N), C(static_cast<size_t>(M) * N), C0;
    for (auto& x : A) x = nd(rng);
    for (auto& x : bias) x = nd(rng);
    for (auto& x : C) x = nd(rng) * 10.0f;
    C0 = C;
    std::vector<uint16_t> W16(Wf.size());
    WRef W;
    W.type = t;
    W.ld = K;
    for (size_t i = 0; i < Wf.size(); ++i) {
        const float x = nd(rng) * 0.05f;
        if (t == WType::F16) {
            // 每 97 個放一個次正規數，驗 F16C 與軟體轉換一致
            W16[i] = i % 97 == 5 ? static_cast<uint16_t>(((i / 97) % 2 ? 0x8000 : 0) | (1 + (i / 97) % 0x3ff)) : to_f16(x);
            Wf[i] = f16_to_f32(W16[i]);
        } else if (t == WType::BF16) {
            W16[i] = to_bf16(x);
            Wf[i] = bf16_to_f32(W16[i]);
        } else {
            Wf[i] = x;
        }
    }
    W.p = t == WType::F32 ? static_cast<const void*>(Wf.data()) : static_cast<const void*>(W16.data());
    gemm(pool, M, N, K, A.data(), K, W, use_bias ? bias.data() : nullptr, C.data(), N, add);
    long bad = 0;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float acc = use_bias ? bias[n] : 0.0f;
            for (int k = 0; k < K; ++k) acc = std::fmaf(A[static_cast<size_t>(m) * K + k], Wf[static_cast<size_t>(n) * K + k], acc);
            const float want = add ? C0[static_cast<size_t>(m) * N + n] + acc : acc;
            if (std::memcmp(&want, &C[static_cast<size_t>(m) * N + n], 4) != 0) ++bad;
        }
    const char* tn = t == WType::F16 ? "f16" : t == WType::BF16 ? "bf16" : "f32";
    std::printf("gemm %-4s M=%4d N=%4d K=%4d bias=%d add=%d: %s (%ld not bitwise equal)\n", tn, M, N, K, use_bias, add, bad ? "FAIL" : "ok", bad);
    fails += bad != 0;
}

void check_attn(ThreadPool& pool, std::mt19937& rng, int L, int H, int D, int hw, bool mask) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int ld = 3 * H * D;
    std::vector<float> qkv(static_cast<size_t>(L) * ld), out(static_cast<size_t>(L) * H * D);
    for (auto& x : qkv) x = nd(rng);
    std::vector<uint8_t> kv(L, 1);
    if (mask)
        for (int j = 0; j < L; ++j) kv[j] = (j % 7) != 3;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float *q = qkv.data(), *k = qkv.data() + H * D, *v = qkv.data() + 2 * H * D;
    attention_bidir(pool, q, k, v, out.data(), L, H, D, ld, ld, H * D, hw, mask ? kv.data() : nullptr, scale);
    double worst = 0;
    std::vector<double> s(L);
    for (int h = 0; h < H; ++h)
        for (int i = 0; i < L; ++i) {
            const int lo = hw < 0 ? 0 : std::max(0, i - hw), hi = hw < 0 ? L - 1 : std::min(L - 1, i + hw);
            double mx = -1e300;
            bool any = false;
            for (int j = lo; j <= hi; ++j) {
                if (!kv[j]) continue;
                double d = 0;
                for (int c = 0; c < D; ++c) d += static_cast<double>(q[static_cast<size_t>(i) * ld + h * D + c]) * k[static_cast<size_t>(j) * ld + h * D + c];
                s[j] = d * scale;
                mx = std::max(mx, s[j]);
                any = true;
            }
            double sum = 0;
            for (int j = lo; j <= hi; ++j)
                if (kv[j]) sum += std::exp(s[j] - mx);
            for (int c = 0; c < D; ++c) {
                double o = 0;
                if (any)
                    for (int j = lo; j <= hi; ++j)
                        if (kv[j]) o += std::exp(s[j] - mx) / sum * v[static_cast<size_t>(j) * ld + h * D + c];
                worst = std::max(worst, std::abs(o - out[static_cast<size_t>(i) * H * D + h * D + c]));
            }
        }
    const bool ok = worst <= 1e-5;
    std::printf("attention L=%4d H=%2d D=%3d half_window=%4d mask=%d: %s (max abs err %.3e)\n", L, H, D, hw, mask, ok ? "ok" : "FAIL", worst);
    fails += !ok;
}

// 連續 20000 次 parallel_for（每 1000 次停 1 ms，讓工作者進入 condvar 睡眠），每個任務恰好執行一次
void check_pool(ThreadPool& pool) {
    std::vector<std::atomic<int>> hits(64);
    long want = 0, bad = 0;
    for (int it = 0; it < 20000; ++it) {
        const int n = 2 + it % 61;
        for (int i = 0; i < n; ++i) hits[i].store(0);
        pool.parallel_for(n, [&](int i, int) { hits[i].fetch_add(1); });
        for (int i = 0; i < n; ++i) bad += hits[i].load() != 1;
        want += n;
        if (it % 1000 == 999) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::printf("pool: %ld tasks, %s (%ld wrong counts)\n", want, bad ? "FAIL" : "ok", bad);
    fails += bad != 0;
}

// CQ 權重：與 double 精度的 Σ A·cq_dequant_row 比，|誤差| ≤ 1e-5·Σ|A·W|（M ≤ 4 走小 M 路徑，M = 5 走 panel）
void check_cq(ThreadPool& pool, std::mt19937& rng, int bits, int M, int N, int K, int G) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255);
    const int Kp = (K + G - 1) / G * G;
    const int64_t ld = static_cast<int64_t>(Kp) * bits / 8;
    std::vector<uint8_t> idx(static_cast<size_t>(N) * ld);
    for (auto& b : idx) b = static_cast<uint8_t>(byte(rng));
    std::vector<uint16_t> norms(static_cast<size_t>(N) * (Kp / G));
    for (auto& v : norms) v = to_f16(0.02f + 0.01f * std::abs(nd(rng)));
    std::vector<float> cb(1u << bits), A(static_cast<size_t>(M) * K), bias(N), C(static_cast<size_t>(M) * N), wr(K);
    for (auto& x : cb) x = nd(rng);
    for (auto& x : A) x = nd(rng);
    for (auto& x : bias) x = nd(rng);
    WRef W;
    W.type = WType::CQ;
    W.p = idx.data();
    W.ld = ld;
    W.norms = norms.data();
    W.codebook = cb.data();
    W.bits = bits;
    W.group = G;
    gemm(pool, M, N, K, A.data(), K, W, bias.data(), C.data(), N, false);
    double worst = 0;
    for (int n = 0; n < N; ++n) {
        cq_dequant_row(W, n, K, wr.data());
        for (int m = 0; m < M; ++m) {
            double s = bias[n], mag = std::abs(bias[n]);
            for (int k = 0; k < K; ++k) {
                const double p = static_cast<double>(A[static_cast<size_t>(m) * K + k]) * wr[k];
                s += p;
                mag += std::abs(p);
            }
            worst = std::max(worst, std::abs(C[static_cast<size_t>(m) * N + n] - s) / (mag + 1e-6));
        }
    }
    const bool ok = worst <= 1e-5;
    std::printf("gemm cq%d M=%d N=%4d K=%4d G=%3d: %s (max rel err %.3e)\n", bits, M, N, K, G, ok ? "ok" : "FAIL", worst);
    fails += !ok;
}

// gemm_multi：與逐個 gemm 逐位元相同（M ≤ 4 走合併分派，M = 5 依序呼叫 gemm）
void check_multi(ThreadPool& pool, std::mt19937& rng, int M, int K, const std::vector<std::pair<int, int>>& shapes) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255);
    const int G = 128, Kp = (K + G - 1) / G * G;
    struct Mat {
        std::vector<uint8_t> idx;
        std::vector<uint16_t> norms;
        std::vector<float> cb, bias, C1, C2;
        WRef W;
    };
    std::vector<Mat> mats(shapes.size());
    std::vector<GemmOut> outs;
    for (size_t i = 0; i < shapes.size(); ++i) {
        const int bits = shapes[i].first, N = shapes[i].second;
        Mat& m = mats[i];
        const int64_t ld = static_cast<int64_t>(Kp) * bits / 8;
        m.idx.resize(static_cast<size_t>(N) * ld);
        for (auto& b : m.idx) b = static_cast<uint8_t>(byte(rng));
        m.norms.resize(static_cast<size_t>(N) * (Kp / G));
        for (auto& v : m.norms) v = to_f16(0.02f + 0.01f * std::abs(nd(rng)));
        m.cb.resize(1u << bits);
        for (auto& x : m.cb) x = nd(rng);
        m.bias.resize(N);
        for (auto& x : m.bias) x = nd(rng);
        m.C1.assign(static_cast<size_t>(M) * N, 0.0f);
        m.C2.assign(static_cast<size_t>(M) * N, 1.0f);
        m.W.type = WType::CQ;
        m.W.p = m.idx.data();
        m.W.ld = ld;
        m.W.norms = m.norms.data();
        m.W.codebook = m.cb.data();
        m.W.bits = bits;
        m.W.group = G;
    }
    for (auto& m : mats) outs.push_back({m.W, static_cast<int>(m.bias.size()), m.bias.data(), m.C2.data(), static_cast<int64_t>(m.bias.size())});
    std::vector<float> A(static_cast<size_t>(M) * K);
    for (auto& x : A) x = nd(rng);
    for (auto& m : mats) gemm(pool, M, static_cast<int>(m.bias.size()), K, A.data(), K, m.W, m.bias.data(), m.C1.data(), static_cast<int64_t>(m.bias.size()), false);
    gemm_multi(pool, M, K, A.data(), K, outs.data(), static_cast<int>(outs.size()));
    bool ok = true;
    for (auto& m : mats) ok &= std::memcmp(m.C1.data(), m.C2.data(), sizeof(float) * m.C1.size()) == 0;
    std::printf("gemm_multi M=%d K=%4d mats=%zu: %s\n", M, K, mats.size(), ok ? "ok (bitwise)" : "FAIL");
    fails += !ok;
}

// attention_causal 的解碼（Tq = 1）：與 double 精度的參考比，|誤差| ≤ 1e-5·max|v|
void check_decode(ThreadPool& pool, std::mt19937& rng, int p0, int window) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int Hq = 12, Hkv = 2, Dqk = 48, Dv = 64, group = Hq / Hkv, N = p0 + 1;
    std::vector<float> q(Hq * Dqk), k(static_cast<size_t>(N) * Hkv * Dqk), v(static_cast<size_t>(N) * Hkv * Dv), out(Hq * Dv);
    for (auto& x : q) x = nd(rng);
    for (auto& x : k) x = nd(rng);
    for (auto& x : v) x = nd(rng);
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dqk));
    attention_causal(pool, q.data(), Hq * Dqk, k.data(), Hkv * Dqk, v.data(), Hkv * Dv, out.data(), Hq * Dv, 1, p0, Hq, Hkv, Dqk, Dv, window, scale);
    const int lo = window > 0 ? std::max(0, p0 - window + 1) : 0;
    double worst = 0, vmax = 0;
    for (float x : v) vmax = std::max(vmax, static_cast<double>(std::abs(x)));
    for (int h = 0; h < Hq; ++h) {
        const int hk = h / group;
        std::vector<double> s(static_cast<size_t>(N));
        double mx = -1e300;
        for (int j = lo; j <= p0; ++j) {
            double d = 0;
            for (int t = 0; t < Dqk; ++t) d += static_cast<double>(q[h * Dqk + t]) * k[(static_cast<size_t>(j) * Hkv + hk) * Dqk + t];
            s[j] = d * scale;
            mx = std::max(mx, s[j]);
        }
        double sum = 0;
        for (int j = lo; j <= p0; ++j) sum += s[j] = std::exp(s[j] - mx);
        for (int t = 0; t < Dv; ++t) {
            double o = 0;
            for (int j = lo; j <= p0; ++j) o += s[j] / sum * v[(static_cast<size_t>(j) * Hkv + hk) * Dv + t];
            worst = std::max(worst, std::abs(o - out[h * Dv + t]));
        }
    }
    const bool ok = worst <= 1e-5 * vmax;
    std::printf("attention decode p0=%4d window=%4d: %s (max abs err %.3e)\n", p0, window, ok ? "ok" : "FAIL", worst);
    fails += !ok;
}

// attention_causal 的 prefill（Tq > 1）：與原本逐查詢的寫法逐位元相同。參考照搬 dense.cpp 原本的運算：
// dot_avx2（lane 依序 FMA、固定順序相加）乘 scale、std::max、std::exp、double 累加、std::fill 0 後逐 j 的 axpy_avx2。
__attribute__((target("avx2,fma"))) float ref_dot_avx2(const float* a, const float* b, int n) {
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc);
    alignas(32) float t[8];
    _mm256_store_ps(t, acc);
    return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
}

__attribute__((target("avx2,fma"))) void ref_axpy_avx2(float a, const float* x, float* y, int n) {
    const __m256 va = _mm256_set1_ps(a);
    for (int i = 0; i + 8 <= n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(va, _mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i)));
}

void check_prefill(ThreadPool& pool, std::mt19937& rng, int Tq, int p0, int Hq, int Hkv, int Dqk, int Dv, int window) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int N = p0 + Tq, group = Hq / Hkv;
    const int64_t ld_q = static_cast<int64_t>(Hq) * Dqk + 3, ld_k = static_cast<int64_t>(Hkv) * Dqk + 5, ld_v = static_cast<int64_t>(Hkv) * Dv + 1,
                  ld_o = static_cast<int64_t>(Hq) * Dv + 2;  // 列距故意不等於寬度
    std::vector<float> q(static_cast<size_t>(Tq) * ld_q), k(static_cast<size_t>(N) * ld_k), v(static_cast<size_t>(N) * ld_v);
    std::vector<float> out(static_cast<size_t>(Tq) * ld_o, 7.0f), ref(out);
    for (auto& x : q) x = nd(rng);
    for (auto& x : k) x = nd(rng);
    for (auto& x : v) x = nd(rng);
    const float scale = 1.0f / std::sqrt(static_cast<float>(Dqk));
    attention_causal(pool, q.data(), ld_q, k.data(), ld_k, v.data(), ld_v, out.data(), ld_o, Tq, p0, Hq, Hkv, Dqk, Dv, window, scale);
    std::vector<float> sc(static_cast<size_t>(N));
    for (int h = 0; h < Hq; ++h)
        for (int i = 0; i < Tq; ++i) {
            const int hk = h / group, pos = p0 + i, lo = window > 0 ? std::max(0, pos - window + 1) : 0;
            const float* qi = q.data() + static_cast<size_t>(i) * ld_q + static_cast<size_t>(h) * Dqk;
            float mx = -std::numeric_limits<float>::infinity();
            for (int j = lo; j <= pos; ++j) {
                sc[j] = ref_dot_avx2(qi, k.data() + static_cast<size_t>(j) * ld_k + static_cast<size_t>(hk) * Dqk, Dqk) * scale;
                mx = std::max(mx, sc[j]);
            }
            double sum = 0;
            for (int j = lo; j <= pos; ++j) {
                sc[j] = std::exp(sc[j] - mx);
                sum += sc[j];
            }
            const float inv = static_cast<float>(1.0 / sum);
            float* oi = ref.data() + static_cast<size_t>(i) * ld_o + static_cast<size_t>(h) * Dv;
            std::fill(oi, oi + Dv, 0.0f);
            for (int j = lo; j <= pos; ++j) ref_axpy_avx2(sc[j] * inv, v.data() + static_cast<size_t>(j) * ld_v + static_cast<size_t>(hk) * Dv, oi, Dv);
        }
    const bool ok = std::memcmp(out.data(), ref.data(), sizeof(float) * out.size()) == 0;
    std::printf("attention prefill Tq=%3d p0=%4d Hq=%2d Hkv=%d Dqk=%2d Dv=%3d window=%3d: %s\n", Tq, p0, Hq, Hkv, Dqk, Dv, window, ok ? "ok (bitwise)" : "FAIL");
    fails += !ok;
}

// hadamard_groups：與純量的 Sylvester 蝶形逐位元相同
void check_hadamard(std::mt19937& rng, int n, int group) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(n)), ref;
    for (auto& v : x) v = nd(rng);
    ref = x;
    const float s = static_cast<float>(1.0 / std::sqrt(static_cast<double>(group)));
    for (int g0 = 0; g0 < n; g0 += group) {
        float* z = ref.data() + g0;
        for (int h = 1; h < group; h *= 2)
            for (int i = 0; i < group; i += 2 * h)
                for (int j = i; j < i + h; ++j) {
                    const float a = z[j], b = z[j + h];
                    z[j] = a + b;
                    z[j + h] = a - b;
                }
        for (int j = 0; j < group; ++j) z[j] *= s;
    }
    hadamard_groups(x.data(), n, group);
    const bool ok = std::memcmp(x.data(), ref.data(), sizeof(float) * x.size()) == 0;
    std::printf("hadamard n=%4d group=%3d: %s\n", n, group, ok ? "ok (bitwise)" : "FAIL");
    fails += !ok;
}

// gelu_mul 與 double 精度 0.5x(1+erf(x/√2))·gate 比：|誤差| ≤ 1e-6·max(1, |x|)·|gate|
void check_gelu(std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 3.0f);
    const int n = 100003;
    std::vector<float> u(n), g(n), out(n);
    for (int i = 0; i < n; ++i) u[i] = i < 2001 ? -10.0f + 0.01f * i : nd(rng), g[i] = nd(rng);
    gelu_mul(u.data(), g.data(), out.data(), n);
    double worst = 0;
    for (int i = 0; i < n; ++i) {
        const double x = u[i], want = 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0))) * g[i];
        worst = std::max(worst, std::abs(out[i] - want) / (std::max(1.0, std::abs(x)) * std::max(1e-30, std::abs(static_cast<double>(g[i])))));
    }
    const bool ok = worst <= 1e-6;
    std::printf("gelu_mul n=%d: %s (max scaled err %.3e)\n", n, ok ? "ok" : "FAIL", worst);
    fails += !ok;
}

// strata-dense-test bench M N K threads iters [coff [add]]：F16 權重的 gemm 速率（GMAC/s，取中位數）
// coff：C 的起點相對 64 位元組邊界的位移（位元組，4 的倍數）；省略或 -1 時 C 是一般的 std::vector（glibc 決定位址）。
// add：1 時以 add 模式累加進 C。
// P4 診斷用（不併入）：另印 util（parallel_for 內各執行緒在任務迴圈的時間 ÷ 牆鐘 × 執行緒數）、
// busy_gmac（每條執行緒在任務迴圈內的速率）、serial_ms（gemm 牆鐘減去 parallel_for 牆鐘）與切法。
int gemm_bench(int M, int N, int K, int threads, int iters, int coff, bool add) {
    ThreadPool pool(threads);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> A(static_cast<size_t>(M) * K), Cv;
    FVec Ca;
    float* C;
    if (coff < 0) {
        Cv.resize(static_cast<size_t>(M) * N);
        C = Cv.data();
    } else {
        Ca.resize(static_cast<size_t>(M) * N + 16);
        C = Ca.data() + coff / 4;
    }
    for (size_t i = 0; i < static_cast<size_t>(M) * N; ++i) C[i] = add ? nd(rng) : 0.0f;
    std::vector<uint16_t> W16(static_cast<size_t>(N) * K);
    for (auto& x : A) x = nd(rng);
    for (auto& x : W16) x = to_f16(nd(rng) * 0.05f);
    WRef W;
    W.type = WType::F16;
    W.ld = K;
    W.p = W16.data();
    std::vector<double> t, util, busy, serial;
    Profile& pr = profile();
    pr.on = true;
    for (int i = 0; i <= iters; ++i) {
        pr.pfor_span = pr.pfor_busy = 0;
        const auto t0 = std::chrono::steady_clock::now();
        gemm(pool, M, N, K, A.data(), K, W, nullptr, C, N, add);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (!i) continue;
        t.push_back(s);
        util.push_back(threads > 1 ? pr.pfor_busy / pr.pfor_span : 1.0);
        const double busy_s = threads > 1 ? pr.pfor_busy * 1e-3 : s;
        busy.push_back(double(M) * N * K / busy_s / 1e9);  // 每條執行緒在任務迴圈內的 GMAC/s
        serial.push_back(threads > 1 ? s * 1e3 - pr.pfor_span / threads : 0.0);
    }
    pr.on = false;
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    const double m = med(t);
    std::printf("gemm M=%d N=%d K=%d threads=%d median_ms=%.3f gmac_s=%.1f coff=%d c_mod64=%d add=%d util=%.3f busy_gmac=%.1f serial_ms=%.4f MB=%d PB=%d tasks=%d\n",
                M, N, K, threads, m * 1e3, double(M) * N * K / m / 1e9, coff, static_cast<int>(reinterpret_cast<uintptr_t>(C) % 64), add ? 1 : 0,
                med(util), med(busy), med(serial), pr.last_mb, pr.last_pb, pr.last_tasks);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 7 && argc <= 9 && std::string(argv[1]) == "bench")
        return gemm_bench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), std::stoi(argv[6]), argc > 7 ? std::stoi(argv[7]) : -1,
                          argc > 8 && std::stoi(argv[8]) != 0);
    const int threads = argc > 1 ? std::stoi(argv[1]) : 4;
    ThreadPool pool(threads);
    std::mt19937 rng(20261207);
    check_pool(pool);
    for (WType t : {WType::F32, WType::F16, WType::BF16})
        for (auto [M, N, K] : {std::tuple{16, 16, 64}, {17, 33, 300}, {100, 768, 768}, {128, 2304, 768}, {131, 768, 1152}, {1024, 768, 768}})
            check_gemm(pool, rng, t, M, N, K, true, false);
    check_gemm(pool, rng, WType::F16, 77, 50, 513, false, false);
    check_gemm(pool, rng, WType::F16, 200, 768, 1152, false, true);
    check_gemm(pool, rng, WType::F32, 131, 50, 300, true, true);
    check_gemm(pool, rng, WType::BF16, 1024, 33, 768, true, true);
    check_gemm(pool, rng, WType::F16, 16, 768, 768, false, true);
    check_gelu(rng);
    for (int bits : {2, 4})
        for (int M : {1, 2, 4, 5}) {
            check_cq(pool, rng, bits, M, 300, 768, 128);
            check_cq(pool, rng, bits, M, 33, 200, 32);
        }
    for (int bits : {2, 4}) {
        check_cq(pool, rng, bits, 40, 300, 768, 128);
        check_cq(pool, rng, bits, 400, 2304, 768, 128);
    }
    for (int group : {8, 16, 32, 128}) check_hadamard(rng, 3072, group);
    check_hadamard(rng, 12, 4);
    for (int p0 : {0, 7, 63, 64, 430, 1500})
        for (int window : {0, 1024}) check_decode(pool, rng, p0, window);
    for (auto [Tq, p0, Hq, Hkv, Dqk, Dv, window] : {std::tuple{2, 0, 12, 2, 48, 64, 0}, {37, 0, 12, 2, 48, 64, 0}, {29, 513, 12, 2, 48, 64, 1024},
                                                    {200, 451, 12, 2, 48, 64, 0}, {64, 900, 12, 2, 48, 64, 256}, {9, 3, 4, 4, 16, 24, 5}, {40, 10, 6, 3, 8, 136, 0}})
        check_prefill(pool, rng, Tq, p0, Hq, Hkv, Dqk, Dv, window);
    for (int M : {1, 3, 5}) {
        check_multi(pool, rng, M, 768, {{2, 576}, {2, 96}, {2, 128}, {4, 768}});
        check_multi(pool, rng, M, 3072, {{2, 4}, {2, 4}, {2, 16}});
        check_multi(pool, rng, M, 700, {{2, 33}, {4, 7}});
    }
    check_gemm(pool, rng, WType::F32, 5, 40, 100, true, false);  // M < 16：原本的路徑
    for (auto [L, hw, mask] : {std::tuple{16, -1, false}, {50, -1, false}, {128, 64, false}, {300, 64, true}, {1024, -1, false}, {1024, 64, false},
                               {257, -1, true}})
        check_attn(pool, rng, L, 12, 64, hw, mask);
    check_attn(pool, rng, 8, 2, 64, -1, false);  // L < 16：原本的路徑
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
