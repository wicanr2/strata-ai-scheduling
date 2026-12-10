// 打包 GEMM 與分塊注意力（dense.cpp）的單元測試。
//   gemm：每個輸出元素應等於「從 bias 起、沿 k 依序 fmaf」的結果，逐位元相同（F32、F16、BF16 權重，邊界大小）。
//   CQ 權重：與 double 精度比，相對誤差 ≤ 1e-5（M ≤ 4 的 GEMV 與 M = 5 的 panel 路徑）。
//   gemm_multi：與逐個 gemm 逐位元相同。
//   hadamard_groups：與純量蝶形逐位元相同。
//   attention_causal 的解碼路徑（Tq = 1）：與 double 精度比，誤差 ≤ 1e-5·max|v|。
//   gelu_mul：與 double 精度比，誤差 ≤ 1e-6·max(1, |x|)·|gate|。
//   ThreadPool：連續大量 parallel_for，每個任務恰好執行一次。
//   attention_bidir：與 double 精度的直接計算比，最大絕對誤差 ≤ 1e-5（全域、滑動視窗、部分鍵無效）。
// 用法：strata-dense-test [threads]，全部通過時印 PASS 並以 0 結束。
//       strata-dense-test bench M N K threads iters：量 F16 權重 gemm 的速率。
#include "strata/kernels/cpu/dense.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

// gemm_multi_rows1：A 的 R 列（散在 M 列裡）各自與 M = 1 的 gemm_multi 逐位元相同。shapes 是（位元數，列數），
// 位元數 3 的權重不能走 GEMV，測逐列退回 gemm 的路徑；group 不同的兩組測分組旋轉。
void check_rows1(ThreadPool& pool, std::mt19937& rng, int R, int K, const std::vector<std::tuple<int, int, int>>& shapes) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte(0, 255);
    const int M = R * 2 + 3;  // 選中的列散在較多的列裡
    struct Mat {
        std::vector<uint8_t> idx;
        std::vector<uint16_t> norms;
        std::vector<float> cb, bias, C1, C2;
        WRef W;
    };
    std::vector<Mat> mats(shapes.size());
    for (size_t i = 0; i < shapes.size(); ++i) {
        const auto [bits, N, G] = shapes[i];
        const int Kp = (K + G - 1) / G * G;
        Mat& m = mats[i];
        const int64_t ld = (static_cast<int64_t>(Kp) * bits + 7) / 8;
        m.idx.resize(static_cast<size_t>(N) * ld + 8);
        for (auto& b : m.idx) b = static_cast<uint8_t>(byte(rng));
        m.norms.resize(static_cast<size_t>(N) * (Kp / G));
        for (auto& v : m.norms) v = to_f16(0.02f + 0.01f * std::abs(nd(rng)));
        m.cb.resize(1u << bits);
        for (auto& x : m.cb) x = nd(rng);
        m.bias.resize(N);
        for (auto& x : m.bias) x = nd(rng);
        m.C1.assign(static_cast<size_t>(M) * N, 0.0f);
        m.C2.assign(static_cast<size_t>(M) * N, 0.0f);
        m.W.type = WType::CQ;
        m.W.p = m.idx.data();
        m.W.ld = ld;
        m.W.norms = m.norms.data();
        m.W.codebook = m.cb.data();
        m.W.bits = bits;
        m.W.group = G;
    }
    std::vector<float> A(static_cast<size_t>(M) * K);
    for (auto& x : A) x = nd(rng);
    std::vector<int> all(static_cast<size_t>(M));
    for (int i = 0; i < M; ++i) all[static_cast<size_t>(i)] = i;
    std::shuffle(all.begin(), all.end(), rng);
    std::vector<int> rows(all.begin(), all.begin() + R);
    for (int r : rows) {
        std::vector<GemmOut> one;
        for (auto& m : mats) {
            const int N = static_cast<int>(m.bias.size());
            one.push_back({m.W, N, m.bias.data(), m.C1.data() + static_cast<size_t>(r) * N, N});
        }
        gemm_multi(pool, 1, K, A.data() + static_cast<size_t>(r) * K, K, one.data(), static_cast<int>(one.size()));
    }
    std::vector<GemmOut> outs;
    for (auto& m : mats) outs.push_back({m.W, static_cast<int>(m.bias.size()), m.bias.data(), m.C2.data(), static_cast<int64_t>(m.bias.size())});
    gemm_multi_rows1(pool, R, rows.data(), K, A.data(), K, outs.data(), static_cast<int>(outs.size()));
    bool ok = true;
    for (auto& m : mats) ok &= std::memcmp(m.C1.data(), m.C2.data(), sizeof(float) * m.C1.size()) == 0;
    std::printf("gemm_multi_rows1 R=%2d K=%4d mats=%zu: %s\n", R, K, mats.size(), ok ? "ok (bitwise)" : "FAIL");
    fails += !ok;
}

// rope_neox_pos：每一列與 rope_neox 在同一位置的結果逐位元相同
void check_rope_pos(ThreadPool& pool, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int L = 37, H = 12, D = 48;
    std::vector<int> pos(L);
    std::uniform_int_distribution<int> pd(0, 5000);
    for (auto& p : pos) p = pd(rng);
    std::vector<float> x(static_cast<size_t>(L) * H * D);
    for (auto& v : x) v = nd(rng);
    std::vector<float> a = x, b = x;
    rope_neox_pos(pool, a.data(), L, H, D, H * D, 10000.0f, pos.data());
    for (int p = 0; p < L; ++p) rope_neox(pool, b.data() + static_cast<size_t>(p) * H * D, 1, H, D, H * D, 10000.0f, pos[static_cast<size_t>(p)]);
    const bool ok = std::memcmp(a.data(), b.data(), sizeof(float) * a.size()) == 0;
    std::printf("rope_neox_pos: %s\n", ok ? "ok (bitwise)" : "FAIL");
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

// strata-dense-test bench M N K threads iters：F16 權重的 gemm 速率（GMAC/s，取中位數）
int gemm_bench(int M, int N, int K, int threads, int iters) {
    ThreadPool pool(threads);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> A(static_cast<size_t>(M) * K), C(static_cast<size_t>(M) * N);
    std::vector<uint16_t> W16(static_cast<size_t>(N) * K);
    for (auto& x : A) x = nd(rng);
    for (auto& x : W16) x = to_f16(nd(rng) * 0.05f);
    WRef W;
    W.type = WType::F16;
    W.ld = K;
    W.p = W16.data();
    std::vector<double> t;
    for (int i = 0; i <= iters; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        gemm(pool, M, N, K, A.data(), K, W, nullptr, C.data(), N, false);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (i) t.push_back(s);
    }
    std::sort(t.begin(), t.end());
    const double med = t[t.size() / 2];
    std::printf("gemm M=%d N=%d K=%d threads=%d median_ms=%.3f gmac_s=%.1f\n", M, N, K, threads, med * 1e3, double(M) * N * K / med / 1e9);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc == 7 && std::string(argv[1]) == "bench")
        return gemm_bench(std::stoi(argv[2]), std::stoi(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]), std::stoi(argv[6]));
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
    for (int M : {1, 3, 5}) {
        check_multi(pool, rng, M, 768, {{2, 576}, {2, 96}, {2, 128}, {4, 768}});
        check_multi(pool, rng, M, 3072, {{2, 4}, {2, 4}, {2, 16}});
        check_multi(pool, rng, M, 700, {{2, 33}, {4, 7}});
    }
    for (int R : {1, 2, 5, 8, 9, 16}) {
        check_rows1(pool, rng, R, 768, {{2, 576, 128}, {2, 96, 128}, {4, 768, 128}});
        check_rows1(pool, rng, R, 700, {{2, 33, 128}, {4, 7, 128}, {2, 20, 64}, {3, 17, 128}});
    }
    check_rope_pos(pool, rng);
    check_gemm(pool, rng, WType::F32, 5, 40, 100, true, false);  // M < 16：原本的路徑
    for (auto [L, hw, mask] : {std::tuple{16, -1, false}, {50, -1, false}, {128, 64, false}, {300, 64, true}, {1024, -1, false}, {1024, 64, false},
                               {257, -1, true}})
        check_attn(pool, rng, L, 12, 64, hw, mask);
    check_attn(pool, rng, 8, 2, 64, -1, false);  // L < 16：原本的路徑
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
