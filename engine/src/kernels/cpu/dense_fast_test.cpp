// 打包 GEMM 與分塊注意力（dense.cpp）的單元測試。
//   gemm：每個輸出元素應等於「從 bias 起、沿 k 依序 fmaf」的結果，逐位元相同（F32、F16、BF16 權重，邊界大小）。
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
    check_gemm(pool, rng, WType::F32, 5, 40, 100, true, false);  // M < 16：原本的路徑
    for (auto [L, hw, mask] : {std::tuple{16, -1, false}, {50, -1, false}, {128, 64, false}, {300, 64, true}, {1024, -1, false}, {1024, 64, false},
                               {257, -1, true}})
        check_attn(pool, rng, L, 12, 64, hw, mask);
    check_attn(pool, rng, 8, 2, 64, -1, false);  // L < 16：原本的路徑
    std::printf("%s\n", fails ? "FAIL" : "PASS");
    return fails ? 1 : 0;
}
