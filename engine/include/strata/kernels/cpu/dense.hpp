// CPU 上的 dense 運算：System 1 模型（Laya、Needle 3）共用。
//
// GEMM 的 panel 打包與 AVX2 微核取自 src/ling32/ling32_vision.cpp（那份在匿名命名空間，不對外），
// 這裡改用常駐執行緒池，避免每次呼叫都開執行緒。x86 有 AVX2＋FMA 時走 AVX2，否則走純量版本，兩者每個元素都是逐 k 的一次 fused multiply-add。
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::cpu {

// 常駐執行緒池。parallel_for 由呼叫端執行緒一起分擔工作，做完才返回。
class ThreadPool {
public:
    explicit ThreadPool(int threads);
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return threads_; }
    // fn(task, worker)：task ∈ [0, n)，worker ∈ [0, size())
    void parallel_for(int n, const std::function<void(int, int)>& fn);

private:
    void worker(int id);

    int threads_ = 1;
    std::vector<std::thread> pool_;
    std::mutex mu_;
    std::condition_variable start_, done_;
    const std::function<void(int, int)>* fn_ = nullptr;
    int n_ = 0;
    std::atomic<int> next_{0};
    int running_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

enum class WType : uint8_t { F32, BF16, F16 };

// 權重運算元 W(n, k)（F32、BF16 或 F16），以 [N, K] 列優先存放：W(n, k) = p[n * ld + k]（PyTorch nn.Linear 的 weight 版面）
struct WRef {
    const void* p = nullptr;
    WType type = WType::F32;
    int64_t ld = 0;
};

bool has_avx2_fma();
float bf16_to_f32(uint16_t v);
float f16_to_f32(uint16_t v);  // IEEE half，含次正規數

// C[m, n] = (add ? C[m, n] : 0) + bias[n] + Σ_k A[m, k] · W(n, k)
// add 為 true 時乘積先另外累加，最後一次加進 C，避免殘差流的大值拉低部分和的精度（同 ling32_vision 的作法）。
void gemm(ThreadPool& pool, int M, int N, int K, const float* A, int64_t lda, const WRef& W, const float* bias, float* C, int64_t ldc, bool add);

// y = (x - mean) / sqrt(var + eps) * w (+ b)；b 可為 nullptr（無 bias 的 LayerNorm）。x 與 y 可為同一塊。
void layer_norm_rows(ThreadPool& pool, const float* x, const float* w, const float* b, float* y, int rows, int D, float eps);

float gelu_erf(float x);

// 雙向多頭注意力，每個查詢只看 |i - j| ≤ half_window 的鍵（half_window < 0 表示全域）。
// q、k、v、out 都是 [L, H*D] 列優先，第 h 頭佔 [h*D, (h+1)*D)。key_valid 為 nullptr 時全部有效。
void attention_bidir(ThreadPool& pool, const float* q, const float* k, const float* v, float* out, int L, int H, int D, int64_t ld_q, int64_t ld_kv,
                     int64_t ld_out, int half_window, const uint8_t* key_valid, float scale);

// RoPE（NeoX 式：前半與後半配對），x 為 [L, H*D]，位置 0..L-1
void rope_neox(ThreadPool& pool, float* x, int L, int H, int D, int64_t ld, float theta);

}  // namespace strata::cpu
