// CPU 上的 dense 運算：System 1 模型（Laya、Needle 3）共用。
//
// GEMM 有兩條路徑，每個輸出元素都是從 bias 起、逐 k 一次 fused multiply-add，兩條路徑結果逐位元相同：
//   M ≥ 16 且有 AVX2＋FMA：A 打包成 6 列一組、W 由各任務自己打包成 16 欄一組（F16 用 F16C 轉換），
//   沿 M、N 兩維切任務，6×16 微核心的 12 個累加器留在暫存器；add 時乘積在任務內的區塊緩衝累加完才加進 C。
//   其他情況：panel 打包與 AVX2 微核取自 src/ling32/ling32_vision.cpp，只沿 N 切任務；沒有 AVX2 時走純量版本。
// 雙向注意力在 L ≥ 16、D 為 16 的倍數時用同一個 6×16 微核心算 QKᵀ 與 PV，softmax 向量化。
// 環境變數 STRATA_DENSE_REF=1 讓 GEMM、打包、注意力與 gelu_mul 改走原本的實作，供對照與量測。
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace strata::cpu {

// 起點對齊 64 位元組（快取線）的配置器。GEMM 沿 N 切任務，每個任務寫 C 的一段 16 個 float（64 位元組）寬的欄；
// C 的列起點對齊快取線、ldc 是 16 的倍數時，相鄰任務寫的欄不會落在同一條快取線。
// glibc 的 malloc 只保證 16 位元組對齊，經 mmap 配置的大塊起點是 16 mod 64。
template <class T>
struct Aligned64 {
    using value_type = T;
    Aligned64() = default;
    template <class U>
    Aligned64(const Aligned64<U>&) noexcept {}
    T* allocate(size_t n) { return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64})); }
    void deallocate(T* p, size_t) noexcept { ::operator delete(p, std::align_val_t{64}); }
    template <class U>
    bool operator==(const Aligned64<U>&) const noexcept {
        return true;
    }
};
using FVec = std::vector<float, Aligned64<float>>;

// 常駐執行緒池。parallel_for 由呼叫端執行緒一起分擔工作，做完才返回；任務以 atomic 計數器動態分配。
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
    // 工作者等新一代、主執行緒等 running_ 歸零時，先自旋（上限 STRATA_POOL_SPIN_US，預設 2000 µs）再改用 condvar 睡眠，
    // 省下每次 parallel_for 的喚醒延遲（一次前向有數百次）。generation_ 以 release 遞增，發布 fn_、n_、running_、stop_。
    std::atomic<int> running_{0};
    std::atomic<uint64_t> generation_{0};
    std::atomic<bool> stop_{false};
    std::vector<double> busy_;  // P4 診斷用：profile().on 時各工作者這一代在任務迴圈內的時間（毫秒）
};

enum class WType : uint8_t { F32, BF16, F16, CQ };

// 權重運算元 W(n, k)，以 [N, K] 列優先存放（PyTorch nn.Linear 的 weight 版面）。
// F32、BF16、F16：W(n, k) = p[n * ld + k]，ld 以元素計。
// CQ（Cactus-Quants，Needle 3 的 .cact）：每列沿 k 每 group 個一組，存碼本索引（bits 位元，LSB 先的位元流）與該組的 L2 範數（F16）。
//   第 n 列的索引從位元組 p + n * ld 起（ld 以位元組計），範數在 norms[n * (Kp / group) + g]，Kp 是 K 補到 group 的倍數。
//   第 g 組的權重 = (codebook[idx] · norm) @ H，H 是正規化的 Walsh-Hadamard(group)，對稱且 H·H = I。
struct WRef {
    const void* p = nullptr;
    WType type = WType::F32;
    int64_t ld = 0;
    const uint16_t* norms = nullptr;   // CQ
    const float* codebook = nullptr;   // CQ：2^bits 個值
    int bits = 0, group = 0;           // CQ
};

// 量測：on 時，gemm、attention、layer_norm、rope 的公開入口各自累計牆鐘時間（毫秒，巢狀呼叫只計最外層）。
// 這些入口都在呼叫端的執行緒同步完成，所以累計值就是前向時間中各類運算的占用。
struct Profile {
    bool on = false;
    double gemm = 0, attention = 0, norm = 0, rope = 0;
    long gemm_calls = 0, pfor_calls = 0;  // pfor_calls：真正分派到執行緒池的 parallel_for 次數
    // P4 診斷用（不併入）：parallel_for 的牆鐘乘執行緒數、各執行緒在任務迴圈內的時間總和（毫秒）；最近一次打包 GEMM 的切法
    double pfor_span = 0, pfor_busy = 0;
    int last_mb = 0, last_pb = 0, last_tasks = 0;
};
Profile& profile();

bool has_avx2_fma();
float bf16_to_f32(uint16_t v);
float f16_to_f32(uint16_t v);  // IEEE half，含次正規數

// C[m, n] = (add ? C[m, n] : 0) + bias[n] + Σ_k A[m, k] · W(n, k)
// add 為 true 時乘積先另外累加，最後一次加進 C，避免殘差流的大值拉低部分和的精度（同 ling32_vision 的作法）。
// CQ 權重不展開：先把 A 每 group 個乘上 H（A' = A·H），打包 panel 時只做碼本查表乘範數。
// A·W(n)ᵀ = Σ_g a_g · (c_g H) = Σ_g (a_g H) · c_g，與先解量化 W 的結果相同。
void gemm(ThreadPool& pool, int M, int N, int K, const float* A, int64_t lda, const WRef& W, const float* bias, float* C, int64_t ldc, bool add);

// 多個權重共用同一個輸入 A（M 列、K 欄）：outs[i].C[m, n] = bias + Σ_k A[m, k] · outs[i].W(n, k)，不累加。
// M ≤ 4 且全部是同一 group 的 2／4-bit CQ 時，A 只旋轉一次、所有輸出列一次分派（解碼時省下逐個 gemm 的旋轉與分派）；
// 其他情況依序呼叫 gemm，結果與逐個呼叫相同。
struct GemmOut {
    WRef W;
    int N;
    const float* bias;
    float* C;
    int64_t ldc;
};
void gemm_multi(ThreadPool& pool, int M, int K, const float* A, int64_t lda, const GemmOut* outs, int n_outs);

// CQ 權重的子矩陣：從第 row0 列起
WRef cq_rows(const WRef& W, int64_t row0);
// CQ 權重第 row 列解量化成 K 個 float
void cq_dequant_row(const WRef& W, int64_t row, int K, float* out);
// x 每 group 個（group 為 2 的冪）原地乘上正規化 Walsh-Hadamard 矩陣（Sylvester 排列）；n 須為 group 的倍數
void hadamard_groups(float* x, int n, int group);

// y = (x - mean) / sqrt(var + eps) * w (+ b)；b 可為 nullptr（無 bias 的 LayerNorm）。x 與 y 可為同一塊。
void layer_norm_rows(ThreadPool& pool, const float* x, const float* w, const float* b, float* y, int rows, int D, float eps);

float gelu_erf(float x);
// out[i] = gelu_erf(u[i]) · gate[i]，i ∈ [0, n)。有 AVX2 時 erf 改用 PyTorch 向量化 erf 的同一公式
//（Abramowitz–Stegun 7.1.26，絕對誤差 ≤ 1.5e-7），否則逐元素呼叫 gelu_erf。
void gelu_mul(const float* u, const float* gate, float* out, int n);
// x[i] *= sigmoid(g[i])；y[i] = x[i] · sigmoid(x[i])（SiLU，x 與 y 可為同一塊）。sigmoid(v) = 1 / (1 + exp(−v))。
// AVX2 版的 exp 是 Cephes 多項式，與 std::exp 差在最後一兩位。
void sigmoid_mul(const float* g, float* x, int n);
void silu(const float* x, float* y, int n);

// 雙向多頭注意力，每個查詢只看 |i - j| ≤ half_window 的鍵（half_window < 0 表示全域）。
// q、k、v、out 都是 [L, H*D] 列優先，第 h 頭佔 [h*D, (h+1)*D)。key_valid 為 nullptr 時全部有效。
void attention_bidir(ThreadPool& pool, const float* q, const float* k, const float* v, float* out, int L, int H, int D, int64_t ld_q, int64_t ld_kv,
                     int64_t ld_out, int half_window, const uint8_t* key_valid, float scale);

// RoPE（NeoX 式：前半與後半配對），x 為 [L, H*D]，第 p 列的位置是 pos0 + p
void rope_neox(ThreadPool& pool, float* x, int L, int H, int D, int64_t ld, float theta, int pos0 = 0);

// 因果 GQA 注意力。查詢第 i 列的絕對位置是 p0 + i，只看鍵 j ∈ [max(0, p0 + i - window + 1), p0 + i]（window ≤ 0 表示不限）。
// q：[Tq, Hq*Dqk]；k：[≥ p0+Tq, Hkv*Dqk]；v：[≥ p0+Tq, Hkv*Dv]；out：[Tq, Hq*Dv]。第 h 個查詢頭用第 h / (Hq / Hkv) 個鍵值頭。
void attention_causal(ThreadPool& pool, const float* q, int64_t ld_q, const float* k, int64_t ld_k, const float* v, int64_t ld_v, float* out,
                      int64_t ld_out, int Tq, int p0, int Hq, int Hkv, int Dqk, int Dv, int window, float scale);

}  // namespace strata::cpu
