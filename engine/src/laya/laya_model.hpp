// Laya 決策模型（ModernBERT／mmBERT 編碼器＋決策頭）的 CPU 推論。
//
// 權重檔是 terminal/tools/laya_to_gguf.py 產生的 GGUF，以唯讀 mmap 開啟：權重只在 page cache 存一份，
// 同一個檔被多個行程開啟時共用實體頁。矩陣保持原型別（F16、BF16 或 F32），GEMM 打包 panel 時才轉成 FP32；啟動值全程 FP32。
// 計算對應 transformers v5.26.0 的 modeling_modernbert.py 與 convaiinnovations/laya ed6524f 的 rl_common.py:81-124。
#pragma once

#include <memory>
#include <string>
#include <vector>

namespace strata::laya {

struct Config {
    int hidden = 0, layers = 0, heads = 0, inter = 0, local_attention = 0, vocab = 0;
    int head_layers = 0, head_heads = 0, head_ffn = 0, actions = 0, max_len = 0, head_max_len = 0;
    int pad = 0, cls = 0, sep = 0, mask = 0;
    std::vector<bool> is_global;
    float theta_global = 0, theta_local = 0, eps = 1e-5f;
    std::vector<float> temperature;
    std::string temperature_by_options_json, revision, code_revision;
};

struct Result {
    std::vector<float> logits;     // 每個選項一個，未校準
    std::vector<float> act_probs;  // softmax(act_head)，[回答, 升級]
    double ms = 0;                 // 前向時間（不含分詞）；score_batch 時是整批的時間
};

// score_batch 的一條序列：組好的 token、選項 [MASK] 的位置、題型（0 choice、1 score、2 noul）
struct Seq {
    std::vector<int> ids, markers;
    int qtype = 0;
};

class Model {
public:
    Model();
    ~Model();
    // f32_weights：矩陣在載入時轉成 FP32 私有副本（不再與其他行程共用 mmap 頁），GEMM 不必每次轉換
    bool load(const std::string& path, int threads, std::string& err, bool f32_weights = false);
    bool f32_weights() const;
    const Config& cfg() const;
    int threads() const;
    std::string weight_type() const;  // 矩陣在檔案裡的型別，例如 F16
    // dump_prefix 非空時，把各段中間值以 float32 原始位元組寫成 <prefix>.<段名>：
    //   emb（嵌入＋LayerNorm）、layerNN（第 NN 層編碼器輸出）、last（final norm 後）、headN、marker、act_logits
    bool score(const std::vector<int>& ids, const std::vector<int>& markers, int qtype, Result& out, std::string& err,
               const std::string& dump_prefix = std::string());
    // 多條序列一起前向。所有序列的列接成一個 [ΣL, d]：嵌入、LayerNorm、GEMM、GELU 等逐列運算一次做完，
    // RoPE 與注意力逐序列（位置從 0 起、不跨序列）；選項打分與 act_head 也併成一個 GEMM。
    // GEMM 每個輸出元素的累加順序與 M 無關（kernels/cpu/dense.hpp），所以每條序列的結果應與單獨呼叫 score 逐位元相同，
    // strata-laya --batch-check 驗證這點。dump_prefix 只在一條序列時可用。score 是一條序列的 score_batch。
    bool score_batch(const std::vector<Seq>& seqs, std::vector<Result>& out, std::string& err,
                     const std::string& dump_prefix = std::string());

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::laya
