// Needle 3（Cactus Compute，Apache-2.0）的 CPU 前向：直接 mmap 出貨的 .cact，CQ 權重不展開。
//
// 結構照 cactus commit 7faf26b 的 needle/model/architecture.py（SimpleAttentionNetwork），.cact 格式照同 commit 的 export.py。
// 一次前向處理一段新 token，接在既有的序列後面；KV、3 抽頭卷積與 Engram 卷積需要的歷史逐位置保存，可截斷回任一長度。
// 一個 Model 可持有多條序列（load 的 seqs），batch 把多條序列各自的一段 token 合成一次前向（docs/31 §4 P3）。
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "strata/kernels/cpu/dense.hpp"

namespace strata::needle {

struct Config {
    int vocab = 0, out_vocab = 0, d = 0, heads = 0, kv_heads = 0, layers = 0, qk = 0, vd = 0, max_seq = 0;
    int hada_n = 0, lanes = 0, window = 0, taps = 0;
    int slots = 0, sub_dim = 0, tables = 0, eg_taps = 0, eg_dilation = 0, seed_heads = 0;
    std::vector<int> orders, sites;
    uint64_t global_mask = 0;
    float rope_theta = 0;
    int kv_window = 0, kv_bits = 0;  // 標頭帶的部署設定；參考碼前向不使用，這裡只回報
    int group = 0;
    int cq_count[6] = {0, 0, 0, 0, 0, 0};  // 依位元數統計 CQ 張量
    int tensors = 0;
    bool has_confidence = false;
    int conf_probes = 0, conf_queries = 0;  // 信心頭每層的探針數 k 與查詢數 q
};

struct Step {
    int seq = 0;
    std::vector<std::pair<int, float>> top;  // 最後一個位置 logits 的前 K 名
    float lse = 0;                           // 最後一個位置 logits 的 logsumexp（全詞表），token 機率 = exp(logit − lse)
    int length = 0;                          // 前向後的序列長度
    double ms = 0;
};

// batch 的一段：序列 seq 接上 ids，回傳最後位置的前 topk 名
struct Seg {
    int seq = 0;
    std::vector<int> ids;
    int topk = 1;
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // seqs：序列數（≥ 1），各有自己的 token、KV、卷積與 Engram 歷史、cells
    bool load(const std::string& path, int threads, std::string& err, int seqs = 1);
    const Config& cfg() const { return cfg_; }
    int threads() const;
    int seqs() const { return static_cast<int>(s_.size()); }
    // .cact 內嵌的 SentencePiece 分詞器（RAW 張量）
    std::pair<const uint8_t*, size_t> tokenizer_blob() const { return {tok_, tok_len_}; }

    bool reset(int seq, std::string& err);
    bool truncate(int seq, int n, std::string& err);
    int length(int seq = 0) const;

    // 把 ids 接到序列 seq 後面做前向，回傳最後位置 logits 的前 topk 名。
    // dump 非空時寫出這段新 token 的 <dump>.logits.f32 (Tn, V)、<dump>.hidden.f32 (L+1, Tn, d：嵌入與各層 lane 平均)、
    // <dump>.engram.f32 (sites, 2, Tn, d：k 與卷積後的 v)，全部 float32 little-endian。
    bool feed(int seq, const std::vector<int>& ids, int topk, const std::string& dump, Step& out, std::string& err);

    // 多條序列一起前向：每段的列接成一個矩陣，逐列運算一起做，卷積、RoPE、注意力依各段的位置與歷史。
    // 矩陣乘依段長走單獨前向時的路徑（長度 1 的段合用 gemm_multi_rows1，其餘各自呼叫），所以每段的結果與單獨 feed 逐位元相同。
    // 同一條序列只能出現一次；任何一段不合法時整批不動，回傳 false。out 依 segs 的順序，ms 都是整批時間。
    bool batch(const std::vector<Seg>& segs, std::vector<Step>& out, std::string& err);

    // 信心頭（architecture.py ConfidenceHead、probe_pool）對序列 seq 目前整段打分：cells 是嵌入 ×√d 與各層的 lane 平均，
    // 先對位置做 softmax 池化（每層每個探針），再對（層，探針）做 softmax 池化（每個查詢），投影成一個 logit。
    // 分數是 sigmoid(logit)。cells 在 feed 時逐位置保存，每個 token 占 (L+1)·d 個 float。
    bool confidence(int seq, float& logit, double& ms, std::string& err);

    // cpu::profile().on 時，feed 依階段累計牆鐘毫秒（含其中的 gemm 與注意力）。名稱見 stage_names()。
    static constexpr int kStages = 10;
    static double* stage_ms();
    static const char* const* stage_names();

private:
    struct Layer;
    struct Site;
    struct Session;
    struct Probe {
        std::vector<float> probes, gain, query, row_bias, proj, bias;  // 解量化成 float32 的私有複本
        int k = 0, q = 0, out = 0;
    };

    struct Part;  // 一次前向裡的一段（needle_model.cpp）
    struct Rows;  // 一次前向的列：各段與每一列所屬的段、位置

    bool forward(const Rows& R, const std::string& dump, std::vector<Step>& out, std::string& err);
    void block(int l, const Rows& R, std::vector<float>& x, const std::vector<std::vector<float>>& ek, const std::vector<std::vector<float>>& ev);
    void attention(int l, const Rows& R, const std::vector<float>& h, std::vector<float>& out);
    void hada_mlp(int l, const float* h, float* out) const;
    // 矩陣乘：只有一段時直接呼叫 gemm_multi（單一輸出用 gemm）；多段時長度 1 的段合用 gemm_multi_rows1，其餘逐段呼叫
    void mm(const Rows& R, int K, const float* A, int64_t lda, const cpu::GemmOut* outs, int n_outs);
    // mm 的子集：只算每段的最後一列（輸出頭），A 與 C 的第 i 列對應第 i 段
    void mm_last(int nparts, int K, const float* A, int64_t lda, const cpu::GemmOut& out);

    Config cfg_;
    void* map_ = nullptr;
    size_t map_len_ = 0;
    const uint8_t* tok_ = nullptr;
    size_t tok_len_ = 0;
    std::vector<float> cb_[5];  // 依位元數（2、3、4）的碼本
    cpu::WRef embed_, phi_pre_, phi_post_, phi_res_;
    std::vector<Layer> layers_;
    std::vector<Site> sites_;
    std::vector<int> site_of_layer_;  // 每層對應的 Engram 站，沒有為 -1
    std::vector<float> a_pre_, a_post_, a_res_, b_pre_, b_post_, b_res_, final_norm_;
    std::vector<int> p1_, p2_;
    Probe conf_;
    std::vector<std::unique_ptr<Session>> s_;
    std::unique_ptr<cpu::ThreadPool> pool_;
};

}  // namespace strata::needle
