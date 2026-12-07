// Needle 3（Cactus Compute，Apache-2.0）的 CPU 前向：直接 mmap 出貨的 .cact，CQ 權重不展開。
//
// 結構照 cactus commit 7faf26b 的 needle/model/architecture.py（SimpleAttentionNetwork），.cact 格式照同 commit 的 export.py。
// 一次前向處理一段新 token，接在既有的序列後面；KV、3 抽頭卷積與 Engram 卷積需要的歷史逐位置保存，可截斷回任一長度。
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
    std::vector<std::pair<int, float>> top;  // 最後一個位置 logits 的前 K 名
    float lse = 0;                           // 最後一個位置 logits 的 logsumexp（全詞表），token 機率 = exp(logit − lse)
    int length = 0;                          // 前向後的序列長度
    double ms = 0;
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    bool load(const std::string& path, int threads, std::string& err);
    const Config& cfg() const { return cfg_; }
    int threads() const;
    // .cact 內嵌的 SentencePiece 分詞器（RAW 張量）
    std::pair<const uint8_t*, size_t> tokenizer_blob() const { return {tok_, tok_len_}; }

    void reset();
    bool truncate(int n, std::string& err);
    int length() const { return static_cast<int>(tokens_.size()); }

    // 把 ids 接到序列後面做前向，回傳最後位置 logits 的前 topk 名。
    // dump 非空時寫出這段新 token 的 <dump>.logits.f32 (Tn, V)、<dump>.hidden.f32 (L+1, Tn, d：嵌入與各層 lane 平均)、
    // <dump>.engram.f32 (sites, 2, Tn, d：k 與卷積後的 v)，全部 float32 little-endian。
    bool feed(const std::vector<int>& ids, int topk, const std::string& dump, Step& out, std::string& err);

    // 信心頭（architecture.py ConfidenceHead、probe_pool）對目前整段序列打分：cells 是嵌入 ×√d 與各層的 lane 平均，
    // 先對位置做 softmax 池化（每層每個探針），再對（層，探針）做 softmax 池化（每個查詢），投影成一個 logit。
    // 分數是 sigmoid(logit)。cells 在 feed 時逐位置保存，每個 token 占 (L+1)·d 個 float。
    bool confidence(float& logit, double& ms, std::string& err);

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

    void block(int l, int T0, int Tn, std::vector<float>& x, const std::vector<std::vector<float>>& ek,
               const std::vector<std::vector<float>>& ev);
    void attention(int l, int T0, int Tn, const std::vector<float>& h, std::vector<float>& out);
    void hada_mlp(int l, const float* h, float* out) const;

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
    std::vector<int> tokens_;
    std::unique_ptr<Session> s_;
    std::unique_ptr<cpu::ThreadPool> pool_;
};

}  // namespace strata::needle
