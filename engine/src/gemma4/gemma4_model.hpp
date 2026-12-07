// strata-gemma4：Gemma 4 E4B 文字部分的 Strata 原生 CUDA 引擎。
//
// 權重讀 llama.cpp 轉出的 BF16 GGUF（arch=gemma4）。解碼器各層與詞嵌入（兼輸出層）放 GPU；
// PLE 表（per_layer_token_embd，約 5.6 GB）留在 mmap，逐 token 取一列（10752 個 BF16）送 GPU。
// 啟動值與 KV 一律 FP32，矩陣乘法以 BF16 權重展開成 FP32 累加，數值路徑對齊 HF transformers 的 FP32 前向。
//
// 多條序列共用一份權重，各有自己的 KV：全域層的 KV 依 ctx 線性配置，滑動層用 window+chunk 列的環狀緩衝。
// LoRA（llama.cpp 轉出的 adapter GGUF，F32）可同時載入多組，也可在執行中載入、卸除；每條序列在 RESET 時綁定一組或不用。
//
// 觀察與介入（G6）：FEED 可擷取任意層的殘差與注意力輸出（各頭串接、o 投影之前）；
// 控制向量（每層一個 2560 維向量）在執行中載入，綁到序列後於各層輸出加上 倍率·v[層]。
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace strata::gemma4 {

// E4B 的維度在編譯期固定（Strata 的慣例）；載入時逐項核對 GGUF metadata，不符就拒絕。
constexpr int kLayers = 42;
constexpr int kHidden = 2560;
constexpr int kHeads = 8;
constexpr int kKvHeads = 2;
constexpr int kHeadSwa = 256;
constexpr int kHeadFull = 512;
constexpr int kFF = 10240;
constexpr int kPle = 256;
constexpr int kPleRow = kLayers * kPle;  // 10752
constexpr int kVocab = 262144;
constexpr int kWindow = 512;
constexpr int kKvLayers = 24;  // 前 24 層有自己的 KV；後 18 層共用
constexpr int kMaxSeqs = 8;
constexpr int kMaxLoraRank = 64;
constexpr int kMaxLoras = 16;
constexpr int kMaxCvecs = 16;
// dump 的隱藏狀態：-1 是乘過詞嵌入縮放的詞嵌入，0..41 是各層輸出，42 是 final norm 之後
constexpr int kDumpLayers[] = {-1, 0, 1, 5, 11, 17, 22, 23, 24, 29, 35, 41, 42};
constexpr int kDumpCount = sizeof(kDumpLayers) / sizeof(kDumpLayers[0]);

struct Config {
    bool swa[kLayers] = {};
    int kv_src[kLayers] = {};  // 第 l 層讀哪一層的 KV（共用層讀同型的最後一個非共用層）
    float eps = 0, rope_base_full = 0, rope_base_swa = 0, softcap = 0;
    int max_seq = 0, chunk = 0, n_seq = 0;
    int ring = 0;  // 滑動層 KV 環狀緩衝的列數，min(ctx, window + chunk)
    std::string gpu;
};

struct LoraSpec {
    std::string name, path;
    float scale = 1.f;  // 乘在 alpha/rank 之外，同 llama.cpp 的 --lora-scaled
};

struct LoraInfo {
    std::string name;
    int pairs = 0;  // (層, 投影) 的組數
    int rank = 0;   // 各組的最大 rank
    float alpha = 0, scale = 0;
    bool alive = true;  // 卸除後為 false
};

// FEED 的擷取：<path>.resid.f32 為 [resid 層數][n][2560]（-1 是詞嵌入、42 是 final norm 之後）；
// <path>.attn.f32 依 attn 的順序串接，第 i 塊為 [n][8·head_dim]（滑動層 2048、全域層 4096）；<path>.json 記版面
struct Probe {
    std::string path;
    std::vector<int> resid;
    std::vector<int> attn;
};

struct Step {
    int seq = 0;
    int length = 0;
    std::vector<std::pair<int, float>> top;
    float lse = 0;
    double ms = 0;
};

class Model {
public:
    Model();
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;

    // 只讀 GGUF 標頭並核對維度，不碰 GPU（--info 用）
    static bool inspect(const std::string& path, std::string& summary, std::string& err);
    bool load(const std::string& path, int max_seq, int chunk, int n_seq, const std::vector<LoraSpec>& loras, std::string& err);
    // 清空第 seq 條序列並綁定 LoRA 與控制向量（空字串或 "none" 表示不用）
    bool reset(int seq, const std::string& lora, const std::string& cvec, float cscale, std::string& err);
    // 只換控制向量，不清序列；之後餵入的 token 才受影響
    bool set_cvec(int seq, const std::string& cvec, float cscale, std::string& err);
    // 截斷到前 n 個 token。滑動層的環狀緩衝只留最近 ring 個位置，回退超過 ring-window+1 個 token 時拒絕（要 RESET 重算）
    bool truncate(int seq, int n, std::string& err);
    // 接在第 seq 條序列後面做前向，回最後一個位置的 top-k logits 與 logsumexp。
    // dump 非空時另寫 <dump>.hidden.f32（[kDumpCount][n][2560]）、<dump>.argmax.i32（[n]）、<dump>.logits.f32（最後一列，[vocab]）。
    // probe 非空時另擷取殘差與注意力輸出（與 dump 擇一）。
    bool feed(int seq, const std::vector<int>& ids, int topk, const std::string& dump, const Probe* probe, Step& out, std::string& err);
    // 多條序列一起前向：每段接在各自序列後面，同一條序列最多出現一次。各段的 token 依序併成每次至多 chunk 列，
    // 矩陣乘法共用一次權重讀取；KV 寫入、注意力與 LoRA 依段分開。out[i] 對應 segs[i]，ms 是整批的時間。
    bool batch(const std::vector<std::pair<int, std::vector<int>>>& segs, int topk, std::vector<Step>& out, std::string& err);
    int length(int seq) const;
    const Config& cfg() const;
    const std::vector<LoraInfo>& loras() const;
    // 執行中載入、卸除 LoRA；卸除時不可有序列綁著它
    bool lora_load(const LoraSpec& sp, std::string& err);
    bool lora_drop(const std::string& name, std::string& err);
    // 控制向量：path 為 [42][2560] 的 little-endian f32（430,080 bytes），全為 0 的層不加；卸除時不可有序列綁著它
    bool cvec_load(const std::string& name, const std::string& path, std::string& err);
    bool cvec_drop(const std::string& name, std::string& err);
    std::vector<std::string> cvecs() const;
    size_t gpu_weight_bytes() const;
    size_t gpu_state_bytes() const;
    size_t gpu_lora_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::gemma4
