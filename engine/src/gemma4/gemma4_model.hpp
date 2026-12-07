// strata-gemma4：Gemma 4 E4B 文字部分的 Strata 原生 CUDA 引擎（G1：單序列前向）。
//
// 權重讀 llama.cpp 轉出的 BF16 GGUF（arch=gemma4）。解碼器各層與詞嵌入（兼輸出層）放 GPU；
// PLE 表（per_layer_token_embd，約 5.6 GB）留在 mmap，逐 token 取一列（10752 個 BF16）送 GPU。
// 啟動值與 KV 一律 FP32，矩陣乘法以 BF16 權重展開成 FP32 累加，數值路徑對齊 HF transformers 的 FP32 前向。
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
// dump 的隱藏狀態：-1 是乘過 sqrt(hidden) 的詞嵌入，0..41 是各層輸出，42 是 final norm 之後
constexpr int kDumpLayers[] = {-1, 0, 1, 5, 11, 17, 22, 23, 24, 29, 35, 41, 42};
constexpr int kDumpCount = sizeof(kDumpLayers) / sizeof(kDumpLayers[0]);

struct Config {
    bool swa[kLayers] = {};
    int kv_src[kLayers] = {};  // 第 l 層讀哪一層的 KV（共用層讀同型的最後一個非共用層）
    float eps = 0, rope_base_full = 0, rope_base_swa = 0, softcap = 0;
    int max_seq = 0, chunk = 0;
    std::string gpu;
};

struct Step {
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
    bool load(const std::string& path, int max_seq, int chunk, std::string& err);
    void reset();
    bool truncate(int n, std::string& err);
    // 接在序列後面做前向，回最後一個位置的 top-k logits 與 logsumexp。
    // dump 非空時另寫 <dump>.hidden.f32（[kDumpCount][n][2560]）、<dump>.argmax.i32（[n]）、<dump>.logits.f32（最後一列，[vocab]）。
    bool feed(const std::vector<int>& ids, int topk, const std::string& dump, Step& out, std::string& err);
    int length() const;
    const Config& cfg() const;
    size_t gpu_weight_bytes() const;
    size_t gpu_state_bytes() const;

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace strata::gemma4
