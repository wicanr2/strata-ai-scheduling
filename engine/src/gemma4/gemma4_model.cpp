// strata-gemma4 的主機端：讀 GGUF、配置 GPU 記憶體、逐 chunk 排 kernel。
// 前向定義對照 HF transformers 5.26 的 modeling_gemma4.py（Gemma4TextModel、Gemma4TextDecoderLayer、Gemma4TextAttention）
// 與 llama.cpp 3cf03257 的 src/models/gemma4.cpp。
#include "gemma4_model.hpp"

#include "gemma4_kernels.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace strata::gemma4 {
namespace {

struct Mat {
    uint16_t* d = nullptr;  // BF16 [n][k]
    int n = 0, k = 0;
};

struct Layer {
    Mat q, k, v, o, gate, up, down, pgate, pproj;
    float* attn_norm = nullptr;
    float* q_norm = nullptr;
    float* k_norm = nullptr;
    float* post_attn = nullptr;
    float* ffn_norm = nullptr;
    float* post_ffn = nullptr;
    float* post_ple = nullptr;
    float scalar = 1.f;
    int hd = 0;
};

// FP32 → BF16（最近偶數捨入）→ FP32
float bf16_round(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
    std::memcpy(&v, &u, 4);
    return v;
}

std::string fmt(const char* f, double a, double b) {
    char buf[256];
    std::snprintf(buf, sizeof buf, f, a, b);
    return buf;
}

bool meta_num(const GgufFile& f, const std::string& key, double& v, std::string& err) {
    const MetaValue* m = f.get(key);
    if (!m || !m->is_num()) {
        err = "GGUF 缺 metadata " + key;
        return false;
    }
    v = m->num();
    return true;
}

bool check_eq(const GgufFile& f, const std::string& key, double want, std::string& err) {
    double v = 0;
    if (!meta_num(f, key, v, err)) return false;
    if (v != want) {
        err = key + fmt("=%g，引擎編譯時固定為 %g", v, want);
        return false;
    }
    return true;
}

// 讀 metadata、核對維度，填 Config 的模型部分
bool read_config(const GgufFile& f, Config& c, std::string& err) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "gemma4") {
        err = "不是 gemma4 的 GGUF";
        return false;
    }
    const std::string a = "gemma4.";
    const struct {
        const char* key;
        double want;
    } fixed[] = {{"block_count", kLayers},
                 {"embedding_length", kHidden},
                 {"feed_forward_length", kFF},
                 {"attention.head_count", kHeads},
                 {"attention.head_count_kv", kKvHeads},
                 {"attention.key_length", kHeadFull},
                 {"attention.value_length", kHeadFull},
                 {"attention.key_length_swa", kHeadSwa},
                 {"attention.value_length_swa", kHeadSwa},
                 {"attention.sliding_window", kWindow},
                 {"attention.shared_kv_layers", kLayers - kKvLayers},
                 {"embedding_length_per_layer_input", kPle},
                 {"rope.dimension_count", kHeadFull},
                 {"rope.dimension_count_swa", kHeadSwa}};
    for (const auto& x : fixed)
        if (!check_eq(f, a + x.key, x.want, err)) return false;
    double eps = 0, bf = 0, bs = 0, sc = 0;
    if (!meta_num(f, a + "attention.layer_norm_rms_epsilon", eps, err) || !meta_num(f, a + "rope.freq_base", bf, err) ||
        !meta_num(f, a + "rope.freq_base_swa", bs, err) || !meta_num(f, a + "final_logit_softcapping", sc, err))
        return false;
    c.eps = static_cast<float>(eps);
    c.rope_base_full = static_cast<float>(bf);
    c.rope_base_swa = static_cast<float>(bs);
    c.softcap = static_cast<float>(sc);
    const MetaValue* pat = f.get(a + "attention.sliding_window_pattern");
    if (!pat || pat->type != MetaType::ARRAY || pat->count != static_cast<uint64_t>(kLayers) || pat->items.size() != static_cast<size_t>(kLayers)) {
        err = "GGUF 的 sliding_window_pattern 不是 42 個布林值";
        return false;
    }
    for (int l = 0; l < kLayers; ++l) c.swa[l] = pat->items[l].u != 0;
    // KV 共用：HF Gemma4TextConfig.kv_sharing_modes，共用層讀前 kKvLayers 層中同型的最後一層
    for (int l = 0; l < kLayers; ++l) {
        if (l < kKvLayers) {
            c.kv_src[l] = l;
            continue;
        }
        int src = -1;
        for (int j = kKvLayers - 1; j >= 0; --j)
            if (c.swa[j] == c.swa[l]) {
                src = j;
                break;
            }
        if (src < 0) {
            err = "共用 KV 的第 " + std::to_string(l) + " 層找不到同型的來源層";
            return false;
        }
        c.kv_src[l] = src;
    }
    const TensorInfo* te = f.find("token_embd.weight");
    if (!te || te->shape != std::vector<uint64_t>{kHidden, kVocab}) {
        err = "token_embd.weight 的形狀不是 [2560, 262144]";
        return false;
    }
    return true;
}

}  // namespace

struct Model::Impl {
    std::unique_ptr<GgufFile> f;
    Config c;
    Layer L[kLayers];
    Mat tok, pleproj;
    float* out_norm = nullptr;
    float* ple_norm = nullptr;
    const uint16_t* ple_table = nullptr;  // host mmap，[vocab][10752]
    float* inv_swa = nullptr;             // [128]
    float* inv_full = nullptr;            // [256]
    float* kc[kKvLayers] = {};
    float* vc[kKvLayers] = {};
    float* x = nullptr;
    float* xn = nullptr;
    float* q = nullptr;
    float* att = nullptr;
    float* o = nullptr;
    float* g = nullptr;
    float* u = nullptr;
    float* ple_all = nullptr;
    float* ple_tmp = nullptr;
    float* pg = nullptr;
    float* logits = nullptr;
    uint16_t* ple_tok_d = nullptr;
    uint16_t* ple_tok_h = nullptr;  // pinned
    float* logits_h = nullptr;      // pinned
    int* ids_d = nullptr;
    int* pos_d = nullptr;
    int* amax_d = nullptr;
    int len = 0;
    cudaStream_t s = nullptr;
    size_t wbytes = 0, sbytes = 0;
    std::vector<void*> dev, host;
    static constexpr int kLogitRows = 64;

    ~Impl() {
        if (s) cudaStreamSynchronize(s);
        for (void* p : dev) cudaFree(p);
        for (void* p : host) cudaFreeHost(p);
        if (s) cudaStreamDestroy(s);
    }

    bool cuda_ok(cudaError_t e, const char* what, std::string& err) {
        if (e == cudaSuccess) return true;
        err = std::string(what) + ": " + cudaGetErrorString(e);
        return false;
    }

    template <class T>
    bool dalloc(T*& p, size_t count, size_t& acct, std::string& err) {
        void* v = nullptr;
        if (!cuda_ok(cudaMalloc(&v, count * sizeof(T)), "cudaMalloc", err)) return false;
        dev.push_back(v);
        p = static_cast<T*>(v);
        acct += count * sizeof(T);
        return true;
    }

    template <class T>
    bool halloc(T*& p, size_t count, std::string& err) {
        void* v = nullptr;
        if (!cuda_ok(cudaMallocHost(&v, count * sizeof(T)), "cudaMallocHost", err)) return false;
        host.push_back(v);
        p = static_cast<T*>(v);
        return true;
    }

    const TensorInfo* tensor(const std::string& name, const char* type, const std::vector<uint64_t>& shape, std::string& err) {
        const TensorInfo* t = f->find(name);
        if (!t) {
            err = "GGUF 缺張量 " + name;
            return nullptr;
        }
        if (std::strcmp(t->type_name(), type) != 0) {
            err = name + " 的型別是 " + t->type_name() + "，要 " + type;
            return nullptr;
        }
        if (t->shape != shape) {
            err = name + " 的形狀不符";
            return nullptr;
        }
        return t;
    }

    bool mat(const std::string& name, int n, int k, Mat& m, std::string& err) {
        const TensorInfo* t = tensor(name, "BF16", {static_cast<uint64_t>(k), static_cast<uint64_t>(n)}, err);
        if (!t || !dalloc(m.d, static_cast<size_t>(n) * k, wbytes, err)) return false;
        if (!cuda_ok(cudaMemcpy(m.d, f->tensor_data(*t), static_cast<size_t>(n) * k * 2, cudaMemcpyHostToDevice), name.c_str(), err)) return false;
        m.n = n;
        m.k = k;
        return true;
    }

    bool vec(const std::string& name, int n, float*& d, std::string& err) {
        const TensorInfo* t = tensor(name, "F32", {static_cast<uint64_t>(n)}, err);
        if (!t || !dalloc(d, static_cast<size_t>(n), wbytes, err)) return false;
        return cuda_ok(cudaMemcpy(d, f->tensor_data(*t), static_cast<size_t>(n) * 4, cudaMemcpyHostToDevice), name.c_str(), err);
    }

    // 預估 GPU 用量（權重＋KV＋啟動值），載入前與 cudaMemGetInfo 比對
    size_t estimate(int max_seq, int chunk) const {
        size_t w = (static_cast<size_t>(kVocab) + kPleRow) * kHidden * 2;
        size_t st = 0;
        for (int l = 0; l < kLayers; ++l) {
            const size_t hd = c.swa[l] ? kHeadSwa : kHeadFull;
            w += (2 * kHeads * hd * kHidden + 3ull * kFF * kHidden + 2ull * kPle * kHidden) * 2;
            if (l < kKvLayers) {
                w += 2 * kKvHeads * hd * kHidden * 2;
                st += 2 * static_cast<size_t>(max_seq) * kKvHeads * hd * 4;
            }
        }
        const size_t C = chunk;
        st += C * (3ull * kHidden + 2ull * kHeads * kHeadFull + 2ull * kFF + 2ull * kPleRow + kPle) * 4 + C * kPleRow * 2 +
              static_cast<size_t>(kLogitRows) * kVocab * 4;
        return w + st;
    }

    void snapshot(int layer, const float* src, float* hid, int c0, int M, int n) {
        for (int i = 0; i < kDumpCount; ++i)
            if (kDumpLayers[i] == layer)
                cudaMemcpyAsync(hid + (static_cast<size_t>(i) * n + c0) * kHidden, src, static_cast<size_t>(M) * kHidden * 4, cudaMemcpyDeviceToHost, s);
    }

    bool chunk_forward(const int* ids, int M, int pos0, bool want, float* hid, int c0, int n, int* amax, std::string& err) {
        // 上一個 chunk 可能還在用 ple_tok_h（pinned、非同步 H2D），先等 stream 清空再覆寫
        if (!cuda_ok(cudaStreamSynchronize(s), "sync", err)) return false;
        std::vector<int> pos(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) pos[m] = pos0 + m;
        for (int m = 0; m < M; ++m)
            std::memcpy(ple_tok_h + static_cast<size_t>(m) * kPleRow, ple_table + static_cast<size_t>(ids[m]) * kPleRow, kPleRow * 2);
        cudaMemcpyAsync(ids_d, ids, static_cast<size_t>(M) * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(pos_d, pos.data(), static_cast<size_t>(M) * 4, cudaMemcpyHostToDevice, s);
        cudaMemcpyAsync(ple_tok_d, ple_tok_h, static_cast<size_t>(M) * kPleRow * 2, cudaMemcpyHostToDevice, s);

        const float eps = c.eps;
        // 詞嵌入的縮放：HF 的 Gemma4TextScaledWordEmbedding 把 sqrt(hidden) 存成 buffer，以 BF16 載入時捨入成 50.5
        // （modeling_gemma4.py 的註解，PR 29402），vLLM 同樣以 BF16 載入。這裡照用 BF16 捨入值；llama.cpp 用精確的 sqrtf。
        // 其餘縮放常數照 HF 的寫法：Python float 轉成 FP32 後相乘
        const float emb_scale = bf16_round(static_cast<float>(std::sqrt(static_cast<double>(kHidden))));
        const float ple_proj_scale = static_cast<float>(std::pow(static_cast<double>(kHidden), -0.5));
        const float ple_tok_scale = static_cast<float>(std::sqrt(static_cast<double>(kPle)));
        const float ple_in_scale = static_cast<float>(std::pow(2.0, -0.5));

        k::embed_rows(tok.d, ids_d, x, M, kHidden, emb_scale, s);
        if (want) snapshot(-1, x, hid, c0, M, n);

        // PLE：token 身分（查表）與上下文（投影）兩部分，[M][42][256]
        k::gemm_bf16w(x, pleproj.d, ple_tmp, M, kPleRow, kHidden, s);
        k::scale(ple_tmp, static_cast<size_t>(M) * kPleRow, ple_proj_scale, s);
        k::rmsnorm(ple_tmp, ple_norm, ple_tmp, M * kLayers, kPle, eps, s);
        k::ple_combine(ple_tmp, ple_tok_d, ple_all, static_cast<size_t>(M) * kPleRow, ple_tok_scale, ple_in_scale, s);

        for (int l = 0; l < kLayers; ++l) {
            const Layer& Ly = L[l];
            const int hd = Ly.hd, qd = kHeads * hd, kvd = kKvHeads * hd;
            const float* inv = c.swa[l] ? inv_swa : inv_full;
            k::rmsnorm(x, Ly.attn_norm, xn, M, kHidden, eps, s);
            k::gemm_bf16w(xn, Ly.q.d, q, M, qd, kHidden, s);
            k::rmsnorm(q, Ly.q_norm, q, M * kHeads, hd, eps, s);
            k::rope_neox(q, pos_d, inv, M, kHeads, hd, s);
            if (l < kKvLayers) {
                // k、v 直接寫進快取的 [pos0, pos0+M) 列
                float* kd = kc[l] + static_cast<size_t>(pos0) * kvd;
                float* vd = vc[l] + static_cast<size_t>(pos0) * kvd;
                k::gemm_bf16w(xn, Ly.k.d, kd, M, kvd, kHidden, s);
                k::rmsnorm(kd, Ly.k_norm, kd, M * kKvHeads, hd, eps, s);
                k::rope_neox(kd, pos_d, inv, M, kKvHeads, hd, s);
                k::gemm_bf16w(xn, Ly.v.d, vd, M, kvd, kHidden, s);
                k::rmsnorm(vd, nullptr, vd, M * kKvHeads, hd, eps, s);
            }
            const int src = c.kv_src[l];
            k::attention(q, kc[src], vc[src], att, M, pos0, kHeads, kKvHeads, hd, c.swa[l] ? kWindow : 0, s);
            k::gemm_bf16w(att, Ly.o.d, o, M, kHidden, qd, s);
            k::rmsnorm_add(o, Ly.post_attn, x, M, kHidden, eps, s);

            k::rmsnorm(x, Ly.ffn_norm, xn, M, kHidden, eps, s);
            k::gemm_bf16w(xn, Ly.gate.d, g, M, kFF, kHidden, s);
            k::gemm_bf16w(xn, Ly.up.d, u, M, kFF, kHidden, s);
            k::gelu_mul(g, u, kFF, g, M, kFF, s);
            k::gemm_bf16w(g, Ly.down.d, o, M, kHidden, kFF, s);
            k::rmsnorm_add(o, Ly.post_ffn, x, M, kHidden, eps, s);

            k::gemm_bf16w(x, Ly.pgate.d, pg, M, kPle, kHidden, s);
            k::gelu_mul(pg, ple_all + static_cast<size_t>(l) * kPle, kPleRow, pg, M, kPle, s);
            k::gemm_bf16w(pg, Ly.pproj.d, o, M, kHidden, kPle, s);
            k::rmsnorm_add(o, Ly.post_ple, x, M, kHidden, eps, s);
            if (Ly.scalar != 1.f) k::scale(x, static_cast<size_t>(M) * kHidden, Ly.scalar, s);
            if (want) snapshot(l, x, hid, c0, M, n);
        }
        k::rmsnorm(x, out_norm, xn, M, kHidden, eps, s);
        if (want) {
            snapshot(kLayers, xn, hid, c0, M, n);
            for (int r0 = 0; r0 < M; r0 += kLogitRows) {
                const int R = std::min(kLogitRows, M - r0);
                k::gemm_bf16w(xn + static_cast<size_t>(r0) * kHidden, tok.d, logits, R, kVocab, kHidden, s);
                k::softcap(logits, static_cast<size_t>(R) * kVocab, c.softcap, s);
                k::argmax_rows(logits, R, kVocab, amax_d, s);
                cudaMemcpyAsync(amax + c0 + r0, amax_d, static_cast<size_t>(R) * 4, cudaMemcpyDeviceToHost, s);
            }
        }
        return cuda_ok(cudaGetLastError(), "kernel launch", err);
    }
};

Model::Model() = default;
Model::~Model() = default;

bool Model::inspect(const std::string& path, std::string& summary, std::string& err) {
    try {
        GgufFile f(path);
        Config c;
        if (!read_config(f, c, err)) return false;
        std::string global, src;
        for (int l = 0; l < kLayers; ++l) {
            if (!c.swa[l]) global += (global.empty() ? "" : ",") + std::to_string(l);
            if (l >= kKvLayers) src += (src.empty() ? "" : ",") + std::to_string(l) + ":" + std::to_string(c.kv_src[l]);
        }
        char buf[512];
        std::snprintf(buf, sizeof buf, "eps=%g rope_base_full=%g rope_base_swa=%g softcap=%g global_layers=%s kv_src=%s tensors=%zu", c.eps, c.rope_base_full,
                      c.rope_base_swa, c.softcap, global.c_str(), src.c_str(), f.tensors().size());
        summary = buf;
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Model::load(const std::string& path, int max_seq, int chunk, std::string& err) {
    p_ = std::make_unique<Impl>();
    Impl& P = *p_;
    try {
        P.f = std::make_unique<GgufFile>(path);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
    Config& c = P.c;
    if (!read_config(*P.f, c, err)) return false;
    if (max_seq < 1 || chunk < 1 || chunk > max_seq) {
        err = "ctx 或 chunk 不合法";
        return false;
    }
    c.max_seq = max_seq;
    c.chunk = chunk;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        err = "沒有可用的 CUDA 裝置";
        return false;
    }
    if (!P.cuda_ok(cudaSetDevice(0), "cudaSetDevice", err)) return false;
    cudaDeviceProp prop{};
    if (!P.cuda_ok(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties", err)) return false;
    c.gpu = prop.name;
    size_t free_b = 0, total_b = 0;
    if (!P.cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;
    const size_t need = P.estimate(max_seq, chunk) + (256ull << 20);
    if (free_b < need) {
        err = fmt("GPU 可用 %.0f MiB，需要約 %.0f MiB", free_b / 1048576.0, need / 1048576.0);
        return false;
    }
    if (!P.cuda_ok(cudaStreamCreateWithFlags(&P.s, cudaStreamNonBlocking), "cudaStreamCreate", err)) return false;

    if (!P.mat("token_embd.weight", kVocab, kHidden, P.tok, err) || !P.mat("per_layer_model_proj.weight", kPleRow, kHidden, P.pleproj, err) ||
        !P.vec("output_norm.weight", kHidden, P.out_norm, err) || !P.vec("per_layer_proj_norm.weight", kPle, P.ple_norm, err))
        return false;
    const TensorInfo* pt = P.tensor("per_layer_token_embd.weight", "BF16", {kPleRow, kVocab}, err);
    if (!pt) return false;
    P.ple_table = reinterpret_cast<const uint16_t*>(P.f->tensor_data(*pt));
    const TensorInfo* rf = P.tensor("rope_freqs.weight", "F32", {kHeadFull / 2}, err);
    if (!rf) return false;

    for (int l = 0; l < kLayers; ++l) {
        Layer& Ly = P.L[l];
        const std::string b = "blk." + std::to_string(l) + ".";
        const int hd = c.swa[l] ? kHeadSwa : kHeadFull;
        Ly.hd = hd;
        if (!P.mat(b + "attn_q.weight", kHeads * hd, kHidden, Ly.q, err) || !P.mat(b + "attn_output.weight", kHidden, kHeads * hd, Ly.o, err) ||
            !P.mat(b + "ffn_gate.weight", kFF, kHidden, Ly.gate, err) || !P.mat(b + "ffn_up.weight", kFF, kHidden, Ly.up, err) ||
            !P.mat(b + "ffn_down.weight", kHidden, kFF, Ly.down, err) || !P.mat(b + "inp_gate.weight", kPle, kHidden, Ly.pgate, err) ||
            !P.mat(b + "proj.weight", kHidden, kPle, Ly.pproj, err) || !P.vec(b + "attn_norm.weight", kHidden, Ly.attn_norm, err) ||
            !P.vec(b + "attn_q_norm.weight", hd, Ly.q_norm, err) || !P.vec(b + "post_attention_norm.weight", kHidden, Ly.post_attn, err) ||
            !P.vec(b + "ffn_norm.weight", kHidden, Ly.ffn_norm, err) || !P.vec(b + "post_ffw_norm.weight", kHidden, Ly.post_ffn, err) ||
            !P.vec(b + "post_norm.weight", kHidden, Ly.post_ple, err))
            return false;
        // 共用 KV 的層在 GGUF 裡仍有 k、v 權重，前向用不到，不上傳
        if (l < kKvLayers && (!P.mat(b + "attn_k.weight", kKvHeads * hd, kHidden, Ly.k, err) || !P.mat(b + "attn_v.weight", kKvHeads * hd, kHidden, Ly.v, err) ||
                              !P.vec(b + "attn_k_norm.weight", hd, Ly.k_norm, err)))
            return false;
        const TensorInfo* ls = P.tensor(b + "layer_output_scale.weight", "F32", {1}, err);
        if (!ls) return false;
        std::memcpy(&Ly.scalar, P.f->tensor_data(*ls), 4);
    }

    // RoPE 頻率，照 HF 以 FP32 計算：滑動層 1/base^(2i/256)；全域層 proportional，
    // rope_freqs 為 1 的對用 1/base^(2i/512)，為 1e30 的對不轉（HF 的 inv_freq 補 0）
    std::vector<float> inv_s(kHeadSwa / 2), inv_f(kHeadFull / 2);
    for (int i = 0; i < kHeadSwa / 2; ++i) inv_s[i] = 1.0f / powf(c.rope_base_swa, static_cast<float>(2 * i) / static_cast<float>(kHeadSwa));
    const float* ff = reinterpret_cast<const float*>(P.f->tensor_data(*rf));
    for (int i = 0; i < kHeadFull / 2; ++i)
        inv_f[i] = ff[i] >= 1e20f ? 0.f : 1.0f / powf(c.rope_base_full, static_cast<float>(2 * i) / static_cast<float>(kHeadFull)) / ff[i];
    if (!P.dalloc(P.inv_swa, inv_s.size(), P.wbytes, err) || !P.dalloc(P.inv_full, inv_f.size(), P.wbytes, err) ||
        !P.cuda_ok(cudaMemcpy(P.inv_swa, inv_s.data(), inv_s.size() * 4, cudaMemcpyHostToDevice), "rope", err) ||
        !P.cuda_ok(cudaMemcpy(P.inv_full, inv_f.data(), inv_f.size() * 4, cudaMemcpyHostToDevice), "rope", err))
        return false;

    for (int l = 0; l < kKvLayers; ++l) {
        const size_t n = static_cast<size_t>(max_seq) * kKvHeads * P.L[l].hd;
        if (!P.dalloc(P.kc[l], n, P.sbytes, err) || !P.dalloc(P.vc[l], n, P.sbytes, err)) return false;
    }
    const size_t C = static_cast<size_t>(chunk);
    if (!P.dalloc(P.x, C * kHidden, P.sbytes, err) || !P.dalloc(P.xn, C * kHidden, P.sbytes, err) || !P.dalloc(P.o, C * kHidden, P.sbytes, err) ||
        !P.dalloc(P.q, C * kHeads * kHeadFull, P.sbytes, err) || !P.dalloc(P.att, C * kHeads * kHeadFull, P.sbytes, err) ||
        !P.dalloc(P.g, C * kFF, P.sbytes, err) || !P.dalloc(P.u, C * kFF, P.sbytes, err) || !P.dalloc(P.ple_all, C * kPleRow, P.sbytes, err) ||
        !P.dalloc(P.ple_tmp, C * kPleRow, P.sbytes, err) || !P.dalloc(P.pg, C * kPle, P.sbytes, err) ||
        !P.dalloc(P.logits, static_cast<size_t>(Impl::kLogitRows) * kVocab, P.sbytes, err) || !P.dalloc(P.ple_tok_d, C * kPleRow, P.sbytes, err) ||
        !P.dalloc(P.ids_d, C, P.sbytes, err) || !P.dalloc(P.pos_d, C, P.sbytes, err) || !P.dalloc(P.amax_d, static_cast<size_t>(Impl::kLogitRows), P.sbytes, err) ||
        !P.halloc(P.ple_tok_h, C * kPleRow, err) || !P.halloc(P.logits_h, static_cast<size_t>(kVocab), err))
        return false;
    return true;
}

void Model::reset() {
    if (p_) p_->len = 0;
}

bool Model::truncate(int n, std::string& err) {
    if (!p_ || n < 0 || n > p_->len) {
        err = "截斷長度超出目前序列";
        return false;
    }
    p_->len = n;
    return true;
}

int Model::length() const { return p_ ? p_->len : 0; }
const Config& Model::cfg() const { return p_->c; }
size_t Model::gpu_weight_bytes() const { return p_ ? p_->wbytes : 0; }
size_t Model::gpu_state_bytes() const { return p_ ? p_->sbytes : 0; }

namespace {
bool write_bin(const std::string& path, const void* data, size_t bytes, std::string& err) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) {
        err = "dump: 無法開啟 " + path;
        return false;
    }
    const bool ok = std::fwrite(data, 1, bytes, fp) == bytes;
    std::fclose(fp);
    if (!ok) err = "dump: 寫入不完整 " + path;
    return ok;
}
}  // namespace

bool Model::feed(const std::vector<int>& ids, int topk, const std::string& dump, Step& out, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    const Config& c = P.c;
    const int n = static_cast<int>(ids.size());
    if (n == 0) {
        err = "空的 token 清單";
        return false;
    }
    for (int id : ids)
        if (id < 0 || id >= kVocab) {
            err = "token id 超出詞表";
            return false;
        }
    if (P.len + n > c.max_seq) {
        err = "序列長度 " + std::to_string(P.len + n) + " 超過 ctx " + std::to_string(c.max_seq);
        return false;
    }
    const bool want = !dump.empty();
    std::vector<float> hid;
    std::vector<int> amax;
    if (want) {
        hid.assign(static_cast<size_t>(kDumpCount) * n * kHidden, 0.f);
        amax.assign(static_cast<size_t>(n), 0);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int lastM = 0;
    for (int c0 = 0; c0 < n; c0 += c.chunk) {
        const int M = std::min(c.chunk, n - c0);
        if (!P.chunk_forward(ids.data() + c0, M, P.len + c0, want, hid.data(), c0, n, amax.data(), err)) return false;
        lastM = M;
    }
    k::gemm_bf16w(P.xn + static_cast<size_t>(lastM - 1) * kHidden, P.tok.d, P.logits, 1, kVocab, kHidden, P.s);
    k::softcap(P.logits, kVocab, c.softcap, P.s);
    cudaMemcpyAsync(P.logits_h, P.logits, static_cast<size_t>(kVocab) * 4, cudaMemcpyDeviceToHost, P.s);
    if (!P.cuda_ok(cudaStreamSynchronize(P.s), "forward", err)) return false;
    P.len += n;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out.length = P.len;

    const float* lg = P.logits_h;
    double mx = -INFINITY;
    for (int i = 0; i < kVocab; ++i) mx = std::max(mx, static_cast<double>(lg[i]));
    double se = 0;
    for (int i = 0; i < kVocab; ++i) se += std::exp(static_cast<double>(lg[i]) - mx);
    out.lse = static_cast<float>(mx + std::log(se));
    const int K = std::max(1, std::min(topk, kVocab));
    std::vector<int> idx(kVocab);
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return lg[a] > lg[b] || (lg[a] == lg[b] && a < b); });
    out.top.clear();
    for (int i = 0; i < K; ++i) out.top.emplace_back(idx[i], lg[idx[i]]);

    if (want && (!write_bin(dump + ".hidden.f32", hid.data(), hid.size() * 4, err) || !write_bin(dump + ".argmax.i32", amax.data(), amax.size() * 4, err) ||
                 !write_bin(dump + ".logits.f32", lg, static_cast<size_t>(kVocab) * 4, err)))
        return false;
    return true;
}

}  // namespace strata::gemma4
