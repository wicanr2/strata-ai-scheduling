// strata-gemma4 的主機端：讀 GGUF、配置 GPU 記憶體、逐次前向排 kernel；多條序列、LoRA。
// 前向定義對照 HF transformers 5.26 的 modeling_gemma4.py（Gemma4TextModel、Gemma4TextDecoderLayer、Gemma4TextAttention）
// 與 llama.cpp 3cf03257 的 src/models/gemma4.cpp。
#include "gemma4_model.hpp"

#include "gemma4_kernels.hpp"
#include "strata/artifact/gguf_reader.hpp"

#include <cuda_runtime.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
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

// LoRA 能掛的投影；GGUF 張量名 blk.<l>.<名稱>.weight.lora_a|lora_b（llama.cpp convert_lora_to_gguf.py）
enum Proj { kQ = 0, kK, kV, kO, kProjCount };
const char* const kProjName[kProjCount] = {"attn_q", "attn_k", "attn_v", "attn_output"};

// 第 l 層投影 p 的輸入、輸出維度
void proj_dims(const Config& c, int l, int p, int& din, int& dout) {
    const int hd = c.swa[l] ? kHeadSwa : kHeadFull;
    if (p == kQ) {
        din = kHidden;
        dout = kHeads * hd;
    } else if (p == kO) {
        din = kHeads * hd;
        dout = kHidden;
    } else {
        din = kHidden;
        dout = kKvHeads * hd;
    }
}

bool parse_lora_name(const std::string& n, int& l, int& p, bool& is_a) {
    if (n.rfind("blk.", 0) != 0) return false;
    size_t i = 4;
    int v = 0;
    while (i < n.size() && i < 7 && std::isdigit(static_cast<unsigned char>(n[i]))) v = v * 10 + (n[i++] - '0');
    if (i == 4 || i >= n.size() || n[i] != '.' || v >= kLayers) return false;
    const std::string rest = n.substr(i + 1);
    for (int k = 0; k < kProjCount; ++k) {
        const std::string base = std::string(kProjName[k]) + ".weight.lora_";
        if (rest == base + "a" || rest == base + "b") {
            l = v;
            p = k;
            is_a = rest.back() == 'a';
            return true;
        }
    }
    return false;
}

struct LoraFile {
    LoraSpec spec;
    std::unique_ptr<GgufFile> f;
    const TensorInfo* a[kProjCount][kLayers] = {};
    const TensorInfo* b[kProjCount][kLayers] = {};
    float alpha = 0;
    int pairs = 0, rank = 0;
    size_t bytes = 0;
};

// 核對 adapter GGUF：arch、type，只含本引擎會用到的 (層, 投影)，a、b 成對、F32、形狀相符。
// 有任何張量用不到就拒絕，不默默略過。
bool open_lora(const Config& c, const LoraSpec& sp, LoraFile& lf, std::string& err) {
    lf.spec = sp;
    const std::string who = "LoRA " + sp.name + ": ";
    try {
        lf.f = std::make_unique<GgufFile>(sp.path);
    } catch (const std::exception& e) {
        err = who + e.what();
        return false;
    }
    const GgufFile& f = *lf.f;
    auto str = [&](const char* key) {
        const MetaValue* m = f.get(key);
        return m && m->type == MetaType::STRING ? m->s : std::string();
    };
    if (str("general.architecture") != "gemma4" || str("general.type") != "adapter" || str("adapter.type") != "lora") {
        err = who + "不是 gemma4 的 LoRA adapter GGUF";
        return false;
    }
    double alpha = 0;
    if (!meta_num(f, "adapter.lora.alpha", alpha, err)) {
        err = who + err;
        return false;
    }
    lf.alpha = static_cast<float>(alpha);
    for (const TensorInfo& t : f.tensors()) {
        int l = -1, p = -1;
        bool is_a = false;
        if (!parse_lora_name(t.name, l, p, is_a)) {
            err = who + "不支援的張量 " + t.name;
            return false;
        }
        if (l >= kKvLayers && (p == kK || p == kV)) {
            err = who + t.name + " 在共用 KV 的層，這些層不算 k、v";
            return false;
        }
        if (std::strcmp(t.type_name(), "F32") != 0) {
            err = who + t.name + " 的型別是 " + t.type_name() + "，要 F32";
            return false;
        }
        (is_a ? lf.a : lf.b)[p][l] = &t;
    }
    for (int p = 0; p < kProjCount; ++p)
        for (int l = 0; l < kLayers; ++l) {
            const TensorInfo* A = lf.a[p][l];
            const TensorInfo* B = lf.b[p][l];
            if (!A && !B) continue;
            const std::string nm = "blk." + std::to_string(l) + "." + kProjName[p];
            if (!A || !B) {
                err = who + nm + " 的 lora_a、lora_b 不成對";
                return false;
            }
            int din = 0, dout = 0;
            proj_dims(c, l, p, din, dout);
            // GGUF 形狀 dim0 變化最快：lora_a [din, r] 即 r 列、每列 din 個值；lora_b [r, dout] 即 dout 列、每列 r 個值
            if (A->shape.size() != 2 || B->shape.size() != 2 || A->shape[0] != static_cast<uint64_t>(din) || B->shape[1] != static_cast<uint64_t>(dout) ||
                A->shape[1] != B->shape[0] || A->shape[1] < 1 || A->shape[1] > static_cast<uint64_t>(kMaxLoraRank)) {
                err = who + nm + " 的形狀不符（或 rank 超過 " + std::to_string(kMaxLoraRank) + "）";
                return false;
            }
            const int r = static_cast<int>(A->shape[1]);
            lf.rank = std::max(lf.rank, r);
            lf.bytes += static_cast<size_t>(din + dout) * r * 4;
            ++lf.pairs;
        }
    if (lf.pairs == 0) {
        err = who + "沒有任何 LoRA 張量";
        return false;
    }
    return true;
}

}  // namespace

struct Model::Impl {
    struct LoraMat {
        float* a = nullptr;  // [r][din]
        float* b = nullptr;  // [dout][r]
        int r = 0;
        float s = 0;  // scale·alpha/r
        size_t abytes = 0, bbytes = 0;
    };
    struct Adapter {
        LoraMat m[kProjCount][kLayers];
    };
    // 控制向量：[42][2560]，nz[l] 為第 l 層是否非零
    struct Cvec {
        std::string name;
        float* d = nullptr;
        bool nz[kLayers] = {};
        bool alive = false;
    };
    struct Seq {
        float* kc[kKvLayers] = {};  // 滑動層 [ring][kv_heads][256]，全域層 [ctx][kv_heads][512]
        float* vc[kKvLayers] = {};
        int len = 0;
        int lora = -1;
        int cvec = -1;
        float cscale = 0;
    };
    // FEED 的擷取（只用於單段）：resid_h 為 [resid 數][n][2560]，attn_h 的第 i 塊從 attn_off[i] 起，[n][8·hd]
    struct Capture {
        std::vector<int> resid, attn;
        std::vector<size_t> attn_off;
        std::vector<float> resid_h, attn_h;
        int n = 0;
    };
    // 一次前向裡同一條序列的連續列：本批第 row0..row0+M-1 列，位置 pos0..pos0+M-1
    struct Piece {
        int seq, row0, M, pos0;
    };

    std::unique_ptr<GgufFile> f;
    Config c;
    Layer L[kLayers];
    Mat tok, pleproj;
    float* out_norm = nullptr;
    float* ple_norm = nullptr;
    const uint16_t* ple_table = nullptr;  // host mmap，[vocab][10752]
    float* inv_swa = nullptr;             // [128]
    float* inv_full = nullptr;            // [256]
    Seq sq[kMaxSeqs];
    std::vector<Adapter> ad;
    std::vector<LoraInfo> ainfo;
    std::vector<Cvec> cv;
    float* x = nullptr;
    float* xn = nullptr;
    float* q = nullptr;
    float* kt = nullptr;
    float* vt = nullptr;
    float* att = nullptr;
    float* o = nullptr;
    float* g = nullptr;
    float* u = nullptr;
    float* ple_all = nullptr;
    float* ple_tmp = nullptr;
    float* pg = nullptr;
    float* lt = nullptr;
    float* lastx = nullptr;
    float* logits = nullptr;
    uint16_t* ple_tok_d = nullptr;
    uint16_t* ple_tok_h = nullptr;  // pinned
    float* logits_h = nullptr;      // pinned，[n_seq][vocab]
    int* ids_d = nullptr;
    int* pos_d = nullptr;
    int* amax_d = nullptr;
    cudaStream_t s = nullptr;
    size_t wbytes = 0, sbytes = 0, lbytes = 0, cbytes = 0;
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

    bool seq_ok(int seq, std::string& err) const {
        if (seq >= 0 && seq < c.n_seq) return true;
        err = "序列編號 " + std::to_string(seq) + " 超出 0.." + std::to_string(c.n_seq - 1);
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

    // 釋放 dalloc 配置的一塊（執行中卸除 LoRA、控制向量用）；先等 stream 清空
    void dfree(void* p, size_t bytes, size_t& acct) {
        if (!p) return;
        cudaStreamSynchronize(s);
        const auto it = std::find(dev.begin(), dev.end(), p);
        if (it != dev.end()) dev.erase(it);
        cudaFree(p);
        acct -= bytes;
    }

    int find_lora(const std::string& name) const {
        for (size_t i = 0; i < ainfo.size(); ++i)
            if (ainfo[i].alive && ainfo[i].name == name) return static_cast<int>(i);
        return -1;
    }

    int find_cvec(const std::string& name) const {
        for (size_t i = 0; i < cv.size(); ++i)
            if (cv[i].alive && cv[i].name == name) return static_cast<int>(i);
        return -1;
    }

    // 已核對的 adapter 上傳到 GPU，放進第 slot 組（slot == ad.size() 時新增）
    bool install_lora(size_t slot, const LoraFile& lf, std::string& err) {
        if (slot == ad.size()) {
            ad.emplace_back();
            ainfo.emplace_back();
        }
        ad[slot] = Adapter{};
        for (int p = 0; p < kProjCount; ++p)
            for (int l = 0; l < kLayers; ++l) {
                if (!lf.a[p][l]) continue;
                LoraMat& lm = ad[slot].m[p][l];
                lm.r = static_cast<int>(lf.a[p][l]->shape[1]);
                // scale = 使用者倍率·alpha/rank（alpha 為 0 時只用倍率，同 llama.cpp）
                lm.s = lf.spec.scale * (lf.alpha != 0.f ? lf.alpha / static_cast<float>(lm.r) : 1.f);
                lm.abytes = static_cast<size_t>(lf.a[p][l]->shape[0]) * lf.a[p][l]->shape[1] * 4;
                lm.bbytes = static_cast<size_t>(lf.b[p][l]->shape[0]) * lf.b[p][l]->shape[1] * 4;
                if (!upload_f32(*lf.f, *lf.a[p][l], lm.a, err) || !upload_f32(*lf.f, *lf.b[p][l], lm.b, err)) return false;
            }
        LoraInfo& inf = ainfo[slot];
        inf.name = lf.spec.name;
        inf.pairs = lf.pairs;
        inf.rank = lf.rank;
        inf.alpha = lf.alpha;
        inf.scale = lf.spec.scale;
        inf.alive = true;
        return true;
    }

    void free_lora(size_t slot) {
        for (int p = 0; p < kProjCount; ++p)
            for (int l = 0; l < kLayers; ++l) {
                LoraMat& lm = ad[slot].m[p][l];
                dfree(lm.a, lm.abytes, lbytes);
                dfree(lm.b, lm.bbytes, lbytes);
                lm = LoraMat{};
            }
        ainfo[slot].alive = false;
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

    bool upload_f32(const GgufFile& g, const TensorInfo& t, float*& d, std::string& err) {
        const size_t n = static_cast<size_t>(t.shape[0]) * t.shape[1];
        if (!dalloc(d, n, lbytes, err)) return false;
        return cuda_ok(cudaMemcpy(d, g.tensor_data(t), n * 4, cudaMemcpyHostToDevice), t.name.c_str(), err);
    }

    // 預估 GPU 用量（權重＋各序列 KV＋啟動值＋LoRA），載入前與 cudaMemGetInfo 比對
    size_t estimate(size_t lora_bytes) const {
        size_t w = (static_cast<size_t>(kVocab) + kPleRow) * kHidden * 2;
        size_t st = 0;
        for (int l = 0; l < kLayers; ++l) {
            const size_t hd = c.swa[l] ? kHeadSwa : kHeadFull;
            w += (2 * kHeads * hd * kHidden + 3ull * kFF * kHidden + 2ull * kPle * kHidden) * 2;
            if (l < kKvLayers) {
                w += 2 * kKvHeads * hd * kHidden * 2;
                const size_t rows = c.swa[l] ? c.ring : c.max_seq;
                st += static_cast<size_t>(c.n_seq) * 2 * rows * kKvHeads * hd * 4;
            }
        }
        const size_t C = c.chunk;
        st += C * (3ull * kHidden + 2ull * kHeads * kHeadFull + 2ull * kKvHeads * kHeadFull + 2ull * kFF + 2ull * kPleRow + kPle + kMaxLoraRank) * 4 +
              C * kPleRow * 2 + static_cast<size_t>(kLogitRows) * kVocab * 4 + static_cast<size_t>(kMaxSeqs) * kHidden * 4;
        return w + st + lora_bytes;
    }

    // 擷取：resid 的第 layer 層、attn 的第 layer 層（c0 是本次前向第一列在整段的列號）
    void cap_resid(Capture* cp, int layer, const float* src, int c0, int M) {
        for (size_t i = 0; i < cp->resid.size(); ++i)
            if (cp->resid[i] == layer)
                cudaMemcpyAsync(cp->resid_h.data() + (i * cp->n + c0) * kHidden, src, static_cast<size_t>(M) * kHidden * 4, cudaMemcpyDeviceToHost, s);
    }
    void cap_attn(Capture* cp, int layer, const float* src, int width, int c0, int M) {
        for (size_t i = 0; i < cp->attn.size(); ++i)
            if (cp->attn[i] == layer)
                cudaMemcpyAsync(cp->attn_h.data() + cp->attn_off[i] + static_cast<size_t>(c0) * width, src, static_cast<size_t>(M) * width * 4,
                                cudaMemcpyDeviceToHost, s);
    }

    void snapshot(int layer, const float* src, float* hid, int c0, int M, int n) {
        for (int i = 0; i < kDumpCount; ++i)
            if (kDumpLayers[i] == layer)
                cudaMemcpyAsync(hid + (static_cast<size_t>(i) * n + c0) * kHidden, src, static_cast<size_t>(M) * kHidden * 4, cudaMemcpyDeviceToHost, s);
    }

    // out[row0 段] += 各段所綁 LoRA 的 B·A·in；沒綁或該 (層, 投影) 沒有 LoRA 的段不動
    void lora(const std::vector<Piece>& pcs, int p, int l, const float* in, int din, float* out, int dout) {
        for (const Piece& pc : pcs) {
            const int a = sq[pc.seq].lora;
            if (a < 0) continue;
            const LoraMat& lm = ad[a].m[p][l];
            if (!lm.a) continue;
            k::lora_down(in + static_cast<size_t>(pc.row0) * din, lm.a, lt, pc.M, din, lm.r, s);
            k::lora_up(lt, lm.b, out + static_cast<size_t>(pc.row0) * dout, pc.M, dout, lm.r, lm.s, s);
        }
    }

    // 一次前向，M 列。want（dump）與 cp（擷取）只在單段時使用。
    bool forward(const int* ids, const std::vector<Piece>& pcs, int M, bool want, float* hid, int c0, int n, int* amax, Capture* cp, std::string& err) {
        // 上一次前向可能還在用 ple_tok_h（pinned、非同步 H2D），先等 stream 清空再覆寫
        if (!cuda_ok(cudaStreamSynchronize(s), "sync", err)) return false;
        std::vector<int> pos(static_cast<size_t>(M));
        for (const Piece& pc : pcs)
            for (int m = 0; m < pc.M; ++m) pos[pc.row0 + m] = pc.pos0 + m;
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
        if (cp) cap_resid(cp, -1, x, c0, M);

        // PLE：token 身分（查表）與上下文（投影）兩部分，[M][42][256]
        k::gemm_bf16w(x, pleproj.d, ple_tmp, M, kPleRow, kHidden, s);
        k::scale(ple_tmp, static_cast<size_t>(M) * kPleRow, ple_proj_scale, s);
        k::rmsnorm(ple_tmp, ple_norm, ple_tmp, M * kLayers, kPle, eps, s);
        k::ple_combine(ple_tmp, ple_tok_d, ple_all, static_cast<size_t>(M) * kPleRow, ple_tok_scale, ple_in_scale, s);

        for (int l = 0; l < kLayers; ++l) {
            const Layer& Ly = L[l];
            const int hd = Ly.hd, qd = kHeads * hd, kvd = kKvHeads * hd;
            const float* inv = c.swa[l] ? inv_swa : inv_full;
            const int ring = c.swa[l] ? c.ring : 0;
            k::rmsnorm(x, Ly.attn_norm, xn, M, kHidden, eps, s);
            k::gemm_bf16w(xn, Ly.q.d, q, M, qd, kHidden, s);
            lora(pcs, kQ, l, xn, kHidden, q, qd);
            k::rmsnorm(q, Ly.q_norm, q, M * kHeads, hd, eps, s);
            k::rope_neox(q, pos_d, inv, M, kHeads, hd, s);
            if (l < kKvLayers) {
                k::gemm_bf16w(xn, Ly.k.d, kt, M, kvd, kHidden, s);
                lora(pcs, kK, l, xn, kHidden, kt, kvd);
                k::rmsnorm(kt, Ly.k_norm, kt, M * kKvHeads, hd, eps, s);
                k::rope_neox(kt, pos_d, inv, M, kKvHeads, hd, s);
                k::gemm_bf16w(xn, Ly.v.d, vt, M, kvd, kHidden, s);
                lora(pcs, kV, l, xn, kHidden, vt, kvd);
                k::rmsnorm(vt, nullptr, vt, M * kKvHeads, hd, eps, s);
                for (const Piece& pc : pcs) {
                    const size_t off = static_cast<size_t>(pc.row0) * kvd;
                    k::scatter_rows(kt + off, sq[pc.seq].kc[l], pc.M, kvd, pc.pos0, ring, s);
                    k::scatter_rows(vt + off, sq[pc.seq].vc[l], pc.M, kvd, pc.pos0, ring, s);
                }
            }
            const int src = c.kv_src[l];
            for (const Piece& pc : pcs) {
                const size_t off = static_cast<size_t>(pc.row0) * qd;
                k::attention(q + off, sq[pc.seq].kc[src], sq[pc.seq].vc[src], att + off, pc.M, pc.pos0, kHeads, kKvHeads, hd, c.swa[l] ? kWindow : 0, ring, s);
            }
            if (cp) cap_attn(cp, l, att, qd, c0, M);
            k::gemm_bf16w(att, Ly.o.d, o, M, kHidden, qd, s);
            lora(pcs, kO, l, att, qd, o, kHidden);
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
            // 控制向量：加在層輸出（含 layer_output_scale）上，之後的層與擷取都看到加過的值
            for (const Piece& pc : pcs) {
                const Seq& qs = sq[pc.seq];
                if (qs.cvec < 0 || qs.cscale == 0.f || !cv[qs.cvec].nz[l]) continue;
                k::add_vec_rows(x + static_cast<size_t>(pc.row0) * kHidden, cv[qs.cvec].d + static_cast<size_t>(l) * kHidden, pc.M, kHidden, qs.cscale, s);
            }
            if (want) snapshot(l, x, hid, c0, M, n);
            if (cp) cap_resid(cp, l, x, c0, M);
        }
        k::rmsnorm(x, out_norm, xn, M, kHidden, eps, s);
        if (cp) cap_resid(cp, kLayers, xn, c0, M);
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

    // logits 的 top-k 與 logsumexp（host，double 累加）
    static void fill_step(const float* lg, int topk, Step& out) {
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
    }

    bool check_ids(const std::vector<int>& ids, int seq, std::string& err) const {
        if (ids.empty()) {
            err = "空的 token 清單";
            return false;
        }
        for (int id : ids)
            if (id < 0 || id >= kVocab) {
                err = "token id 超出詞表";
                return false;
            }
        const size_t total = static_cast<size_t>(sq[seq].len) + ids.size();
        if (total > static_cast<size_t>(c.max_seq)) {
            err = "序列 " + std::to_string(seq) + " 長度 " + std::to_string(total) + " 超過 ctx " + std::to_string(c.max_seq);
            return false;
        }
        return true;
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

bool Model::load(const std::string& path, int max_seq, int chunk, int n_seq, const std::vector<LoraSpec>& loras, std::string& err) {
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
    if (max_seq < 1 || chunk < 1 || chunk > max_seq || n_seq < 1 || n_seq > kMaxSeqs) {
        err = "ctx、chunk 或序列數不合法";
        return false;
    }
    c.max_seq = max_seq;
    c.chunk = chunk;
    c.n_seq = n_seq;
    // 滑動層的第 p 個位置存在第 p % ring 列。一次前向寫入至多 chunk 個位置，其中最早一列要看到前 window-1 個位置，
    // 所以 ring ≥ window + chunk - 1 就不會覆蓋到還要讀的列
    c.ring = std::min(max_seq, kWindow + chunk);

    if (loras.size() > static_cast<size_t>(kMaxLoras)) {
        err = "LoRA 至多 " + std::to_string(kMaxLoras) + " 組";
        return false;
    }
    std::vector<LoraFile> lfs(loras.size());
    size_t lora_bytes = 0;
    for (size_t i = 0; i < loras.size(); ++i) {
        const std::string& nm = loras[i].name;
        if (nm.empty() || nm == "none") {
            err = "LoRA 名稱不可為空或 none";
            return false;
        }
        for (size_t j = 0; j < i; ++j)
            if (loras[j].name == nm) {
                err = "LoRA 名稱重複：" + nm;
                return false;
            }
        if (!open_lora(c, loras[i], lfs[i], err)) return false;
        lora_bytes += lfs[i].bytes;
    }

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
    const size_t need = P.estimate(lora_bytes) + (256ull << 20);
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
    // G2：STRATA_PLE_MLOCK=1 時把 PLE 表（BF16，約 5.6 GB）鎖在 RAM，逐 token 取列不會因頁面被換出而缺頁。
    // 鎖不住就讓載入失敗，不默默退回未鎖定；容器要給 --ulimit memlock=-1（或 CAP_IPC_LOCK）。
    if (const char* ev = std::getenv("STRATA_PLE_MLOCK"); ev && std::strcmp(ev, "1") == 0) {
        const size_t bytes = static_cast<size_t>(kVocab) * kPleRow * 2;
        const uintptr_t pg = static_cast<uintptr_t>(sysconf(_SC_PAGESIZE));
        const uintptr_t lo = reinterpret_cast<uintptr_t>(P.ple_table) & ~(pg - 1);
        const uintptr_t hi = (reinterpret_cast<uintptr_t>(P.ple_table) + bytes + pg - 1) & ~(pg - 1);
        if (mlock(reinterpret_cast<const void*>(lo), hi - lo) != 0) {
            err = fmt("mlock PLE 表 %.0f MiB 失敗，errno %.0f：", (hi - lo) / 1048576.0, errno) + std::strerror(errno) + "（容器要 --ulimit memlock=-1）";
            return false;
        }
        std::fprintf(stderr, "[gemma4] PLE 表已 mlock %.0f MiB\n", (hi - lo) / 1048576.0);
    }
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

    for (size_t i = 0; i < lfs.size(); ++i)
        if (!P.install_lora(i, lfs[i], err)) return false;

    for (int sidx = 0; sidx < n_seq; ++sidx)
        for (int l = 0; l < kKvLayers; ++l) {
            const size_t rows = c.swa[l] ? c.ring : c.max_seq;
            const size_t n = rows * kKvHeads * P.L[l].hd;
            if (!P.dalloc(P.sq[sidx].kc[l], n, P.sbytes, err) || !P.dalloc(P.sq[sidx].vc[l], n, P.sbytes, err)) return false;
        }
    const size_t C = static_cast<size_t>(chunk);
    if (!P.dalloc(P.x, C * kHidden, P.sbytes, err) || !P.dalloc(P.xn, C * kHidden, P.sbytes, err) || !P.dalloc(P.o, C * kHidden, P.sbytes, err) ||
        !P.dalloc(P.q, C * kHeads * kHeadFull, P.sbytes, err) || !P.dalloc(P.att, C * kHeads * kHeadFull, P.sbytes, err) ||
        !P.dalloc(P.kt, C * kKvHeads * kHeadFull, P.sbytes, err) || !P.dalloc(P.vt, C * kKvHeads * kHeadFull, P.sbytes, err) ||
        !P.dalloc(P.g, C * kFF, P.sbytes, err) || !P.dalloc(P.u, C * kFF, P.sbytes, err) || !P.dalloc(P.ple_all, C * kPleRow, P.sbytes, err) ||
        !P.dalloc(P.ple_tmp, C * kPleRow, P.sbytes, err) || !P.dalloc(P.pg, C * kPle, P.sbytes, err) || !P.dalloc(P.lt, C * kMaxLoraRank, P.sbytes, err) ||
        !P.dalloc(P.lastx, static_cast<size_t>(kMaxSeqs) * kHidden, P.sbytes, err) ||
        !P.dalloc(P.logits, static_cast<size_t>(Impl::kLogitRows) * kVocab, P.sbytes, err) || !P.dalloc(P.ple_tok_d, C * kPleRow, P.sbytes, err) ||
        !P.dalloc(P.ids_d, C, P.sbytes, err) || !P.dalloc(P.pos_d, C, P.sbytes, err) || !P.dalloc(P.amax_d, static_cast<size_t>(Impl::kLogitRows), P.sbytes, err) ||
        !P.halloc(P.ple_tok_h, C * kPleRow, err) || !P.halloc(P.logits_h, static_cast<size_t>(n_seq) * kVocab, err))
        return false;
    return true;
}

namespace {
// 名稱只允許英數與 -_.，不可為空或 none（協定以空白、= 分隔欄位）
bool name_ok(const std::string& n) {
    if (n.empty() || n == "none" || n.size() > 64) return false;
    for (char ch : n)
        if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '_' && ch != '.') return false;
    return true;
}
}  // namespace

bool Model::reset(int seq, const std::string& lora, const std::string& cvec, float cscale, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    if (!P.seq_ok(seq, err)) return false;
    int a = -1;
    if (!lora.empty() && lora != "none") {
        a = P.find_lora(lora);
        if (a < 0) {
            err = "沒有名為 " + lora + " 的 LoRA";
            return false;
        }
    }
    int v = -1;
    if (!cvec.empty() && cvec != "none") {
        v = P.find_cvec(cvec);
        if (v < 0) {
            err = "沒有名為 " + cvec + " 的控制向量";
            return false;
        }
    }
    if (!std::isfinite(cscale)) {
        err = "控制向量倍率不是有限值";
        return false;
    }
    P.sq[seq].len = 0;
    P.sq[seq].lora = a;
    P.sq[seq].cvec = v;
    P.sq[seq].cscale = v < 0 ? 0.f : cscale;
    return true;
}

bool Model::set_cvec(int seq, const std::string& cvec, float cscale, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    if (!P.seq_ok(seq, err)) return false;
    int v = -1;
    if (!cvec.empty() && cvec != "none") {
        v = P.find_cvec(cvec);
        if (v < 0) {
            err = "沒有名為 " + cvec + " 的控制向量";
            return false;
        }
    }
    if (!std::isfinite(cscale)) {
        err = "控制向量倍率不是有限值";
        return false;
    }
    P.sq[seq].cvec = v;
    P.sq[seq].cscale = v < 0 ? 0.f : cscale;
    return true;
}

bool Model::lora_load(const LoraSpec& sp, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    if (!name_ok(sp.name)) {
        err = "LoRA 名稱只能用英數與 -_.，且不可為 none";
        return false;
    }
    if (P.find_lora(sp.name) >= 0) {
        err = "已有名為 " + sp.name + " 的 LoRA";
        return false;
    }
    size_t slot = P.ainfo.size();
    for (size_t i = 0; i < P.ainfo.size(); ++i)
        if (!P.ainfo[i].alive) {
            slot = i;
            break;
        }
    if (slot >= static_cast<size_t>(kMaxLoras)) {
        err = "LoRA 至多 " + std::to_string(kMaxLoras) + " 組";
        return false;
    }
    LoraFile lf;
    if (!open_lora(P.c, sp, lf, err)) return false;
    size_t free_b = 0, total_b = 0;
    if (!P.cuda_ok(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo", err)) return false;
    if (free_b < lf.bytes + (256ull << 20)) {
        err = fmt("GPU 可用 %.0f MiB，LoRA 需要約 %.0f MiB 加 256 MiB 餘裕", free_b / 1048576.0, lf.bytes / 1048576.0);
        return false;
    }
    if (!P.install_lora(slot, lf, err)) {
        if (slot < P.ainfo.size()) P.free_lora(slot);
        return false;
    }
    return true;
}

bool Model::lora_drop(const std::string& name, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    const int a = P.find_lora(name);
    if (a < 0) {
        err = "沒有名為 " + name + " 的 LoRA";
        return false;
    }
    for (int i = 0; i < P.c.n_seq; ++i)
        if (P.sq[i].lora == a) {
            err = "序列 " + std::to_string(i) + " 綁著 LoRA " + name + "，先 RESET 該序列";
            return false;
        }
    P.free_lora(static_cast<size_t>(a));
    return true;
}

bool Model::cvec_load(const std::string& name, const std::string& path, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    if (!name_ok(name)) {
        err = "控制向量名稱只能用英數與 -_.，且不可為 none";
        return false;
    }
    if (P.find_cvec(name) >= 0) {
        err = "已有名為 " + name + " 的控制向量";
        return false;
    }
    size_t slot = P.cv.size();
    for (size_t i = 0; i < P.cv.size(); ++i)
        if (!P.cv[i].alive) {
            slot = i;
            break;
        }
    if (slot >= static_cast<size_t>(kMaxCvecs)) {
        err = "控制向量至多 " + std::to_string(kMaxCvecs) + " 個";
        return false;
    }
    const size_t count = static_cast<size_t>(kLayers) * kHidden;
    std::vector<float> h(count + 1);
    FILE* fp = std::fopen(path.c_str(), "rb");
    if (!fp) {
        err = "無法開啟 " + path;
        return false;
    }
    const size_t got = std::fread(h.data(), 4, count + 1, fp);
    std::fclose(fp);
    if (got != count) {
        err = "控制向量檔要剛好 " + std::to_string(count * 4) + " bytes（[42][2560] f32）";
        return false;
    }
    Impl::Cvec c;
    c.name = name;
    for (int l = 0; l < kLayers; ++l)
        for (int d = 0; d < kHidden; ++d) {
            const float x = h[static_cast<size_t>(l) * kHidden + d];
            if (!std::isfinite(x)) {
                err = "控制向量含非有限值（第 " + std::to_string(l) + " 層）";
                return false;
            }
            if (x != 0.f) c.nz[l] = true;
        }
    if (!P.dalloc(c.d, count, P.cbytes, err)) return false;
    if (!P.cuda_ok(cudaMemcpy(c.d, h.data(), count * 4, cudaMemcpyHostToDevice), "cvec", err)) {
        P.dfree(c.d, count * 4, P.cbytes);
        return false;
    }
    c.alive = true;
    if (slot == P.cv.size()) P.cv.push_back(c);
    else P.cv[slot] = c;
    return true;
}

bool Model::cvec_drop(const std::string& name, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    const int v = P.find_cvec(name);
    if (v < 0) {
        err = "沒有名為 " + name + " 的控制向量";
        return false;
    }
    for (int i = 0; i < P.c.n_seq; ++i)
        if (P.sq[i].cvec == v) {
            err = "序列 " + std::to_string(i) + " 綁著控制向量 " + name + "，先 RESET 該序列或改綁";
            return false;
        }
    P.dfree(P.cv[v].d, static_cast<size_t>(kLayers) * kHidden * 4, P.cbytes);
    P.cv[v] = Impl::Cvec{};
    return true;
}

std::vector<std::string> Model::cvecs() const {
    std::vector<std::string> r;
    if (p_)
        for (const auto& c : p_->cv)
            if (c.alive) r.push_back(c.name);
    return r;
}

bool Model::truncate(int seq, int n, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    if (!P.seq_ok(seq, err)) return false;
    Impl::Seq& q = P.sq[seq];
    if (n < 0 || n > q.len) {
        err = "截斷長度超出目前序列";
        return false;
    }
    // 下一個位置 n 要看 [n-window+1, n-1]；環狀緩衝現在存的是 [len-ring, len-1]
    const int need_lo = std::max(0, n - kWindow + 1);
    if (n > 0 && q.len - P.c.ring > need_lo) {
        err = "滑動層環狀快取已覆蓋位置 " + std::to_string(need_lo) + "，最多回退 " + std::to_string(P.c.ring - kWindow + 1) + " 個 token；請 RESET 重算";
        return false;
    }
    q.len = n;
    return true;
}

int Model::length(int seq) const { return p_ && seq >= 0 && seq < p_->c.n_seq ? p_->sq[seq].len : 0; }
const Config& Model::cfg() const { return p_->c; }
const std::vector<LoraInfo>& Model::loras() const { return p_->ainfo; }
size_t Model::gpu_weight_bytes() const { return p_ ? p_->wbytes : 0; }
size_t Model::gpu_state_bytes() const { return p_ ? p_->sbytes : 0; }
size_t Model::gpu_lora_bytes() const { return p_ ? p_->lbytes : 0; }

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

bool Model::feed(int seq, const std::vector<int>& ids, int topk, const std::string& dump, const Probe* probe, Step& out, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    const Config& c = P.c;
    if (!P.seq_ok(seq, err) || !P.check_ids(ids, seq, err)) return false;
    Impl::Seq& sq = P.sq[seq];
    const int n = static_cast<int>(ids.size());
    const bool want = !dump.empty();
    std::vector<float> hid;
    std::vector<int> amax;
    if (want) {
        hid.assign(static_cast<size_t>(kDumpCount) * n * kHidden, 0.f);
        amax.assign(static_cast<size_t>(n), 0);
    }
    std::unique_ptr<Impl::Capture> cp;
    if (probe) {
        if (want || probe->path.empty() || (probe->resid.empty() && probe->attn.empty())) {
            err = "probe 要有路徑與至少一層，且不可與 dump 同時使用";
            return false;
        }
        cp = std::make_unique<Impl::Capture>();
        cp->n = n;
        bool seen_r[kLayers + 2] = {}, seen_a[kLayers] = {};
        for (int L : probe->resid) {
            if (L < -1 || L > kLayers || seen_r[L + 1]) {
                err = "probe resid 的層號要在 -1..42 且不重複";
                return false;
            }
            seen_r[L + 1] = true;
        }
        size_t off = 0;
        for (int L : probe->attn) {
            if (L < 0 || L >= kLayers || seen_a[L]) {
                err = "probe attn 的層號要在 0..41 且不重複";
                return false;
            }
            seen_a[L] = true;
            cp->attn_off.push_back(off);
            off += static_cast<size_t>(n) * kHeads * P.L[L].hd;
        }
        const size_t bytes = (probe->resid.size() * static_cast<size_t>(n) * kHidden + off) * 4;
        if (bytes > (4ull << 30)) {
            err = fmt("probe 要擷取 %.0f MiB，超過上限 %.0f MiB；減少層數或 token 數", bytes / 1048576.0, 4096.0);
            return false;
        }
        cp->resid = probe->resid;
        cp->attn = probe->attn;
        cp->resid_h.assign(probe->resid.size() * static_cast<size_t>(n) * kHidden, 0.f);
        cp->attn_h.assign(off, 0.f);
    }
    const auto t0 = std::chrono::steady_clock::now();
    int lastM = 0;
    for (int c0 = 0; c0 < n; c0 += c.chunk) {
        const int M = std::min(c.chunk, n - c0);
        const std::vector<Impl::Piece> pcs{{seq, 0, M, sq.len + c0}};
        if (!P.forward(ids.data() + c0, pcs, M, want, hid.data(), c0, n, amax.data(), cp.get(), err)) return false;
        lastM = M;
    }
    k::gemm_bf16w(P.xn + static_cast<size_t>(lastM - 1) * kHidden, P.tok.d, P.logits, 1, kVocab, kHidden, P.s);
    k::softcap(P.logits, kVocab, c.softcap, P.s);
    cudaMemcpyAsync(P.logits_h, P.logits, static_cast<size_t>(kVocab) * 4, cudaMemcpyDeviceToHost, P.s);
    if (!P.cuda_ok(cudaStreamSynchronize(P.s), "forward", err)) return false;
    const int pos0 = sq.len;
    sq.len += n;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out.seq = seq;
    out.length = sq.len;
    Impl::fill_step(P.logits_h, topk, out);
    if (want && (!write_bin(dump + ".hidden.f32", hid.data(), hid.size() * 4, err) || !write_bin(dump + ".argmax.i32", amax.data(), amax.size() * 4, err) ||
                 !write_bin(dump + ".logits.f32", P.logits_h, static_cast<size_t>(kVocab) * 4, err)))
        return false;
    if (cp) {
        // 版面：resid [層數][n][2560]；attn 依序串接，第 i 塊 [n][width]；logits 為最後一列（softcap 之後）
        std::string js = "{\"n\": " + std::to_string(n) + ", \"pos0\": " + std::to_string(pos0) + ", \"hidden\": " + std::to_string(kHidden) + ", \"resid\": [";
        for (size_t i = 0; i < cp->resid.size(); ++i) js += (i ? ", " : "") + std::to_string(cp->resid[i]);
        js += "], \"attn\": [";
        for (size_t i = 0; i < cp->attn.size(); ++i) {
            const int L = cp->attn[i];
            js += std::string(i ? ", " : "") + "{\"layer\": " + std::to_string(L) + ", \"width\": " + std::to_string(kHeads * P.L[L].hd) +
                  ", \"heads\": " + std::to_string(kHeads) + ", \"head_dim\": " + std::to_string(P.L[L].hd) + ", \"offset\": " + std::to_string(cp->attn_off[i]) + "}";
        }
        const Impl::Seq& q = P.sq[seq];
        char cs[32];
        std::snprintf(cs, sizeof cs, "%.9g", static_cast<double>(q.cscale));
        js += "], \"lora\": \"" + (q.lora < 0 ? std::string("none") : P.ainfo[q.lora].name) + "\", \"cvec\": \"" +
              (q.cvec < 0 ? std::string("none") : P.cv[q.cvec].name) + "\", \"cscale\": " + cs + "}\n";
        if (!write_bin(probe->path + ".resid.f32", cp->resid_h.data(), cp->resid_h.size() * 4, err) ||
            !write_bin(probe->path + ".attn.f32", cp->attn_h.data(), cp->attn_h.size() * 4, err) ||
            !write_bin(probe->path + ".logits.f32", P.logits_h, static_cast<size_t>(kVocab) * 4, err) || !write_bin(probe->path + ".json", js.data(), js.size(), err))
            return false;
    }
    return true;
}

bool Model::batch(const std::vector<std::pair<int, std::vector<int>>>& segs, int topk, std::vector<Step>& out, std::string& err) {
    if (!p_) {
        err = "模型未載入";
        return false;
    }
    Impl& P = *p_;
    const Config& c = P.c;
    if (segs.empty()) {
        err = "BATCH 沒有任何段";
        return false;
    }
    bool used[kMaxSeqs] = {};
    size_t left = 0;
    for (const auto& sg : segs) {
        if (!P.seq_ok(sg.first, err) || !P.check_ids(sg.second, sg.first, err)) return false;
        if (used[sg.first]) {
            err = "序列 " + std::to_string(sg.first) + " 在同一個 BATCH 出現兩次";
            return false;
        }
        used[sg.first] = true;
        left += sg.second.size();
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<size_t> done(segs.size(), 0);
    std::vector<int> rows;
    rows.reserve(static_cast<size_t>(c.chunk));
    while (left > 0) {
        std::vector<Impl::Piece> pcs;
        std::vector<std::pair<int, int>> fin;  // (段, 該段最後一列在本次前向的列號)
        rows.clear();
        int M = 0;
        for (size_t i = 0; i < segs.size() && M < c.chunk; ++i) {
            const std::vector<int>& ids = segs[i].second;
            const int take = static_cast<int>(std::min(ids.size() - done[i], static_cast<size_t>(c.chunk - M)));
            if (take <= 0) continue;
            pcs.push_back({segs[i].first, M, take, P.sq[segs[i].first].len + static_cast<int>(done[i])});
            rows.insert(rows.end(), ids.begin() + static_cast<long>(done[i]), ids.begin() + static_cast<long>(done[i]) + take);
            done[i] += static_cast<size_t>(take);
            M += take;
            left -= static_cast<size_t>(take);
            if (done[i] == ids.size()) fin.emplace_back(static_cast<int>(i), M - 1);
        }
        if (!P.forward(rows.data(), pcs, M, false, nullptr, 0, 0, nullptr, nullptr, err)) return false;
        if (fin.empty()) continue;
        // 本次結束的段：把最後一列收成連續的 F 列，一次算 logits
        const int F = static_cast<int>(fin.size());
        for (int j = 0; j < F; ++j)
            cudaMemcpyAsync(P.lastx + static_cast<size_t>(j) * kHidden, P.xn + static_cast<size_t>(fin[j].second) * kHidden, kHidden * 4, cudaMemcpyDeviceToDevice,
                            P.s);
        k::gemm_bf16w(P.lastx, P.tok.d, P.logits, F, kVocab, kHidden, P.s);
        k::softcap(P.logits, static_cast<size_t>(F) * kVocab, c.softcap, P.s);
        for (int j = 0; j < F; ++j)
            cudaMemcpyAsync(P.logits_h + static_cast<size_t>(fin[j].first) * kVocab, P.logits + static_cast<size_t>(j) * kVocab, static_cast<size_t>(kVocab) * 4,
                            cudaMemcpyDeviceToHost, P.s);
    }
    if (!P.cuda_ok(cudaStreamSynchronize(P.s), "forward", err)) return false;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    out.assign(segs.size(), Step{});
    for (size_t i = 0; i < segs.size(); ++i) {
        Impl::Seq& sq = P.sq[segs[i].first];
        sq.len += static_cast<int>(segs[i].second.size());
        out[i].seq = segs[i].first;
        out[i].length = sq.len;
        out[i].ms = ms;
        Impl::fill_step(P.logits_h + i * static_cast<size_t>(kVocab), topk, out[i]);
    }
    return true;
}

}  // namespace strata::gemma4
