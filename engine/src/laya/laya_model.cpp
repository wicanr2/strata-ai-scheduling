// Laya 決策模型的 CPU 推論，介面見 laya_model.hpp。
#include "laya_model.hpp"

#include "strata/artifact/gguf_reader.hpp"
#include "strata/kernels/cpu/dense.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace strata::laya {

namespace {

constexpr uint32_t kF32 = 0, kF16 = 1, kBF16 = 30;

struct Lin {
    cpu::WRef w;
    std::vector<float> b;
    int out = 0, in = 0;
    const float* bias() const { return b.empty() ? nullptr : b.data(); }
};

struct EncLayer {
    std::vector<float> attn_norm;  // 第 0 層為空（ModernBERT 的 attn_norm 是 Identity）
    Lin qkv, wo;
    std::vector<float> mlp_norm;
    Lin wi, wo2;
};

struct HeadLayer {
    Lin in_proj, out_proj, lin1, lin2;
    std::vector<float> n1w, n1b, n2w, n2b;
};

void dump(const std::string& prefix, const char* name, const float* p, size_t n) {
    if (prefix.empty()) return;
    const std::string path = prefix + "." + name;
    if (FILE* f = std::fopen(path.c_str(), "wb")) {
        std::fwrite(p, sizeof(float), n, f);
        std::fclose(f);
    }
}

}  // namespace

struct Model::Impl {
    std::unique_ptr<GgufFile> f;
    std::unique_ptr<cpu::ThreadPool> pool;
    Config c;
    const TensorInfo* emb = nullptr;
    std::vector<float> emb_norm, final_norm, type_emb;
    std::vector<EncLayer> enc;
    std::vector<HeadLayer> head;
    std::vector<float> sc_ln_w, sc_ln_b;
    Lin sc1, sc2, act1, act2;
    bool f32 = false;                                        // 矩陣轉成 FP32 私有副本
    std::vector<std::shared_ptr<std::vector<float>>> owned;  // 私有副本的儲存

    const TensorInfo& tensor(const std::string& name) {
        const TensorInfo* t = f->find(name);
        if (!t) throw std::runtime_error("missing tensor " + name);
        return *t;
    }

    std::vector<float> vec(const std::string& name, size_t want) {
        const TensorInfo& t = tensor(name);
        if (t.elements() != want) throw std::runtime_error(name + ": " + std::to_string(t.elements()) + " elements, expected " + std::to_string(want));
        std::vector<float> v(want);
        const uint8_t* d = f->tensor_data(t);
        for (size_t i = 0; i < want; ++i) {
            if (t.type == kF32) {
                std::memcpy(&v[i], d + 4 * i, 4);
            } else if (t.type == kBF16 || t.type == kF16) {
                uint16_t h;
                std::memcpy(&h, d + 2 * i, 2);
                v[i] = t.type == kBF16 ? cpu::bf16_to_f32(h) : cpu::f16_to_f32(h);
            } else {
                throw std::runtime_error(name + ": type " + t.type_name() + " not supported");
            }
        }
        return v;
    }

    // nn.Linear：weight 為 [out, in]（GGUF 形狀 [in, out]），保持在 mmap 裡
    Lin lin(const std::string& wname, const std::string& bname, int out, int in) {
        const TensorInfo& t = tensor(wname);
        if (t.shape.size() != 2 || static_cast<int>(t.shape[0]) != in || static_cast<int>(t.shape[1]) != out)
            throw std::runtime_error(wname + ": shape does not match [" + std::to_string(out) + ", " + std::to_string(in) + "]");
        if (t.type != kF32 && t.type != kBF16 && t.type != kF16) throw std::runtime_error(wname + ": type " + t.type_name() + " not supported (F32, BF16 or F16)");
        Lin l;
        l.w.p = f->tensor_data(t);
        l.w.type = t.type == kBF16 ? cpu::WType::BF16 : t.type == kF16 ? cpu::WType::F16 : cpu::WType::F32;
        if (f32 && t.type != kF32) {
            auto buf = std::make_shared<std::vector<float>>(static_cast<size_t>(out) * in);
            const uint16_t* src = reinterpret_cast<const uint16_t*>(l.w.p);
            for (size_t i = 0; i < buf->size(); ++i) (*buf)[i] = t.type == kBF16 ? cpu::bf16_to_f32(src[i]) : cpu::f16_to_f32(src[i]);
            owned.push_back(buf);
            l.w.p = buf->data();
            l.w.type = cpu::WType::F32;
        }
        l.w.ld = in;
        l.out = out;
        l.in = in;
        if (!bname.empty()) l.b = vec(bname, static_cast<size_t>(out));
        return l;
    }

    double num(const char* key) {
        const MetaValue* v = f->get(key);
        if (!v || !v->is_num()) throw std::runtime_error(std::string("missing metadata ") + key);
        return v->num();
    }

    std::string str(const char* key) {
        const MetaValue* v = f->get(key);
        return v && v->type == MetaType::STRING ? v->s : std::string();
    }

    void load_cfg() {
        const MetaValue* arch = f->get("general.architecture");
        if (!arch || arch->s != "laya") throw std::runtime_error("general.architecture is not laya");
        c.hidden = static_cast<int>(num("laya.encoder.hidden_size"));
        c.layers = static_cast<int>(num("laya.encoder.num_layers"));
        c.heads = static_cast<int>(num("laya.encoder.num_heads"));
        c.inter = static_cast<int>(num("laya.encoder.intermediate_size"));
        c.local_attention = static_cast<int>(num("laya.encoder.local_attention"));
        c.vocab = static_cast<int>(num("laya.encoder.vocab_size"));
        c.theta_global = static_cast<float>(num("laya.encoder.rope_theta_global"));
        c.theta_local = static_cast<float>(num("laya.encoder.rope_theta_local"));
        c.eps = static_cast<float>(num("laya.encoder.norm_eps"));
        c.pad = static_cast<int>(num("laya.token.pad"));
        c.cls = static_cast<int>(num("laya.token.cls"));
        c.sep = static_cast<int>(num("laya.token.sep"));
        c.mask = static_cast<int>(num("laya.token.mask"));
        c.head_layers = static_cast<int>(num("laya.head.num_layers"));
        c.head_heads = static_cast<int>(num("laya.head.num_heads"));
        c.head_ffn = static_cast<int>(num("laya.head.ffn_size"));
        c.actions = static_cast<int>(num("laya.head.num_actions"));
        c.max_len = static_cast<int>(num("laya.max_len"));
        c.head_max_len = static_cast<int>(num("laya.head_max_len"));
        const MetaValue* g = f->get("laya.encoder.layer_is_global");
        if (!g || g->type != MetaType::ARRAY || static_cast<int>(g->items.size()) != c.layers) throw std::runtime_error("laya.encoder.layer_is_global");
        for (const MetaValue& it : g->items) c.is_global.push_back(it.u != 0);
        if (const MetaValue* t = f->get("laya.temperature"); t && t->type == MetaType::ARRAY)
            for (const MetaValue& it : t->items) c.temperature.push_back(static_cast<float>(it.num()));
        c.temperature_by_options_json = str("laya.temperature_by_options_json");
        c.revision = str("laya.source.revision");
        c.code_revision = str("laya.source.code_revision");
        if (c.hidden % c.heads || c.hidden % c.head_heads || (c.hidden / c.heads) % 2) throw std::runtime_error("head size");
    }

    void load_weights() {
        const int d = c.hidden;
        emb = &tensor("encoder.embeddings.tok_embeddings.weight");
        if (emb->shape.size() != 2 || static_cast<int>(emb->shape[0]) != d || static_cast<int>(emb->shape[1]) != c.vocab)
            throw std::runtime_error("token embedding shape");
        if (emb->type != kBF16 && emb->type != kF16 && emb->type != kF32) throw std::runtime_error("token embedding type");
        emb_norm = vec("encoder.embeddings.norm.weight", d);
        final_norm = vec("encoder.final_norm.weight", d);
        for (int l = 0; l < c.layers; ++l) {
            const std::string p = "encoder.layers." + std::to_string(l) + ".";
            EncLayer e;
            if (l > 0) e.attn_norm = vec(p + "attn_norm.weight", d);
            e.qkv = lin(p + "attn.Wqkv.weight", "", 3 * d, d);
            e.wo = lin(p + "attn.Wo.weight", "", d, d);
            e.mlp_norm = vec(p + "mlp_norm.weight", d);
            e.wi = lin(p + "mlp.Wi.weight", "", 2 * c.inter, d);
            e.wo2 = lin(p + "mlp.Wo.weight", "", d, c.inter);
            enc.push_back(std::move(e));
        }
        type_emb = vec("type_emb.weight", static_cast<size_t>(3) * d);
        for (int j = 0; j < c.head_layers; ++j) {
            const std::string p = "head.layers." + std::to_string(j) + ".";
            HeadLayer h;
            h.in_proj = lin(p + "self_attn.in_proj_weight", p + "self_attn.in_proj_bias", 3 * d, d);
            h.out_proj = lin(p + "self_attn.out_proj.weight", p + "self_attn.out_proj.bias", d, d);
            h.lin1 = lin(p + "linear1.weight", p + "linear1.bias", c.head_ffn, d);
            h.lin2 = lin(p + "linear2.weight", p + "linear2.bias", d, c.head_ffn);
            h.n1w = vec(p + "norm1.weight", d);
            h.n1b = vec(p + "norm1.bias", d);
            h.n2w = vec(p + "norm2.weight", d);
            h.n2b = vec(p + "norm2.bias", d);
            head.push_back(std::move(h));
        }
        sc_ln_w = vec("scorer.0.weight", d);
        sc_ln_b = vec("scorer.0.bias", d);
        sc1 = lin("scorer.1.weight", "scorer.1.bias", d, d);
        sc2 = lin("scorer.3.weight", "scorer.3.bias", 1, d);
        act1 = lin("act_head.0.weight", "act_head.0.bias", 256, d + 4);
        act2 = lin("act_head.2.weight", "act_head.2.bias", c.actions, 256);
    }

    void embed(const std::vector<int>& ids, float* x) {
        const int d = c.hidden;
        const uint8_t* base = f->tensor_data(*emb);
        for (size_t i = 0; i < ids.size(); ++i) {
            float* r = x + i * d;
            if (emb->type == kBF16 || emb->type == kF16) {
                const uint16_t* row = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(ids[i]) * d;
                for (int k = 0; k < d; ++k) r[k] = emb->type == kBF16 ? cpu::bf16_to_f32(row[k]) : cpu::f16_to_f32(row[k]);
            } else {
                std::memcpy(r, reinterpret_cast<const float*>(base) + static_cast<size_t>(ids[i]) * d, sizeof(float) * d);
            }
        }
    }
};

Model::Model() : p_(std::make_unique<Impl>()) {}
Model::~Model() = default;
const Config& Model::cfg() const { return p_->c; }
int Model::threads() const { return p_->pool ? p_->pool->size() : 0; }
std::string Model::weight_type() const { return p_->enc.empty() ? std::string("?") : p_->tensor("encoder.layers.0.attn.Wqkv.weight").type_name(); }

bool Model::f32_weights() const { return p_->f32; }

bool Model::load(const std::string& path, int threads, std::string& err, bool f32_weights) {
    try {
        p_->f32 = f32_weights;
        p_->f = std::make_unique<GgufFile>(path);
        p_->load_cfg();
        p_->load_weights();
        p_->pool = std::make_unique<cpu::ThreadPool>(threads);
        return true;
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool Model::score(const std::vector<int>& ids, const std::vector<int>& markers, int qtype, Result& out, std::string& err, const std::string& dp) {
    std::vector<Result> r;
    if (!score_batch({Seq{ids, markers, qtype}}, r, err, dp)) return false;
    out = std::move(r[0]);
    return true;
}

bool Model::score_batch(const std::vector<Seq>& seqs, std::vector<Result>& outs, std::string& err, const std::string& dp) {
    Impl& m = *p_;
    const Config& c = m.c;
    cpu::ThreadPool& pool = *m.pool;
    const int n = static_cast<int>(seqs.size()), d = c.hidden;
    if (n == 0) {
        err = "empty batch";
        return false;
    }
    if (!dp.empty() && n != 1) {
        err = "dump needs a single sequence";
        return false;
    }
    // off[i]：第 i 條序列在 [ΣL, d] 的起始列；koff[i]：它的選項在打分矩陣的起始列
    std::vector<int> off(n + 1, 0), koff(n + 1, 0);
    for (int i = 0; i < n; ++i) {
        const Seq& s = seqs[i];
        const std::string who = n == 1 ? std::string() : "sequence " + std::to_string(i) + ": ";
        const int L = static_cast<int>(s.ids.size()), K = static_cast<int>(s.markers.size());
        if (L == 0 || L > c.max_len) {
            err = who + "sequence length " + std::to_string(L) + " (1.." + std::to_string(c.max_len) + ")";
            return false;
        }
        if (K < 2) {
            err = who + "need at least 2 option markers";
            return false;
        }
        if (s.qtype < 0 || s.qtype > 2) {
            err = who + "qtype must be 0, 1 or 2";
            return false;
        }
        for (int id : s.ids)
            if (id < 0 || id >= c.vocab) {
                err = who + "token id out of range: " + std::to_string(id);
                return false;
            }
        for (int p : s.markers)
            if (p < 0 || p >= L) {
                err = who + "marker position out of range: " + std::to_string(p);
                return false;
            }
        off[i + 1] = off[i] + L;
        koff[i + 1] = koff[i] + K;
    }

    const auto t0 = std::chrono::steady_clock::now();
    const int T = off[n], KT = koff[n];
    const size_t Td = static_cast<size_t>(T) * d;
    // 寫入 GEMM 輸出的緩衝對齊快取線（cpu::FVec），避免相鄰任務共用快取線
    cpu::FVec x(Td), h(Td), qkv(static_cast<size_t>(T) * 3 * d), att(Td);
    cpu::FVec up(static_cast<size_t>(T) * std::max(2 * c.inter, c.head_ffn)), g(static_cast<size_t>(T) * c.inter);
    auto rows = [&](float* base, int i, int width) { return base + static_cast<size_t>(off[i]) * width; };
    auto len = [&](int i) { return off[i + 1] - off[i]; };

    // ---- 編碼器
    for (int i = 0; i < n; ++i) m.embed(seqs[i].ids, rows(x.data(), i, d));
    cpu::layer_norm_rows(pool, x.data(), m.emb_norm.data(), nullptr, x.data(), T, d, c.eps);
    dump(dp, "emb", x.data(), Td);
    const int hd = d / c.heads;
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int l = 0; l < c.layers; ++l) {
        const EncLayer& e = m.enc[l];
        const float* hin = x.data();
        if (!e.attn_norm.empty()) {
            cpu::layer_norm_rows(pool, x.data(), e.attn_norm.data(), nullptr, h.data(), T, d, c.eps);
            hin = h.data();
        }
        cpu::gemm(pool, T, 3 * d, d, hin, d, e.qkv.w, nullptr, qkv.data(), 3 * d, false);
        const bool glob = c.is_global[l];
        const float theta = glob ? c.theta_global : c.theta_local;
        for (int i = 0; i < n; ++i) {
            float* q = rows(qkv.data(), i, 3 * d);
            cpu::rope_neox(pool, q, len(i), c.heads, hd, 3 * d, theta);
            cpu::rope_neox(pool, q + d, len(i), c.heads, hd, 3 * d, theta);
            cpu::attention_bidir(pool, q, q + d, q + 2 * d, rows(att.data(), i, d), len(i), c.heads, hd, 3 * d, 3 * d, d,
                                 glob ? -1 : c.local_attention / 2, nullptr, scale);
        }
        cpu::gemm(pool, T, d, d, att.data(), d, e.wo.w, nullptr, x.data(), d, true);
        cpu::layer_norm_rows(pool, x.data(), e.mlp_norm.data(), nullptr, h.data(), T, d, c.eps);
        cpu::gemm(pool, T, 2 * c.inter, d, h.data(), d, e.wi.w, nullptr, up.data(), 2 * c.inter, false);
        pool.parallel_for((T + 15) / 16, [&](int blk, int) {
            for (int r = blk * 16; r < std::min(T, blk * 16 + 16); ++r) {
                const float* u = up.data() + static_cast<size_t>(r) * 2 * c.inter;
                float* gr = g.data() + static_cast<size_t>(r) * c.inter;
                cpu::gelu_mul(u, u + c.inter, gr, c.inter);
            }
        });
        cpu::gemm(pool, T, d, c.inter, g.data(), c.inter, e.wo2.w, nullptr, x.data(), d, true);
        if (!dp.empty()) {
            char name[16];
            std::snprintf(name, sizeof name, "layer%02d", l);
            dump(dp, name, x.data(), Td);
        }
    }
    cpu::layer_norm_rows(pool, x.data(), m.final_norm.data(), nullptr, x.data(), T, d, c.eps);
    dump(dp, "last", x.data(), Td);

    // ---- 決策頭：x += type_emb[qtype]，再經 pre-norm 的 TransformerEncoderLayer（ReLU）
    for (int i = 0; i < n; ++i) {
        const float* te = m.type_emb.data() + static_cast<size_t>(seqs[i].qtype) * d;
        for (int r = off[i]; r < off[i + 1]; ++r)
            for (int k = 0; k < d; ++k) x[static_cast<size_t>(r) * d + k] += te[k];
    }
    const int hh = d / c.head_heads;
    const float hscale = 1.0f / std::sqrt(static_cast<float>(hh));
    for (int j = 0; j < c.head_layers; ++j) {
        const HeadLayer& hl = m.head[j];
        cpu::layer_norm_rows(pool, x.data(), hl.n1w.data(), hl.n1b.data(), h.data(), T, d, 1e-5f);
        cpu::gemm(pool, T, 3 * d, d, h.data(), d, hl.in_proj.w, hl.in_proj.bias(), qkv.data(), 3 * d, false);
        for (int i = 0; i < n; ++i) {
            float* q = rows(qkv.data(), i, 3 * d);
            cpu::attention_bidir(pool, q, q + d, q + 2 * d, rows(att.data(), i, d), len(i), c.head_heads, hh, 3 * d, 3 * d, d, -1, nullptr,
                                 hscale);
        }
        cpu::gemm(pool, T, d, d, att.data(), d, hl.out_proj.w, hl.out_proj.bias(), x.data(), d, true);
        cpu::layer_norm_rows(pool, x.data(), hl.n2w.data(), hl.n2b.data(), h.data(), T, d, 1e-5f);
        cpu::gemm(pool, T, c.head_ffn, d, h.data(), d, hl.lin1.w, hl.lin1.bias(), up.data(), c.head_ffn, false);
        for (size_t i = 0; i < static_cast<size_t>(T) * c.head_ffn; ++i) up[i] = std::max(0.0f, up[i]);
        cpu::gemm(pool, T, d, c.head_ffn, up.data(), c.head_ffn, hl.lin2.w, hl.lin2.bias(), x.data(), d, true);
        if (!dp.empty()) {
            char name[16];
            std::snprintf(name, sizeof name, "head%d", j);
            dump(dp, name, x.data(), Td);
        }
    }

    // ---- 選項打分：scorer = LayerNorm → Linear → GELU → Linear；所有序列的選項併成 KT 列
    std::vector<float> mv(static_cast<size_t>(KT) * d), s1(static_cast<size_t>(KT) * d);
    for (int i = 0; i < n; ++i)
        for (size_t k = 0; k < seqs[i].markers.size(); ++k)
            std::memcpy(mv.data() + static_cast<size_t>(koff[i] + k) * d, x.data() + static_cast<size_t>(off[i] + seqs[i].markers[k]) * d,
                        sizeof(float) * d);
    dump(dp, "marker", mv.data(), mv.size());
    cpu::layer_norm_rows(pool, mv.data(), m.sc_ln_w.data(), m.sc_ln_b.data(), s1.data(), KT, d, 1e-5f);
    std::vector<float> s2(static_cast<size_t>(KT) * d), logits(static_cast<size_t>(KT));
    cpu::gemm(pool, KT, d, d, s1.data(), d, m.sc1.w, m.sc1.bias(), s2.data(), d, false);
    for (float& v : s2) v = cpu::gelu_erf(v);
    cpu::gemm(pool, KT, 1, d, s2.data(), d, m.sc2.w, m.sc2.bias(), logits.data(), 1, false);

    // ---- act_head：[CLS] 向量＋選項分布摘要（top1、top1−top2、正規化熵、K/255）；n 條序列併成 n 列
    outs.assign(n, Result{});
    std::vector<float> feat(static_cast<size_t>(n) * (d + 4));
    for (int i = 0; i < n; ++i) {
        const int K = koff[i + 1] - koff[i];
        outs[i].logits.assign(logits.begin() + koff[i], logits.begin() + koff[i + 1]);
        const std::vector<float>& lg = outs[i].logits;
        std::vector<double> p(K);
        const float mx = *std::max_element(lg.begin(), lg.end());
        double sum = 0;
        for (int k = 0; k < K; ++k) sum += p[k] = std::exp(static_cast<double>(lg[k]) - mx);
        for (double& v : p) v /= sum;
        std::vector<double> sorted(p);
        std::sort(sorted.begin(), sorted.end(), std::greater<double>());
        double ent = 0;
        for (double v : p) ent -= v * std::log(std::max(v, 1e-9));
        const double kk = std::max(2, K);
        ent /= std::log(kk);
        float* f = feat.data() + static_cast<size_t>(i) * (d + 4);
        std::memcpy(f, x.data() + static_cast<size_t>(off[i]) * d, sizeof(float) * d);
        f[d] = static_cast<float>(sorted[0]);
        f[d + 1] = static_cast<float>(sorted[0] - sorted[1]);
        f[d + 2] = static_cast<float>(ent);
        f[d + 3] = static_cast<float>(kk / 255.0);
    }
    std::vector<float> a1(static_cast<size_t>(n) * 256), a2(static_cast<size_t>(n) * c.actions);
    cpu::gemm(pool, n, 256, d + 4, feat.data(), d + 4, m.act1.w, m.act1.bias(), a1.data(), 256, false);
    for (float& v : a1) v = cpu::gelu_erf(v);
    cpu::gemm(pool, n, c.actions, 256, a1.data(), 256, m.act2.w, m.act2.bias(), a2.data(), c.actions, false);
    dump(dp, "act_logits", a2.data(), a2.size());
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (int i = 0; i < n; ++i) {
        const float* a = a2.data() + static_cast<size_t>(i) * c.actions;
        const float amx = *std::max_element(a, a + c.actions);
        double asum = 0;
        outs[i].act_probs.assign(c.actions, 0.0f);
        for (int k = 0; k < c.actions; ++k) asum += std::exp(static_cast<double>(a[k]) - amx);
        for (int k = 0; k < c.actions; ++k) outs[i].act_probs[k] = static_cast<float>(std::exp(static_cast<double>(a[k]) - amx) / asum);
        outs[i].ms = ms;
    }
    return true;
}

}  // namespace strata::laya
