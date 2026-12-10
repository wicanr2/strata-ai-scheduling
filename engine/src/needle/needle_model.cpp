// Needle 3 的 CPU 前向。對照 cactus 7faf26b：needle/model/architecture.py（前向）、export.py（.cact 版面與張量順序）。
#include "needle_model.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#define NEEDLE_X86 1
#define NEEDLE_AVX2 __attribute__((target("avx2,fma")))
#endif

namespace strata::needle {

namespace {

constexpr uint32_t kTag = 0x05E12A84;                  // export.py TAG
constexpr size_t kHeaderBytes = 49 * 4, kRecBytes = 44;  // "<48If"、"<BBHIIIIQQII"
constexpr int kCondRank = 8;                            // architecture.py HADA_COND_RANK；cond8_avx2 依賴 8
static_assert(kCondRank == 8, "cond8_avx2 assumes rank 8");
enum : uint8_t { kFP16 = 1, kFP32 = 2, kCQ = 3, kRAW = 4 };

struct Rec {
    uint8_t dtype = 0, ndim = 0;
    uint32_t shape[4] = {0, 0, 0, 0};
    uint64_t offset = 0, nbytes = 0;
    uint32_t group = 0, bits = 0;
    int64_t numel() const {
        int64_t n = 1;
        for (int i = 0; i < ndim; ++i) n *= shape[i];
        return n;
    }
};

template <class T>
T rd(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

// ZCRMSNorm：(1 + scale) · x / sqrt(mean(x²) + eps)；scale 為 nullptr 時是 _rms_unit。x 與 y 可為同一塊。
// AVX2 版的部分和以 8 個 double 分道累加（float 平方在 double 裡是精確的），順序與逐項累加不同
#ifdef NEEDLE_X86
NEEDLE_AVX2 double sumsq_avx2(const float* x, int n) {
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256d lo = _mm256_cvtps_pd(_mm256_castps256_ps128(v)), hi = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
        a0 = _mm256_fmadd_pd(lo, lo, a0);
        a1 = _mm256_fmadd_pd(hi, hi, a1);
    }
    alignas(32) double t[4];
    _mm256_store_pd(t, _mm256_add_pd(a0, a1));
    double s = (t[0] + t[1]) + (t[2] + t[3]);
    for (; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
    return s;
}
#endif

bool use_avx2() {
#ifdef NEEDLE_X86
    static const bool v = strata::cpu::has_avx2_fma();
    return v;
#else
    return false;
#endif
}

void zc_rms(const float* x, const float* scale, float* y, int n, float eps = 1e-6f) {
    double s = 0;
#ifdef NEEDLE_X86
    if (use_avx2())
        s = sumsq_avx2(x, n);
    else
#endif
        for (int i = 0; i < n; ++i) s += static_cast<double>(x[i]) * x[i];
    const float inv = static_cast<float>(1.0 / std::sqrt(s / n + eps));
    for (int i = 0; i < n; ++i) y[i] = (scale ? 1.0f + scale[i] : 1.0f) * x[i] * inv;
}

void softmax_inplace(float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    double s = 0;
    for (int i = 0; i < n; ++i) {
        x[i] = std::exp(x[i] - mx);
        s += x[i];
    }
    const float inv = static_cast<float>(1.0 / s);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

// architecture.py _sinkhorn：對數域交替正規化列與行，最後取 exp。這裡在線性域做同一件事：E = exp(m − 列最大值)，
// 交替把列、行除以各自的和，與對數域減去 logsumexp 相同（每次正規化都把前一步的常數位移消掉），只需 n² 次 exp。
void sinkhorn(float* m, int n, int iters) {
    double e[16 * 16];
    if (n > 16) {
        std::fprintf(stderr, "sinkhorn: n %d > 16\n", n);
        std::abort();
    }
    for (int i = 0; i < n; ++i) {
        float mx = m[i * n];
        for (int j = 1; j < n; ++j) mx = std::max(mx, m[i * n + j]);
        for (int j = 0; j < n; ++j) e[i * n + j] = std::exp(static_cast<double>(m[i * n + j] - mx));
    }
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < n; ++i) {
            double s = 0;
            for (int j = 0; j < n; ++j) s += e[i * n + j];
            for (int j = 0; j < n; ++j) e[i * n + j] /= s;
        }
        for (int j = 0; j < n; ++j) {
            double s = 0;
            for (int i = 0; i < n; ++i) s += e[i * n + j];
            for (int i = 0; i < n; ++i) e[i * n + j] /= s;
        }
    }
    for (int k = 0; k < n * n; ++k) m[k] = static_cast<float>(e[k]);
}

#ifdef NEEDLE_X86
// mHC 的 lane 混合：st[i][k] = Σ_j M[i][j]·old[j][k] + hp[i]·(x[k] − u[k])，hd[k] = Σ_i st[i][k] / nl；j、i 由小到大，乘加用 FMA
NEEDLE_AVX2 void lane_mix_avx2(const float* M, const float* old, const float* hp, const float* x, const float* u, float* st, float* hd, int nl, int d) {
    const __m256 inv = _mm256_set1_ps(1.0f / static_cast<float>(nl));
    for (int k = 0; k < d; k += 8) {
        const __m256 diff = _mm256_sub_ps(_mm256_loadu_ps(x + k), _mm256_loadu_ps(u + k));
        __m256 sum = _mm256_setzero_ps();
        for (int i = 0; i < nl; ++i) {
            __m256 acc = _mm256_setzero_ps();
            for (int j = 0; j < nl; ++j) acc = _mm256_fmadd_ps(_mm256_set1_ps(M[i * nl + j]), _mm256_loadu_ps(old + static_cast<size_t>(j) * d + k), acc);
            const __m256 v = _mm256_fmadd_ps(_mm256_set1_ps(hp[i]), diff, acc);
            _mm256_storeu_ps(st + static_cast<size_t>(i) * d + k, v);
            sum = _mm256_add_ps(sum, v);
        }
        _mm256_storeu_ps(hd + k, _mm256_mul_ps(sum, inv));
    }
}

// Hadamard MLP 的 rank-8 條件 logits：cl[r] = Σ_k h[k] · cv[k][r]，k 分 4 道累加
NEEDLE_AVX2 void cond8_avx2(const float* h, const float* cv, int d, float* cl) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    int k = 0;
    for (; k + 4 <= d; k += 4) {
        a0 = _mm256_fmadd_ps(_mm256_set1_ps(h[k]), _mm256_loadu_ps(cv + static_cast<size_t>(k) * 8), a0);
        a1 = _mm256_fmadd_ps(_mm256_set1_ps(h[k + 1]), _mm256_loadu_ps(cv + static_cast<size_t>(k + 1) * 8), a1);
        a2 = _mm256_fmadd_ps(_mm256_set1_ps(h[k + 2]), _mm256_loadu_ps(cv + static_cast<size_t>(k + 2) * 8), a2);
        a3 = _mm256_fmadd_ps(_mm256_set1_ps(h[k + 3]), _mm256_loadu_ps(cv + static_cast<size_t>(k + 3) * 8), a3);
    }
    for (; k < d; ++k) a0 = _mm256_fmadd_ps(_mm256_set1_ps(h[k]), _mm256_loadu_ps(cv + static_cast<size_t>(k) * 8), a0);
    _mm256_storeu_ps(cl, _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3)));
}

// ba = bb = 32 的 AVX2 版：t 的一列、out 的一列各以 4 個暫存器累加，加總順序與純量版相同（j、i 由小到大），乘加改用 FMA
NEEDLE_AVX2 void kron32_avx2(const float* z, const float* a, const float* b, float* out) {
    alignas(32) float t[32 * 32];
    for (int i = 0; i < 32; ++i) {
        __m256 t0 = _mm256_setzero_ps(), t1 = _mm256_setzero_ps(), t2 = _mm256_setzero_ps(), t3 = _mm256_setzero_ps();
        for (int j = 0; j < 32; ++j) {
            const __m256 zij = _mm256_set1_ps(z[i * 32 + j]);
            const float* br = b + j * 32;
            t0 = _mm256_fmadd_ps(zij, _mm256_loadu_ps(br), t0);
            t1 = _mm256_fmadd_ps(zij, _mm256_loadu_ps(br + 8), t1);
            t2 = _mm256_fmadd_ps(zij, _mm256_loadu_ps(br + 16), t2);
            t3 = _mm256_fmadd_ps(zij, _mm256_loadu_ps(br + 24), t3);
        }
        _mm256_store_ps(t + i * 32, t0);
        _mm256_store_ps(t + i * 32 + 8, t1);
        _mm256_store_ps(t + i * 32 + 16, t2);
        _mm256_store_ps(t + i * 32 + 24, t3);
    }
    for (int k = 0; k < 32; ++k) {
        __m256 o0 = _mm256_setzero_ps(), o1 = _mm256_setzero_ps(), o2 = _mm256_setzero_ps(), o3 = _mm256_setzero_ps();
        for (int i = 0; i < 32; ++i) {
            const __m256 aik = _mm256_set1_ps(a[i * 32 + k]);
            const float* tr = t + i * 32;
            o0 = _mm256_fmadd_ps(aik, _mm256_load_ps(tr), o0);
            o1 = _mm256_fmadd_ps(aik, _mm256_load_ps(tr + 8), o1);
            o2 = _mm256_fmadd_ps(aik, _mm256_load_ps(tr + 16), o2);
            o3 = _mm256_fmadd_ps(aik, _mm256_load_ps(tr + 24), o3);
        }
        _mm256_storeu_ps(out + k * 32, o0);
        _mm256_storeu_ps(out + k * 32 + 8, o1);
        _mm256_storeu_ps(out + k * 32 + 16, o2);
        _mm256_storeu_ps(out + k * 32 + 24, o3);
    }
}
#endif

// architecture.py _kron_apply：z 視為 (ba, bb)，out[k][l] = Σ_ij z[i][j] · a[i][k] · b[j][l]
void kron_apply(const float* z, const float* a, const float* b, int ba, int bb, float* out) {
#ifdef NEEDLE_X86
    if (ba == 32 && bb == 32 && use_avx2()) {
        kron32_avx2(z, a, b, out);
        return;
    }
#endif
    thread_local std::vector<float> t;
    t.assign(static_cast<size_t>(ba) * bb, 0.0f);
    for (int i = 0; i < ba; ++i)
        for (int j = 0; j < bb; ++j) {
            const float zij = z[i * bb + j];
            const float* br = b + static_cast<size_t>(j) * bb;
            float* tr = t.data() + static_cast<size_t>(i) * bb;
            for (int l = 0; l < bb; ++l) tr[l] += zij * br[l];
        }
    std::fill(out, out + static_cast<size_t>(ba) * bb, 0.0f);
    for (int i = 0; i < ba; ++i) {
        const float* tr = t.data() + static_cast<size_t>(i) * bb;
        for (int k = 0; k < ba; ++k) {
            const float aik = a[i * ba + k];
            float* orow = out + static_cast<size_t>(k) * bb;
            for (int l = 0; l < bb; ++l) orow[l] += aik * tr[l];
        }
    }
}

int bit_length(uint32_t v) { return v ? 32 - __builtin_clz(v) : 0; }

bool write_f32(const std::string& path, const float* p, size_t n, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
        err = "dump: cannot open " + path;
        return false;
    }
    const bool ok = std::fwrite(p, sizeof(float), n, f) == n;
    std::fclose(f);
    if (!ok) err = "dump: short write " + path;
    return ok;
}

}  // namespace

struct Model::Layer {
    std::vector<float> norm_in, q_taps, k_taps, v_taps, q_norm, k_norm, post_norm, pre_hada;
    std::vector<float> d1, d2, b2, d3, d4, w1a, w1b, w2a, w2b, w3a, w3b, cond_v, cond_u;
    float gate = 0;  // sigmoid(attn_gate)
    int ba = 0, bb = 0;
    cpu::WRef q, k, v, g, o;
};

struct Model::Site {
    cpu::WRef tables, key, value;
    std::vector<float> taps;
};

struct Model::Session {
    std::vector<int> tokens;
    std::vector<std::vector<float>> qpre, kpre, vpre;  // 每層：投影後、卷積前，逐位置
    std::vector<std::vector<float>> kc, vc;            // 每層：注意力用的 k（卷積、norm、RoPE 後）與 v（卷積後）
    std::vector<std::vector<float>> evpre;             // 每個 Engram 站：value_proj 的輸出（卷積前）
    std::vector<float> cells;                          // 探針頭的輸入，逐位置 (L+1, d)：嵌入 ×√d、各層之後的 lane 平均
};

struct Model::Part {
    Session* s = nullptr;
    int seq = 0, T0 = 0, Tn = 0, r0 = 0, topk = 1;
};

struct Model::Rows {
    std::vector<Part> parts;
    int T = 0;               // 總列數
    std::vector<int> part;   // 每一列所屬的段
    std::vector<int> pos;    // 每一列在自己序列裡的位置
    std::vector<int> tok;    // 每一列的 token
    std::vector<int> ones;   // 長度 1 的段的列號
    bool single() const { return parts.size() == 1; }
};

Model::Model() = default;

Model::~Model() {
    if (map_) munmap(map_, map_len_);
}

int Model::threads() const { return pool_ ? pool_->size() : 0; }

bool Model::load(const std::string& path, int threads, std::string& err, int seqs) {
    if (seqs < 1 || seqs > 256) {
        err = "seqs must be in 1..256";
        return false;
    }
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) {
        err = "open " + path + ": " + std::strerror(errno);
        return false;
    }
    struct stat st {};
    if (fstat(fd, &st) != 0) {
        err = "stat " + path + ": " + std::strerror(errno);
        ::close(fd);
        return false;
    }
    map_len_ = static_cast<size_t>(st.st_size);
    void* m = mmap(nullptr, map_len_, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) {
        err = "mmap " + path + ": " + std::strerror(errno);
        return false;
    }
    map_ = m;
    const uint8_t* base = static_cast<const uint8_t*>(map_);
    if (map_len_ < kHeaderBytes) {
        err = "file too small for a .cact header";
        return false;
    }
    uint32_t h[48];
    for (int i = 0; i < 48; ++i) h[i] = rd<uint32_t>(base + 4 * i);
    if (h[0] != kTag) {
        err = "not a Needle 3 .cact (tag mismatch)";
        return false;
    }
    Config& c = cfg_;
    const uint32_t ntens = h[1], cb_len = h[2];
    c.kv_window = static_cast<int>(h[3]);
    c.kv_bits = static_cast<int>(h[4]);
    c.vocab = static_cast<int>(h[5]);
    c.out_vocab = h[6] ? static_cast<int>(h[6]) : c.vocab;
    c.d = static_cast<int>(h[7]);
    c.heads = static_cast<int>(h[8]);
    c.kv_heads = static_cast<int>(h[9]);
    c.layers = static_cast<int>(h[10]);
    c.qk = static_cast<int>(h[11]);
    c.vd = static_cast<int>(h[12]);
    c.max_seq = static_cast<int>(h[13]);
    c.hada_n = static_cast<int>(h[14]);
    c.lanes = static_cast<int>(h[15]);
    c.window = static_cast<int>(h[16]);
    c.global_mask = h[17] | (static_cast<uint64_t>(h[18]) << 32);
    c.taps = static_cast<int>(h[19]);
    c.slots = static_cast<int>(h[20]);
    c.sub_dim = static_cast<int>(h[21]);
    c.tables = static_cast<int>(h[22]);
    c.eg_taps = static_cast<int>(h[23]);
    c.eg_dilation = static_cast<int>(h[24]);
    c.seed_heads = static_cast<int>(h[25]);
    const uint32_t n_orders = h[26], n_sites = h[31];
    if (n_orders > 4 || n_sites > 16 || cb_len != 28 || c.layers <= 0 || c.layers > 64 || c.kv_heads <= 0 || c.heads % c.kv_heads != 0 ||
        c.lanes <= 0 || c.hada_n < c.d || (c.hada_n & (c.hada_n - 1)) != 0) {
        err = "unsupported .cact geometry";
        return false;
    }
    for (uint32_t i = 0; i < n_orders; ++i) c.orders.push_back(static_cast<int>(h[27 + i]));
    for (uint32_t i = 0; i < n_sites; ++i) c.sites.push_back(static_cast<int>(h[32 + i]));
    c.rope_theta = rd<float>(base + 48 * 4);
    if (!c.sites.empty() && (c.orders.empty() || c.tables % static_cast<int>(c.orders.size()) != 0)) {
        err = "engram tables not divisible by orders";
        return false;
    }
    // 碼本：cb2[4] | cb3[8] | cb4[16]（已除以 sqrt(group)）
    const float* cb = reinterpret_cast<const float*>(base + kHeaderBytes);
    cb_[2].assign(cb, cb + 4);
    cb_[3].assign(cb + 4, cb + 12);
    cb_[4].assign(cb + 12, cb + 28);
    const size_t dir = kHeaderBytes + static_cast<size_t>(cb_len) * 4;
    if (dir + static_cast<size_t>(ntens) * kRecBytes > map_len_) {
        err = "directory past end of file";
        return false;
    }
    std::vector<Rec> recs(ntens);
    for (uint32_t i = 0; i < ntens; ++i) {
        const uint8_t* p = base + dir + static_cast<size_t>(i) * kRecBytes;
        Rec& r = recs[i];
        r.dtype = p[0];
        r.ndim = p[1];
        for (int k = 0; k < 4; ++k) r.shape[k] = rd<uint32_t>(p + 4 + 4 * k);
        r.offset = rd<uint64_t>(p + 20);
        r.nbytes = rd<uint64_t>(p + 28);
        r.group = rd<uint32_t>(p + 36);
        r.bits = rd<uint32_t>(p + 40);
        if (r.ndim > 4 || r.offset + r.nbytes > map_len_) {
            err = "tensor " + std::to_string(i) + " out of bounds";
            return false;
        }
    }
    c.tensors = static_cast<int>(ntens);

    size_t ti = 0;
    auto take = [&](uint8_t dt, std::initializer_list<int64_t> shape, const std::string& what) -> const Rec* {
        if (ti >= recs.size()) {
            err = "tensor list ends before " + what;
            return nullptr;
        }
        const Rec& r = recs[ti++];
        bool ok = r.dtype == dt && r.ndim == shape.size();
        size_t k = 0;
        for (int64_t s : shape) ok = ok && r.shape[k++] == static_cast<uint32_t>(s);
        if (!ok) {
            char buf[160];
            std::snprintf(buf, sizeof buf, ": tensor %zu has dtype %u shape (%u,%u,%u,%u)", ti - 1, r.dtype, r.shape[0], r.shape[1], r.shape[2], r.shape[3]);
            err = what + buf;
            return nullptr;
        }
        return &r;
    };
    auto f16 = [&](const Rec* r, std::vector<float>& out) {
        out.resize(static_cast<size_t>(r->numel()));
        const uint8_t* p = base + r->offset;
        for (size_t i = 0; i < out.size(); ++i) out[i] = cpu::f16_to_f32(rd<uint16_t>(p + 2 * i));
    };
    auto cq = [&](const Rec* r, cpu::WRef& w, const std::string& what) -> bool {
        const int bits = static_cast<int>(r->bits), group = static_cast<int>(r->group);
        if (bits < 2 || bits > 4 || group <= 0 || (group & (group - 1)) != 0 || (c.group && group != c.group)) {
            err = what + ": unsupported CQ bits/group " + std::to_string(bits) + "/" + std::to_string(group);
            return false;
        }
        c.group = group;
        const int64_t rows = r->shape[0], cols = r->shape[1], kp = (cols + group - 1) / group * group;
        const int64_t rb = kp * bits / 8, packed = rows * rb, norms = rows * (kp / group) * 2;
        if (static_cast<int64_t>(r->nbytes) != packed + norms) {
            err = what + ": CQ blob size mismatch";
            return false;
        }
        w.p = base + r->offset;
        w.type = cpu::WType::CQ;
        w.ld = rb;
        w.norms = reinterpret_cast<const uint16_t*>(base + r->offset + packed);
        w.codebook = cb_[bits].data();
        w.bits = bits;
        w.group = group;
        ++c.cq_count[bits];
        return true;
    };
#define NEED(x)          \
    do {                 \
        if (!(x)) return false; \
    } while (0)

    const int d = c.d, n = c.hada_n, L = c.layers, nl = c.lanes;
    const int Cq = c.heads * c.qk, Ck = c.kv_heads * c.qk, Cv = c.kv_heads * c.vd, Co = c.heads * c.vd;
    const int ba = 1 << (bit_length(static_cast<uint32_t>(n - 1)) / 2), bb = n / ba;  // architecture.py _hada_blocks
    const Rec* r = nullptr;
    NEED(r = take(kCQ, {c.vocab, d}, "embedding"));
    NEED(cq(r, embed_, "embedding"));
    layers_.resize(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        Layer& y = layers_[static_cast<size_t>(l)];
        const std::string p = "layer" + std::to_string(l) + ".";
        y.ba = ba;
        y.bb = bb;
        NEED(r = take(kFP16, {d}, p + "norm_in"));
        f16(r, y.norm_in);
        NEED(r = take(kCQ, {Cq, d}, p + "q_proj"));
        NEED(cq(r, y.q, p + "q_proj"));
        NEED(r = take(kCQ, {Ck, d}, p + "k_proj"));
        NEED(cq(r, y.k, p + "k_proj"));
        NEED(r = take(kCQ, {Cv, d}, p + "v_proj"));
        NEED(cq(r, y.v, p + "v_proj"));
        if (c.taps) {
            NEED(r = take(kFP16, {c.taps, Cq}, p + "q_taps"));
            f16(r, y.q_taps);
            NEED(r = take(kFP16, {c.taps, Ck}, p + "k_taps"));
            f16(r, y.k_taps);
            NEED(r = take(kFP16, {c.taps, Cv}, p + "v_taps"));
            f16(r, y.v_taps);
        }
        NEED(r = take(kFP16, {c.qk}, p + "q_norm"));
        f16(r, y.q_norm);
        NEED(r = take(kFP16, {c.qk}, p + "k_norm"));
        f16(r, y.k_norm);
        NEED(r = take(kCQ, {Co, d}, p + "gate_proj"));
        NEED(cq(r, y.g, p + "gate_proj"));
        NEED(r = take(kCQ, {d, Co}, p + "out_proj"));
        NEED(cq(r, y.o, p + "out_proj"));
        NEED(r = take(kFP16, {d}, p + "post_norm"));
        f16(r, y.post_norm);
        std::vector<float> gate;
        NEED(r = take(kFP16, {1}, p + "attn_gate"));
        f16(r, gate);
        y.gate = sigmoid(gate[0]);
        NEED(r = take(kFP16, {d}, p + "pre_hada"));
        f16(r, y.pre_hada);
        for (auto* v : {&y.d1, &y.d2, &y.b2, &y.d3, &y.d4}) {
            NEED(r = take(kFP16, {n}, p + "hada diag"));
            f16(r, *v);
        }
        for (int s = 0; s < 3; ++s) {
            NEED(r = take(kFP16, {ba, ba}, p + "hada wa"));
            f16(r, s == 0 ? y.w1a : s == 1 ? y.w2a : y.w3a);
            NEED(r = take(kFP16, {bb, bb}, p + "hada wb"));
            f16(r, s == 0 ? y.w1b : s == 1 ? y.w2b : y.w3b);
        }
        NEED(r = take(kFP16, {d, kCondRank}, p + "cond_v"));
        f16(r, y.cond_v);
        NEED(r = take(kFP16, {kCondRank, n}, p + "cond_u"));
        f16(r, y.cond_u);
    }
    NEED(r = take(kFP16, {L}, "mhc_a_pre"));
    f16(r, a_pre_);
    NEED(r = take(kFP16, {L}, "mhc_a_post"));
    f16(r, a_post_);
    NEED(r = take(kFP16, {L}, "mhc_a_res"));
    f16(r, a_res_);
    NEED(r = take(kFP16, {L, nl}, "mhc_b_pre"));
    f16(r, b_pre_);
    NEED(r = take(kFP16, {L, nl}, "mhc_b_post"));
    f16(r, b_post_);
    NEED(r = take(kFP16, {L, nl, nl}, "mhc_b_res"));
    f16(r, b_res_);
    NEED(r = take(kCQ, {L * nl, nl * d}, "mhc_phi_pre"));
    NEED(cq(r, phi_pre_, "mhc_phi_pre"));
    NEED(r = take(kCQ, {L * nl, nl * d}, "mhc_phi_post"));
    NEED(cq(r, phi_post_, "mhc_phi_post"));
    NEED(r = take(kCQ, {L * nl * nl, nl * d}, "mhc_phi_res"));
    NEED(cq(r, phi_res_, "mhc_phi_res"));
    for (auto* pv : {&p1_, &p2_}) {
        NEED(r = take(kFP32, {n}, "hada permutation"));
        pv->resize(static_cast<size_t>(n));
        std::vector<char> seen(static_cast<size_t>(n), 0);
        for (int i = 0; i < n; ++i) {
            const float v = rd<float>(base + r->offset + 4 * static_cast<size_t>(i));
            const int k = static_cast<int>(v);
            if (static_cast<float>(k) != v || k < 0 || k >= n || seen[static_cast<size_t>(k)]) {
                err = "hada permutation is not a permutation";
                return false;
            }
            seen[static_cast<size_t>(k)] = 1;
            (*pv)[static_cast<size_t>(i)] = k;
        }
    }
    const int Ke = c.tables * c.sub_dim;
    sites_.resize(c.sites.size());
    site_of_layer_.assign(static_cast<size_t>(L), -1);
    for (size_t s = 0; s < c.sites.size(); ++s) {
        const std::string p = "engram" + std::to_string(s) + ".";
        if (c.sites[s] < 0 || c.sites[s] >= L) {
            err = p + "site out of range";
            return false;
        }
        site_of_layer_[static_cast<size_t>(c.sites[s])] = static_cast<int>(s);
        NEED(r = take(kCQ, {static_cast<int64_t>(c.tables) * c.slots, c.sub_dim}, p + "tables"));
        NEED(cq(r, sites_[s].tables, p + "tables"));
        NEED(r = take(kCQ, {d, Ke}, p + "key_proj"));
        NEED(cq(r, sites_[s].key, p + "key_proj"));
        NEED(r = take(kCQ, {d, Ke}, p + "value_proj"));
        NEED(cq(r, sites_[s].value, p + "value_proj"));
        NEED(r = take(kFP16, {c.eg_taps, d}, p + "taps"));
        f16(r, sites_[s].taps);
    }
    NEED(r = take(kFP16, {d}, "final_norm"));
    f16(r, final_norm_);
    // 探針頭（export.py PROBE HEADS）：heads.manifest 之後每個頭六個張量，router 另多 calibration。
    // 只載入信心頭（代碼 2），解量化成 float32；其他頭跳過。
    auto dequant = [&](const Rec* r, const std::string& what, std::vector<float>& out) -> bool {
        cpu::WRef w;
        if (!cq(r, w, what)) return false;
        const int64_t rows = r->shape[0], cols = r->shape[1];
        out.resize(static_cast<size_t>(rows * cols));
        for (int64_t i = 0; i < rows; ++i) cpu::cq_dequant_row(w, i, static_cast<int>(cols), out.data() + i * cols);
        return true;
    };
    auto load_probe = [&](Probe& h, const std::string& p) -> bool {
        const int L1 = L + 1;
        if (ti + 6 > recs.size() || recs[ti].dtype != kCQ || recs[ti].ndim != 2 || recs[ti].shape[0] % L1 != 0) {
            err = p + "probes: expected CQ ((L+1)*k, d)";
            return false;
        }
        h.k = static_cast<int>(recs[ti].shape[0]) / L1;
        const Rec* r;
        NEED(r = take(kCQ, {static_cast<int64_t>(L1) * h.k, d}, p + "probes"));
        NEED(dequant(r, p + "probes", h.probes));
        NEED(r = take(kFP16, {L1, h.k}, p + "gain"));
        f16(r, h.gain);
        h.q = static_cast<int>(recs[ti].shape[0]);
        NEED(r = take(kCQ, {h.q, d}, p + "query"));
        NEED(dequant(r, p + "query", h.query));
        NEED(r = take(kFP16, {h.q, L1, h.k}, p + "row_bias"));
        f16(r, h.row_bias);
        h.out = static_cast<int>(recs[ti].shape[0]);
        NEED(r = take(kCQ, {h.out, static_cast<int64_t>(h.q) * d}, p + "proj"));
        NEED(dequant(r, p + "proj", h.proj));
        NEED(r = take(kFP16, {h.out}, p + "bias"));
        f16(r, h.bias);
        if (h.out < 1) {
            err = p + "proj has no rows";
            return false;
        }
        return true;
    };
    if (ti + 1 < recs.size() && recs[ti].dtype == kFP16) {
        std::vector<float> codes;
        f16(&recs[ti++], codes);
        for (float code : codes) {
            const int k = static_cast<int>(code);
            if (k == 2) {
                NEED(load_probe(conf_, "confidence_head."));
                c.has_confidence = true;
                c.conf_probes = conf_.k;
                c.conf_queries = conf_.q;
            } else {
                ti += k == 3 ? 7 : 6;
            }
        }
    }
    if (ti + 1 != recs.size() || recs[ti].dtype != kRAW) {
        err = "expected the RAW tokenizer as the last tensor (at " + std::to_string(ti) + " of " + std::to_string(recs.size()) + ")";
        return false;
    }
    tok_ = base + recs[ti].offset;
    tok_len_ = static_cast<size_t>(recs[ti].nbytes);
#undef NEED

    s_.clear();
    for (int i = 0; i < seqs; ++i) {
        auto s = std::make_unique<Session>();
        s->qpre.resize(static_cast<size_t>(L));
        s->kpre.resize(static_cast<size_t>(L));
        s->vpre.resize(static_cast<size_t>(L));
        s->kc.resize(static_cast<size_t>(L));
        s->vc.resize(static_cast<size_t>(L));
        s->evpre.resize(sites_.size());
        s_.push_back(std::move(s));
    }
    pool_ = std::make_unique<cpu::ThreadPool>(threads);
    return true;
}

int Model::length(int seq) const {
    return seq >= 0 && seq < seqs() ? static_cast<int>(s_[static_cast<size_t>(seq)]->tokens.size()) : 0;
}

bool Model::reset(int seq, std::string& err) { return truncate(seq, 0, err); }

bool Model::truncate(int seq, int n, std::string& err) {
    if (seq < 0 || seq >= seqs()) {
        err = "seq out of range";
        return false;
    }
    if (n < 0 || n > length(seq)) {
        err = "truncate length out of range";
        return false;
    }
    const Config& c = cfg_;
    Session& S = *s_[static_cast<size_t>(seq)];
    const size_t N = static_cast<size_t>(n);
    S.tokens.resize(N);
    for (int l = 0; l < c.layers; ++l) {
        S.qpre[l].resize(N * c.heads * c.qk);
        S.kpre[l].resize(N * c.kv_heads * c.qk);
        S.vpre[l].resize(N * c.kv_heads * c.vd);
        S.kc[l].resize(N * c.kv_heads * c.qk);
        S.vc[l].resize(N * c.kv_heads * c.vd);
    }
    for (auto& e : S.evpre) e.resize(N * c.d);
    S.cells.resize(N * static_cast<size_t>(c.layers + 1) * c.d);
    return true;
}

namespace {
double g_stage[Model::kStages];
const char* const g_stage_names[Model::kStages] = {"engram", "embed", "mhc_norm", "mhc_gemm", "mhc_mix", "attention", "hada", "mhc_post", "head", "topk"};
std::chrono::steady_clock::time_point g_tick;
void stage_mark(int i) {
    if (!cpu::profile().on) return;
    const auto now = std::chrono::steady_clock::now();
    g_stage[i] += std::chrono::duration<double, std::milli>(now - g_tick).count();
    g_tick = now;
}
}  // namespace

double* Model::stage_ms() { return g_stage; }
const char* const* Model::stage_names() { return g_stage_names; }

void Model::hada_mlp(int l, const float* h, float* out) const {
    const Layer& y = layers_[static_cast<size_t>(l)];
    const int d = cfg_.d, n = cfg_.hada_n;
    float cl[kCondRank];
#ifdef NEEDLE_X86
    if (use_avx2())
        cond8_avx2(h, y.cond_v.data(), d, cl);
    else
#endif
    {
        for (int r = 0; r < kCondRank; ++r) cl[r] = 0.0f;
        for (int k = 0; k < d; ++k) {
            const float* cv = y.cond_v.data() + static_cast<size_t>(k) * kCondRank;
            for (int r = 0; r < kCondRank; ++r) cl[r] += h[k] * cv[r];
        }
    }
    softmax_inplace(cl, kCondRank);
    thread_local std::vector<float> z, t, cond;
    z.assign(static_cast<size_t>(n), 0.0f);
    t.resize(static_cast<size_t>(n));
    cond.assign(static_cast<size_t>(n), 0.0f);
    for (int r = 0; r < kCondRank; ++r) {
        const float* cu = y.cond_u.data() + static_cast<size_t>(r) * n;
        for (int k = 0; k < n; ++k) cond[k] += cl[r] * cu[k];
    }
    for (int k = 0; k < n; ++k) cond[k] += 1.0f;
    for (int k = 0; k < d; ++k) z[k] = y.d1[k] * h[k];
    kron_apply(z.data(), y.w1a.data(), y.w1b.data(), y.ba, y.bb, t.data());
    for (int k = 0; k < n; ++k) z[k] = t[p1_[k]];
    for (int k = 0; k < n; ++k) z[k] = y.d2[k] * cond[k] * z[k] + y.b2[k];
    cpu::silu(z.data(), z.data(), n);
    kron_apply(z.data(), y.w2a.data(), y.w2b.data(), y.ba, y.bb, t.data());
    for (int k = 0; k < n; ++k) z[k] = t[p2_[k]];
    for (int k = 0; k < n; ++k) z[k] *= y.d3[k];
    kron_apply(z.data(), y.w3a.data(), y.w3b.data(), y.ba, y.bb, t.data());
    for (int k = 0; k < d; ++k) out[k] = y.d4[k] * t[k];
}

void Model::mm(const Rows& R, int K, const float* A, int64_t lda, const cpu::GemmOut* outs, int n_outs) {
    cpu::ThreadPool& pool = *pool_;
    auto call = [&](int M, const float* a, const cpu::GemmOut* o) {
        if (n_outs == 1)
            cpu::gemm(pool, M, o[0].N, K, a, lda, o[0].W, o[0].bias, o[0].C, o[0].ldc, false);
        else
            cpu::gemm_multi(pool, M, K, a, lda, o, n_outs);
    };
    if (R.single()) {
        call(R.T, A, outs);
        return;
    }
    std::vector<cpu::GemmOut> shifted(static_cast<size_t>(n_outs));
    for (const Part& p : R.parts) {
        if (p.Tn == 1) continue;
        for (int i = 0; i < n_outs; ++i) {
            shifted[static_cast<size_t>(i)] = outs[i];
            shifted[static_cast<size_t>(i)].C = outs[i].C + static_cast<size_t>(p.r0) * outs[i].ldc;
        }
        call(p.Tn, A + static_cast<size_t>(p.r0) * lda, shifted.data());
    }
    if (!R.ones.empty()) cpu::gemm_multi_rows1(pool, static_cast<int>(R.ones.size()), R.ones.data(), K, A, lda, outs, n_outs);
}

void Model::mm_last(int nparts, int K, const float* A, int64_t lda, const cpu::GemmOut& out) {
    if (nparts == 1) {
        cpu::gemm(*pool_, 1, out.N, K, A, lda, out.W, out.bias, out.C, out.ldc, false);
        return;
    }
    std::vector<int> rows(static_cast<size_t>(nparts));
    std::iota(rows.begin(), rows.end(), 0);
    cpu::gemm_multi_rows1(*pool_, nparts, rows.data(), K, A, lda, &out, 1);
}

void Model::attention(int l, const Rows& R, const std::vector<float>& h, std::vector<float>& out) {
    const Config& c = cfg_;
    const Layer& y = layers_[static_cast<size_t>(l)];
    cpu::ThreadPool& pool = *pool_;
    const int d = c.d, Cq = c.heads * c.qk, Ck = c.kv_heads * c.qk, Cv = c.kv_heads * c.vd, Co = c.heads * c.vd;
    const int Tn = R.T;
    const size_t T = static_cast<size_t>(Tn);
    std::vector<float> qp(T * Cq), kp(T * Ck), vp(T * Cv), g(T * Co);
    const cpu::GemmOut qkvg[4] = {{y.q, Cq, nullptr, qp.data(), Cq}, {y.k, Ck, nullptr, kp.data(), Ck}, {y.v, Cv, nullptr, vp.data(), Cv}, {y.g, Co, nullptr, g.data(), Co}};
    mm(R, d, h.data(), d, qkvg, 4);
    for (const Part& p : R.parts) {
        Session& S = *p.s;
        const size_t a = static_cast<size_t>(p.r0), b = a + static_cast<size_t>(p.Tn);
        S.qpre[l].insert(S.qpre[l].end(), qp.begin() + a * Cq, qp.begin() + b * Cq);
        S.kpre[l].insert(S.kpre[l].end(), kp.begin() + a * Ck, kp.begin() + b * Ck);
        S.vpre[l].insert(S.vpre[l].end(), vp.begin() + a * Cv, vp.begin() + b * Cv);
    }
    // 3 抽頭因果卷積：z[t] = Σ_j taps[j] · pre[t - j]（t - j < 0 的項為 0），pre 是該列自己序列第 l 層的歷史
    auto conv_l = [&](std::vector<std::vector<float>> Session::*field, const std::vector<float>& taps, int C, std::vector<float>& dst) {
        dst.assign(T * C, 0.0f);
        pool.parallel_for(Tn, [&](int t, int) {
            const int pos = R.pos[static_cast<size_t>(t)];
            const std::vector<float>& H = ((*R.parts[static_cast<size_t>(R.part[static_cast<size_t>(t)])].s).*field)[static_cast<size_t>(l)];
            float* o = dst.data() + static_cast<size_t>(t) * C;
            if (!c.taps) {
                std::memcpy(o, H.data() + static_cast<size_t>(pos) * C, sizeof(float) * C);
                return;
            }
            for (int j = 0; j < c.taps; ++j) {
                if (pos - j < 0) continue;
                const float* src = H.data() + static_cast<size_t>(pos - j) * C;
                const float* tp = taps.data() + static_cast<size_t>(j) * C;
                for (int i = 0; i < C; ++i) o[i] += tp[i] * src[i];
            }
        });
    };
    std::vector<float> q, k, v;
    conv_l(&Session::qpre, y.q_taps, Cq, q);
    conv_l(&Session::kpre, y.k_taps, Ck, k);
    conv_l(&Session::vpre, y.v_taps, Cv, v);
    pool.parallel_for(Tn, [&](int t, int) {
        for (int hh = 0; hh < c.heads; ++hh) {
            float* p = q.data() + static_cast<size_t>(t) * Cq + static_cast<size_t>(hh) * c.qk;
            zc_rms(p, y.q_norm.data(), p, c.qk);
        }
        for (int hh = 0; hh < c.kv_heads; ++hh) {
            float* p = k.data() + static_cast<size_t>(t) * Ck + static_cast<size_t>(hh) * c.qk;
            zc_rms(p, y.k_norm.data(), p, c.qk);
        }
    });
    if (R.single()) {
        cpu::rope_neox(pool, q.data(), Tn, c.heads, c.qk, Cq, c.rope_theta, R.parts[0].T0);
        cpu::rope_neox(pool, k.data(), Tn, c.kv_heads, c.qk, Ck, c.rope_theta, R.parts[0].T0);
    } else {
        cpu::rope_neox_pos(pool, q.data(), Tn, c.heads, c.qk, Cq, c.rope_theta, R.pos.data());
        cpu::rope_neox_pos(pool, k.data(), Tn, c.kv_heads, c.qk, Ck, c.rope_theta, R.pos.data());
    }
    std::vector<float> att(T * Co);
    const bool global = (c.global_mask >> l) & 1;
    for (const Part& p : R.parts) {
        Session& S = *p.s;
        const size_t a = static_cast<size_t>(p.r0), b = a + static_cast<size_t>(p.Tn);
        S.kc[l].insert(S.kc[l].end(), k.begin() + a * Ck, k.begin() + b * Ck);
        S.vc[l].insert(S.vc[l].end(), v.begin() + a * Cv, v.begin() + b * Cv);
        cpu::attention_causal(pool, q.data() + a * Cq, Cq, S.kc[l].data(), Ck, S.vc[l].data(), Cv, att.data() + a * Co, Co, p.Tn, p.T0, c.heads,
                              c.kv_heads, c.qk, c.vd, global ? 0 : c.window, 1.0f / std::sqrt(static_cast<float>(c.qk)));
    }
    cpu::sigmoid_mul(g.data(), att.data(), static_cast<int>(att.size()));
    out.resize(T * d);
    const cpu::GemmOut o{y.o, d, nullptr, out.data(), d};
    mm(R, Co, att.data(), Co, &o, 1);
}

void Model::block(int l, const Rows& R, std::vector<float>& x, const std::vector<std::vector<float>>& ek, const std::vector<std::vector<float>>& ev) {
    const Config& c = cfg_;
    const Layer& y = layers_[static_cast<size_t>(l)];
    cpu::ThreadPool& pool = *pool_;
    const int d = c.d, Tn = R.T;
    const int s = site_of_layer_[static_cast<size_t>(l)];
    if (s >= 0) {
        // Engram：alpha = sigmoid(rms_unit(x) · rms_unit(k) / sqrt(d))，x += alpha · v
        const float sd = std::sqrt(static_cast<float>(d));
        pool.parallel_for(Tn, [&](int t, int) {
            thread_local std::vector<float> a, b;
            a.resize(static_cast<size_t>(d));
            b.resize(static_cast<size_t>(d));
            float* xt = x.data() + static_cast<size_t>(t) * d;
            zc_rms(xt, nullptr, a.data(), d);
            zc_rms(ek[s].data() + static_cast<size_t>(t) * d, nullptr, b.data(), d);
            double dot = 0;
            for (int i = 0; i < d; ++i) dot += static_cast<double>(a[i]) * b[i];
            const float alpha = sigmoid(static_cast<float>(dot) / sd);
            const float* e = ev[s].data() + static_cast<size_t>(t) * d;
            for (int i = 0; i < d; ++i) xt[i] += alpha * e[i];
        });
    }
    const size_t T = static_cast<size_t>(Tn);
    std::vector<float> hbuf(T * d), a;
    pool.parallel_for(Tn, [&](int t, int) { zc_rms(x.data() + static_cast<size_t>(t) * d, y.norm_in.data(), hbuf.data() + static_cast<size_t>(t) * d, d); });
    attention(l, R, hbuf, a);
    stage_mark(5);
    pool.parallel_for(Tn, [&](int t, int) {
        float* at = a.data() + static_cast<size_t>(t) * d;
        float* xt = x.data() + static_cast<size_t>(t) * d;
        zc_rms(at, y.post_norm.data(), at, d);
        for (int i = 0; i < d; ++i) xt[i] += y.gate * at[i];
        float* ht = hbuf.data() + static_cast<size_t>(t) * d;
        zc_rms(xt, y.pre_hada.data(), ht, d);
        thread_local std::vector<float> m;
        m.resize(static_cast<size_t>(d));
        hada_mlp(l, ht, m.data());
        for (int i = 0; i < d; ++i) xt[i] += m[i];
    });
    stage_mark(6);
}

namespace {
// segs 合法才填 R：序列在範圍內且不重複、ids 非空且在詞表內、不超過 max_seq
bool plan_rows(const std::vector<Seg>& segs, int nseq, const Config& c, std::vector<int> lengths, std::string& err) {
    std::vector<char> used(static_cast<size_t>(nseq), 0);
    for (const Seg& g : segs) {
        if (g.seq < 0 || g.seq >= nseq) {
            err = "seq out of range: " + std::to_string(g.seq);
            return false;
        }
        if (used[static_cast<size_t>(g.seq)]) {
            err = "seq " + std::to_string(g.seq) + " appears twice";
            return false;
        }
        used[static_cast<size_t>(g.seq)] = 1;
        if (g.ids.empty()) {
            err = "no token ids";
            return false;
        }
        for (int id : g.ids)
            if (id < 0 || id >= c.vocab) {
                err = "token id out of range: " + std::to_string(id);
                return false;
            }
        if (lengths[static_cast<size_t>(g.seq)] + static_cast<int>(g.ids.size()) > c.max_seq) {
            err = "sequence would exceed max_seq " + std::to_string(c.max_seq);
            return false;
        }
        if (g.topk < 1) {
            err = "top must be >= 1";
            return false;
        }
    }
    return true;
}
}  // namespace

bool Model::feed(int seq, const std::vector<int>& ids, int topk, const std::string& dump, Step& out, std::string& err) {
    std::vector<Seg> segs(1);
    segs[0].seq = seq;
    segs[0].ids = ids;
    segs[0].topk = topk;
    std::vector<int> lengths(static_cast<size_t>(seqs()));
    for (int i = 0; i < seqs(); ++i) lengths[static_cast<size_t>(i)] = length(i);
    if (!plan_rows(segs, seqs(), cfg_, lengths, err)) return false;
    Rows R;
    Part p;
    p.s = s_[static_cast<size_t>(seq)].get();
    p.seq = seq;
    p.T0 = length(seq);
    p.Tn = static_cast<int>(ids.size());
    p.topk = topk;
    R.parts.push_back(p);
    R.T = p.Tn;
    for (int t = 0; t < p.Tn; ++t) {
        R.part.push_back(0);
        R.pos.push_back(p.T0 + t);
        R.tok.push_back(ids[static_cast<size_t>(t)]);
    }
    if (p.Tn == 1) R.ones.push_back(0);
    std::vector<Step> st;
    if (!forward(R, dump, st, err)) return false;
    out = st[0];
    return true;
}

bool Model::batch(const std::vector<Seg>& segs, std::vector<Step>& out, std::string& err) {
    if (segs.empty()) {
        err = "empty batch";
        return false;
    }
    std::vector<int> lengths(static_cast<size_t>(seqs()));
    for (int i = 0; i < seqs(); ++i) lengths[static_cast<size_t>(i)] = length(i);
    if (!plan_rows(segs, seqs(), cfg_, lengths, err)) return false;
    Rows R;
    for (size_t i = 0; i < segs.size(); ++i) {
        const Seg& g = segs[i];
        Part p;
        p.s = s_[static_cast<size_t>(g.seq)].get();
        p.seq = g.seq;
        p.T0 = length(g.seq);
        p.Tn = static_cast<int>(g.ids.size());
        p.r0 = R.T;
        p.topk = g.topk;
        for (int t = 0; t < p.Tn; ++t) {
            R.part.push_back(static_cast<int>(i));
            R.pos.push_back(p.T0 + t);
            R.tok.push_back(g.ids[static_cast<size_t>(t)]);
        }
        if (p.Tn == 1) R.ones.push_back(p.r0);
        R.T += p.Tn;
        R.parts.push_back(p);
    }
    return forward(R, "", out, err);
}

bool Model::forward(const Rows& R, const std::string& dump, std::vector<Step>& out, std::string& err) {
    const auto t_start = std::chrono::steady_clock::now();
    g_tick = t_start;
    const Config& c = cfg_;
    const bool want_dump = !dump.empty();
    if (want_dump && !R.single()) {
        err = "dump needs a single sequence";
        return false;
    }
    for (const Part& p : R.parts)
        p.s->tokens.insert(p.s->tokens.end(), R.tok.begin() + p.r0, R.tok.begin() + p.r0 + p.Tn);
    cpu::ThreadPool& pool = *pool_;
    const int d = c.d, nl = c.lanes, nC = nl * d, L = c.layers;
    const int Tn = R.T;
    const size_t T = static_cast<size_t>(Tn);

    // 1. Engram（architecture.py engram_indices、Engram、_engram_kv）：每站的 k 與卷積後的 v，只依 token
    const int ns = static_cast<int>(sites_.size());
    std::vector<std::vector<float>> ek(static_cast<size_t>(ns)), ev(static_cast<size_t>(ns));
    if (ns) {
        const int Ke = c.tables * c.sub_dim, eheads = c.tables / static_cast<int>(c.orders.size());
        const int stride = c.seed_heads ? c.seed_heads : eheads;
        std::vector<int64_t> row(T * c.tables);
        for (int t = 0; t < Tn; ++t) {
            const int pos = R.pos[static_cast<size_t>(t)];
            const std::vector<int>& toks = R.parts[static_cast<size_t>(R.part[static_cast<size_t>(t)])].s->tokens;
            int col = 0;
            for (size_t oi = 0; oi < c.orders.size(); ++oi) {
                const int order = c.orders[oi];
                for (int hh = 0; hh < eheads; ++hh, ++col) {
                    uint32_t acc = 0x9E3779B9u * static_cast<uint32_t>(static_cast<int>(oi) * stride + hh + 1);
                    for (int j = 0; j < order; ++j) {
                        const uint32_t u = pos - j >= 0 ? static_cast<uint32_t>(toks[static_cast<size_t>(pos - j)]) : 0u;
                        acc = (acc ^ u) * 0x01000193u;
                    }
                    acc ^= acc >> 15;
                    row[static_cast<size_t>(t) * c.tables + col] =
                        pos >= order - 1 ? static_cast<int64_t>(col) * c.slots + acc % static_cast<uint32_t>(c.slots) : -1;
                }
            }
        }
        std::vector<float> e(T * Ke), vp(T * d);
        for (int s = 0; s < ns; ++s) {
            const Site& site = sites_[static_cast<size_t>(s)];
            pool.parallel_for(Tn, [&](int t, int) {
                for (int col = 0; col < c.tables; ++col) {
                    float* dst = e.data() + static_cast<size_t>(t) * Ke + static_cast<size_t>(col) * c.sub_dim;
                    const int64_t rr = row[static_cast<size_t>(t) * c.tables + col];
                    if (rr < 0)
                        std::fill(dst, dst + c.sub_dim, 0.0f);
                    else
                        cpu::cq_dequant_row(site.tables, rr, c.sub_dim, dst);
                }
            });
            ek[s].resize(T * d);
            const cpu::GemmOut kv[2] = {{site.key, d, nullptr, ek[s].data(), d}, {site.value, d, nullptr, vp.data(), d}};
            mm(R, Ke, e.data(), Ke, kv, 2);
            for (const Part& p : R.parts) {
                std::vector<float>& hist = p.s->evpre[static_cast<size_t>(s)];
                hist.insert(hist.end(), vp.begin() + static_cast<size_t>(p.r0) * d, vp.begin() + static_cast<size_t>(p.r0 + p.Tn) * d);
            }
            ev[s].assign(T * d, 0.0f);
            pool.parallel_for(Tn, [&](int t, int) {
                const int pos = R.pos[static_cast<size_t>(t)];
                const std::vector<float>& hist = R.parts[static_cast<size_t>(R.part[static_cast<size_t>(t)])].s->evpre[static_cast<size_t>(s)];
                float* o = ev[s].data() + static_cast<size_t>(t) * d;
                for (int j = 0; j < c.eg_taps; ++j) {
                    const int p = pos - j * c.eg_dilation;
                    if (p < 0) continue;
                    const float* src = hist.data() + static_cast<size_t>(p) * d;
                    const float* tp = site.taps.data() + static_cast<size_t>(j) * d;
                    for (int i = 0; i < d; ++i) o[i] += tp[i] * src[i];
                }
            });
        }
    }

    stage_mark(0);
    // 2. 嵌入 ×√d，複製到每條 lane；cells 逐列指向自己序列的位置
    std::vector<float> S(T * nC);
    const size_t cstride = static_cast<size_t>(L + 1) * d;  // 每個位置的 cells
    for (const Part& p : R.parts) p.s->cells.resize(static_cast<size_t>(p.T0 + p.Tn) * cstride);
    std::vector<float*> cellp(T);
    for (int t = 0; t < Tn; ++t)
        cellp[static_cast<size_t>(t)] = R.parts[static_cast<size_t>(R.part[static_cast<size_t>(t)])].s->cells.data() +
                                        static_cast<size_t>(R.pos[static_cast<size_t>(t)]) * cstride;
    const float escale = static_cast<float>(std::sqrt(static_cast<double>(d)));
    pool.parallel_for(Tn, [&](int t, int) {
        float* s0 = S.data() + static_cast<size_t>(t) * nC;
        cpu::cq_dequant_row(embed_, R.tok[static_cast<size_t>(t)], d, s0);
        for (int i = 0; i < d; ++i) s0[i] *= escale;
        for (int k = 1; k < nl; ++k) std::memcpy(s0 + static_cast<size_t>(k) * d, s0, sizeof(float) * d);
        std::memcpy(cellp[static_cast<size_t>(t)], s0, sizeof(float) * d);
    });

    stage_mark(1);
    // 3. 各層（architecture.py _ScanBody.advance）
    std::vector<float> nx(T * nC), hp(T * nl), hq(T * nl), hr(T * nl * nl), hpre(T * nl), hpost(T * nl), hres(T * nl * nl), u(T * d), x;
    for (int l = 0; l < L; ++l) {
        pool.parallel_for(Tn, [&](int t, int) { zc_rms(S.data() + static_cast<size_t>(t) * nC, nullptr, nx.data() + static_cast<size_t>(t) * nC, nC); });
        stage_mark(2);
        const cpu::GemmOut phi[3] = {{cpu::cq_rows(phi_pre_, static_cast<int64_t>(l) * nl), nl, nullptr, hp.data(), nl},
                                     {cpu::cq_rows(phi_post_, static_cast<int64_t>(l) * nl), nl, nullptr, hq.data(), nl},
                                     {cpu::cq_rows(phi_res_, static_cast<int64_t>(l) * nl * nl), nl * nl, nullptr, hr.data(), nl * nl}};
        mm(R, nC, nx.data(), nC, phi, 3);
        stage_mark(3);
        const int lane = l % nl;
        pool.parallel_for(Tn, [&](int t, int) {
            const size_t tn = static_cast<size_t>(t) * nl, tnn = static_cast<size_t>(t) * nl * nl;
            for (int i = 0; i < nl; ++i) {
                const float pre_off = i == lane ? 4.0f : -4.0f, post_off = i == lane ? 0.0f : -4.0f;  // 8·lane − 4、−4·(1 − lane)
                hpre[tn + i] = sigmoid(a_pre_[l] * hp[tn + i] + b_pre_[static_cast<size_t>(l) * nl + i] + pre_off);
                hpost[tn + i] = 2.0f * sigmoid(a_post_[l] * hq[tn + i] + b_post_[static_cast<size_t>(l) * nl + i] + post_off);
            }
            float* M = hres.data() + tnn;
            for (int k = 0; k < nl * nl; ++k) M[k] = a_res_[l] * hr[tnn + k] + b_res_[static_cast<size_t>(l) * nl * nl + k];
            sinkhorn(M, nl, 20);
            float* ut = u.data() + static_cast<size_t>(t) * d;
            std::fill(ut, ut + d, 0.0f);
            for (int i = 0; i < nl; ++i) {
                const float w = hpre[tn + i];
                const float* si = S.data() + static_cast<size_t>(t) * nC + static_cast<size_t>(i) * d;
                for (int k = 0; k < d; ++k) ut[k] += w * si[k];
            }
        });
        x = u;
        stage_mark(4);
        block(l, R, x, ek, ev);
        pool.parallel_for(Tn, [&](int t, int) {
            float* st = S.data() + static_cast<size_t>(t) * nC;
            thread_local std::vector<float> old;
            old.assign(st, st + nC);
            const float* M = hres.data() + static_cast<size_t>(t) * nl * nl;
            const float* xt = x.data() + static_cast<size_t>(t) * d;
            const float* ut = u.data() + static_cast<size_t>(t) * d;
            float* hd = cellp[static_cast<size_t>(t)] + static_cast<size_t>(l + 1) * d;
#ifdef NEEDLE_X86
            if (use_avx2() && d % 8 == 0) {
                lane_mix_avx2(M, old.data(), hpost.data() + static_cast<size_t>(t) * nl, xt, ut, st, hd, nl, d);
                return;
            }
#endif
            for (int i = 0; i < nl; ++i) {
                float* dst = st + static_cast<size_t>(i) * d;
                const float hpi = hpost[static_cast<size_t>(t) * nl + i];
                for (int k = 0; k < d; ++k) {
                    float acc = 0.0f;
                    for (int j = 0; j < nl; ++j) acc += M[i * nl + j] * old[static_cast<size_t>(j) * d + k];
                    dst[k] = acc + hpi * (xt[k] - ut[k]);
                }
            }
            for (int k = 0; k < d; ++k) {
                float sum = 0.0f;
                for (int i = 0; i < nl; ++i) sum += st[static_cast<size_t>(i) * d + k];
                hd[k] = sum / static_cast<float>(nl);
            }
        });
        stage_mark(7);
    }

    // 4. lane 平均、final norm、綁定詞嵌入的輸出頭。dump 時算這一段的每一列，否則每段只算最後一列
    const int np = static_cast<int>(R.parts.size()), V = c.out_vocab;
    const int nrows = want_dump ? Tn : np;
    std::vector<float> xf(static_cast<size_t>(nrows) * d), logits(static_cast<size_t>(nrows) * V);
    for (int r = 0; r < nrows; ++r) {
        const int src = want_dump ? r : R.parts[static_cast<size_t>(r)].r0 + R.parts[static_cast<size_t>(r)].Tn - 1;
        const float* st = S.data() + static_cast<size_t>(src) * nC;
        float* o = xf.data() + static_cast<size_t>(r) * d;
        for (int k = 0; k < d; ++k) {
            float sum = 0.0f;
            for (int i = 0; i < nl; ++i) sum += st[static_cast<size_t>(i) * d + k];
            o[k] = sum / static_cast<float>(nl);
        }
        zc_rms(o, final_norm_.data(), o, d);
    }
    if (want_dump)
        cpu::gemm(pool, nrows, V, d, xf.data(), d, embed_, nullptr, logits.data(), V, false);
    else
        mm_last(np, d, xf.data(), d, cpu::GemmOut{embed_, V, nullptr, logits.data(), V});
    stage_mark(8);
    out.assign(static_cast<size_t>(np), Step{});
    std::vector<int> idx(static_cast<size_t>(V));
    for (int pi = 0; pi < np; ++pi) {
        const Part& p = R.parts[static_cast<size_t>(pi)];
        const float* last = logits.data() + static_cast<size_t>(want_dump ? nrows - 1 : pi) * V;
        std::iota(idx.begin(), idx.end(), 0);
        const int K = std::max(1, std::min(p.topk, V));
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(), [&](int a, int b) { return last[a] > last[b] || (last[a] == last[b] && a < b); });
        Step& o = out[static_cast<size_t>(pi)];
        {
            float mx = last[0];
            for (int i = 1; i < V; ++i) mx = std::max(mx, last[i]);
            double s = 0;
            for (int i = 0; i < V; ++i) s += std::exp(static_cast<double>(last[i] - mx));
            o.lse = mx + static_cast<float>(std::log(s));
        }
        o.seq = p.seq;
        for (int i = 0; i < K; ++i) o.top.emplace_back(idx[static_cast<size_t>(i)], last[idx[static_cast<size_t>(i)]]);
        o.length = static_cast<int>(p.s->tokens.size());
    }
    stage_mark(9);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    for (Step& o : out) o.ms = ms;
    if (want_dump) {
        const Part& p = R.parts[0];
        const float* cells = p.s->cells.data() + static_cast<size_t>(p.T0) * cstride;
        if (!write_f32(dump + ".logits.f32", logits.data(), logits.size(), err)) return false;
        std::vector<float> hid(static_cast<size_t>(L + 1) * T * d);  // (L+1, Tn, d)
        for (int l = 0; l <= L; ++l)
            for (size_t t = 0; t < T; ++t)
                std::memcpy(hid.data() + (static_cast<size_t>(l) * T + t) * d, cells + t * cstride + static_cast<size_t>(l) * d, sizeof(float) * d);
        if (!write_f32(dump + ".hidden.f32", hid.data(), hid.size(), err)) return false;
        std::vector<float> eg;
        for (int s = 0; s < ns; ++s) {
            eg.insert(eg.end(), ek[s].begin(), ek[s].end());
            eg.insert(eg.end(), ev[s].begin(), ev[s].end());
        }
        if (!write_f32(dump + ".engram.f32", eg.data(), eg.size(), err)) return false;
    }
    return true;
}

bool Model::confidence(int seq, float& logit, double& ms, std::string& err) {
    const auto t_start = std::chrono::steady_clock::now();
    const Config& c = cfg_;
    if (!c.has_confidence) {
        err = "this .cact has no confidence head";
        return false;
    }
    if (seq < 0 || seq >= seqs()) {
        err = "seq out of range";
        return false;
    }
    const Session& S = *s_[static_cast<size_t>(seq)];
    const std::vector<int>& tokens = S.tokens;
    const int T = length(seq);
    if (T == 0) {
        err = "empty sequence";
        return false;
    }
    const Probe& h = conf_;
    const int d = c.d, L1 = c.layers + 1, M = L1 * h.k;
    const size_t cstride = static_cast<size_t>(L1) * d;
    const float* cells = S.cells.data();
    const double isd = 1.0 / std::sqrt(static_cast<double>(d));
    const int pad = tok_len_ >= 8 ? static_cast<int>(rd<uint32_t>(tok_ + 4)) : 0;  // probe_pool 的 keep：PAD 位置不參與
    if (std::all_of(tokens.begin(), tokens.end(), [&](int id) { return id == pad; })) {
        err = "sequence has only padding";
        return false;
    }
    // 1. 每個（層 l，探針 k）：對位置做 softmax 池化，_rms_unit 後乘 gain
    std::vector<float> r(static_cast<size_t>(M) * d);
    pool_->parallel_for(M, [&](int m, int) {
        const int l = m / h.k;
        const float* pr = h.probes.data() + static_cast<size_t>(m) * d;
        std::vector<float> sc(static_cast<size_t>(T));
        for (int t = 0; t < T; ++t) {
            const float* x = cells + static_cast<size_t>(t) * cstride + static_cast<size_t>(l) * d;
            double s = 0;
            for (int i = 0; i < d; ++i) s += static_cast<double>(x[i]) * pr[i];
            sc[static_cast<size_t>(t)] = tokens[static_cast<size_t>(t)] == pad ? -INFINITY : static_cast<float>(s * isd);
        }
        softmax_inplace(sc.data(), T);
        std::vector<double> acc(static_cast<size_t>(d), 0.0);
        for (int t = 0; t < T; ++t) {
            const float* x = cells + static_cast<size_t>(t) * cstride + static_cast<size_t>(l) * d;
            const double w = sc[static_cast<size_t>(t)];
            for (int i = 0; i < d; ++i) acc[static_cast<size_t>(i)] += w * x[i];
        }
        float* dst = r.data() + static_cast<size_t>(m) * d;
        for (int i = 0; i < d; ++i) dst[i] = static_cast<float>(acc[static_cast<size_t>(i)]);
        zc_rms(dst, nullptr, dst, d);
        for (int i = 0; i < d; ++i) dst[i] *= h.gain[static_cast<size_t>(m)];
    });
    // 2. 每個查詢：對 (l, k) 做 softmax 池化；3. 接成 q·d 維，投影
    std::vector<float> pooled(static_cast<size_t>(h.q) * d), u(static_cast<size_t>(M));
    for (int qi = 0; qi < h.q; ++qi) {
        const float* qv = h.query.data() + static_cast<size_t>(qi) * d;
        for (int m = 0; m < M; ++m) {
            const float* rm = r.data() + static_cast<size_t>(m) * d;
            double s = 0;
            for (int i = 0; i < d; ++i) s += static_cast<double>(rm[i]) * qv[i];
            u[static_cast<size_t>(m)] = static_cast<float>(s * isd) + h.row_bias[static_cast<size_t>(qi) * M + m];
        }
        softmax_inplace(u.data(), M);
        std::vector<double> acc(static_cast<size_t>(d), 0.0);
        for (int m = 0; m < M; ++m) {
            const float* rm = r.data() + static_cast<size_t>(m) * d;
            for (int i = 0; i < d; ++i) acc[static_cast<size_t>(i)] += static_cast<double>(u[static_cast<size_t>(m)]) * rm[i];
        }
        for (int i = 0; i < d; ++i) pooled[static_cast<size_t>(qi) * d + i] = static_cast<float>(acc[static_cast<size_t>(i)]);
    }
    double s = h.bias[0];
    for (size_t i = 0; i < pooled.size(); ++i) s += static_cast<double>(pooled[i]) * h.proj[i];
    logit = static_cast<float>(s);
    ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count();
    return true;
}

}  // namespace strata::needle
