// strata-needle：Needle 3 工具呼叫模型的 Strata 引擎（CPU）。權重直接 mmap 出貨的 needle3.cact。
//
// 用法：
//   strata-needle --info MODEL.cact
//   strata-needle --serve --model MODEL.cact [--threads N]
//   strata-needle --bench MODEL.cact [--len L] [--gen G] [--iters N] [--threads N] [--profile]
//   --profile：另印 prefill 與逐 token 解碼中 gemm、attention、norm、rope 的平均耗時與其餘部分
//
// 協定（每行一筆，與其他 Strata 引擎相同的行格式）。解碼由伺服器逐步驅動，文法限制、提示組成與分詞都在伺服器端：
//   啟動  INFO engine=strata-needle-0 arch=needle layers=N d_model=N heads=N kv_heads=N vocab=N max_seq=N window=N global=… engram_sites=…
//              cq=<位元>:<張量數>,… kv_window=N kv_bits=N confidence=0|1 threads=N weights=mmap-cact
//         READY <max_seq>
//   請求  RESET                                   清空序列 → OK 0
//         TRUNC <n>                               截斷到前 n 個 token（重用工具清單前綴）→ OK <n>
//         FEED [top=K] [dump=<路徑前綴>] <id,id,…>  接在序列後面做前向 → R len=<長度> top=<id>:<logit>,… lse=<logsumexp> ms=<前向毫秒>
//         CONF                                    信心頭對目前整段序列打分 → C len=<長度> logit=<x> conf=<sigmoid(x)> ms=<毫秒>
//         失敗時 ERR <原因>
//   其他  QUIT
#include "needle_model.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

void proto(const std::string& s) {
    std::fputs(s.c_str(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
}

bool parse_int(const std::string& s, long long& v) {
    if (s.empty()) return false;
    char* end = nullptr;
    errno = 0;
    v = std::strtoll(s.c_str(), &end, 10);
    return errno == 0 && end && *end == '\0';
}

bool parse_list(const std::string& s, std::vector<int>& out) {
    out.clear();
    size_t i = 0;
    while (i <= s.size()) {
        const size_t j = s.find(',', i);
        long long v = 0;
        if (!parse_int(s.substr(i, j == std::string::npos ? std::string::npos : j - i), v) || v < 0 || v > 0x7fffffff) return false;
        out.push_back(static_cast<int>(v));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return !out.empty();
}

std::string join_ints(const std::vector<int>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + std::to_string(v[i]);
    return s;
}

std::string describe(const strata::needle::Model& m) {
    const auto& c = m.cfg();
    std::vector<int> global;
    for (int l = 0; l < c.layers; ++l)
        if ((c.global_mask >> l) & 1) global.push_back(l);
    std::string cq;
    for (int b = 1; b < 6; ++b)
        if (c.cq_count[b]) cq += (cq.empty() ? "" : ",") + std::to_string(b) + ":" + std::to_string(c.cq_count[b]);
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "arch=needle layers=%d d_model=%d heads=%d kv_heads=%d qk_dim=%d v_dim=%d vocab=%d max_seq=%d window=%d global=%s engram_sites=%s "
                  "cq=%s tensors=%d kv_window=%d kv_bits=%d confidence=%d",
                  c.layers, c.d, c.heads, c.kv_heads, c.qk, c.vd, c.vocab, c.max_seq, c.window, join_ints(global).c_str(), join_ints(c.sites).c_str(),
                  cq.c_str(), c.tensors, c.kv_window, c.kv_bits, c.has_confidence ? 1 : 0);
    return buf;
}

int info(const std::string& path) {
    strata::needle::Model m;
    std::string err;
    if (!m.load(path, 1, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("%s tokenizer_bytes=%zu\n", describe(m).c_str(), m.tokenizer_blob().second);
    return 0;
}

std::vector<std::string> split(const std::string& line) {
    std::vector<std::string> f;
    size_t i = 0;
    while (i < line.size()) {
        const size_t j = line.find(' ', i);
        if (j != i) f.push_back(line.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return f;
}

void handle(strata::needle::Model& m, const std::string& line) {
    const auto f = split(line);
    if (f.empty()) return;
    std::string err;
    if (f[0] == "RESET" && f.size() == 1) {
        m.reset();
        proto("OK 0");
        return;
    }
    if (f[0] == "TRUNC" && f.size() == 2) {
        long long n = 0;
        if (!parse_int(f[1], n) || n < 0 || n > 0x7fffffff || !m.truncate(static_cast<int>(n), err)) {
            proto("ERR TRUNC: " + (err.empty() ? std::string("bad length") : err));
            return;
        }
        proto("OK " + std::to_string(m.length()));
        return;
    }
    if (f[0] == "CONF" && f.size() == 1) {
        float logit = 0;
        double ms = 0;
        if (!m.confidence(logit, ms, err)) {
            proto("ERR CONF: " + err);
            return;
        }
        char buf[160];
        std::snprintf(buf, sizeof buf, "C len=%d logit=%.7g conf=%.7g ms=%.3f", m.length(), static_cast<double>(logit),
                      1.0 / (1.0 + std::exp(-static_cast<double>(logit))), ms);
        proto(buf);
        return;
    }
    if (f[0] != "FEED") {
        proto("ERR unknown command " + f[0]);
        return;
    }
    long long top = 1;
    std::string dump;
    std::vector<int> ids;
    for (size_t k = 1; k < f.size(); ++k) {
        const size_t eq = f[k].find('=');
        if (eq == std::string::npos) {
            if (k + 1 != f.size() || !parse_list(f[k], ids)) {
                proto("ERR FEED: bad token list");
                return;
            }
            continue;
        }
        const std::string key = f[k].substr(0, eq), val = f[k].substr(eq + 1);
        if (key == "top") {
            if (!parse_int(val, top) || top < 1 || top > 1 << 16) {
                proto("ERR FEED: bad top");
                return;
            }
        } else if (key == "dump") {
            dump = val;
        } else {
            proto("ERR unsupported key " + key);
            return;
        }
    }
    strata::needle::Step st;
    if (!m.feed(ids, static_cast<int>(top), dump, st, err)) {
        proto("ERR " + err);
        return;
    }
    std::string s = "R len=" + std::to_string(st.length) + " top=";
    char buf[48];
    for (size_t i = 0; i < st.top.size(); ++i) {
        std::snprintf(buf, sizeof buf, "%s%d:%.9g", i ? "," : "", st.top[i].first, st.top[i].second);
        s += buf;
    }
    std::snprintf(buf, sizeof buf, " lse=%.9g ms=%.3f", static_cast<double>(st.lse), st.ms);
    proto(s + buf);
}

int serve(const std::string& path, int threads) {
    strata::needle::Model m;
    std::string err;
    if (!m.load(path, threads, err)) {
        proto("ERR load: " + err);
        return 1;
    }
    proto("INFO engine=strata-needle-0 " + describe(m) + " threads=" + std::to_string(m.threads()) + " weights=mmap-cact");
    proto("READY " + std::to_string(m.cfg().max_seq));
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (!line.empty()) handle(m, line);
    }
    return 0;
}

// 合成輸入：L 個 token 的 prefill，再貪婪解碼 G 步；第一輪暖機不計，回報中位數
int bench(const std::string& path, int threads, int len, int gen, int iters, bool prof) {
    strata::needle::Model m;
    std::string err;
    if (!m.load(path, threads, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const int V = m.cfg().vocab;
    std::vector<int> ids(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) ids[i] = 300 + (i * 7919) % (V - 600);
    std::vector<double> pre, dec;
    // --profile：prefill 與解碼分開累計（第一輪暖機不計）
    auto& P = strata::cpu::profile();
    strata::cpu::Profile pp, pd;
    double sp_stage[strata::needle::Model::kStages] = {}, sd_stage[strata::needle::Model::kStages] = {};
    auto take_stages = [](double* acc) {
        double* g = strata::needle::Model::stage_ms();
        for (int i = 0; i < strata::needle::Model::kStages; ++i) acc[i] += g[i], g[i] = 0;
    };
    auto add = [](strata::cpu::Profile& a, const strata::cpu::Profile& b) {
        a.gemm += b.gemm, a.attention += b.attention, a.norm += b.norm, a.rope += b.rope, a.gemm_calls += b.gemm_calls, a.pfor_calls += b.pfor_calls;
    };
    for (int it = 0; it <= iters; ++it) {
        m.reset();
        strata::needle::Step st;
        P = strata::cpu::Profile{};
        P.on = prof && it > 0;
        if (!m.feed(ids, 1, "", st, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        add(pp, P);
        take_stages(sp_stage);
        const double p = st.ms;
        double d = 0;
        P = strata::cpu::Profile{};
        P.on = prof && it > 0;
        for (int g = 0; g < gen; ++g) {
            if (!m.feed({st.top[0].first}, 1, "", st, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            d += st.ms;
        }
        add(pd, P);
        take_stages(sd_stage);
        P.on = false;
        if (it == 0) continue;
        pre.push_back(p);
        if (gen) dec.push_back(d / gen);
    }
    std::vector<double> pre_sorted = pre, dec_sorted = dec;
    std::sort(pre_sorted.begin(), pre_sorted.end());
    std::sort(dec_sorted.begin(), dec_sorted.end());
    std::printf("BENCH len=%d gen=%d threads=%d iters=%d prefill_median_ms=%.3f decode_median_ms_per_token=%.3f\n", len, gen, m.threads(), iters,
                pre_sorted[pre_sorted.size() / 2], dec_sorted.empty() ? 0.0 : dec_sorted[dec_sorted.size() / 2]);
    if (prof) {
        auto line = [](const char* what, const strata::cpu::Profile& q, double n, double mean) {
            std::printf("PROFILE %s mean_ms=%.3f gemm=%.3f attention=%.3f norm=%.3f rope=%.3f other=%.3f gemm_calls=%.1f pfor_calls=%.1f\n", what, mean, q.gemm / n,
                        q.attention / n, q.norm / n, q.rope / n, mean - (q.gemm + q.attention + q.norm + q.rope) / n, q.gemm_calls / n, q.pfor_calls / n);
        };
        double sp = 0, sd = 0;
        for (double x : pre) sp += x;
        for (double x : dec) sd += x;
        line("prefill", pp, iters, sp / iters);
        if (gen > 0) line("decode_per_token", pd, static_cast<double>(iters) * gen, sd / iters);
        auto stages = [](const char* what, const double* a, double n) {
            std::printf("STAGES %s", what);
            for (int i = 0; i < strata::needle::Model::kStages; ++i) std::printf(" %s=%.3f", strata::needle::Model::stage_names()[i], a[i] / n);
            std::printf("\n");
        };
        stages("prefill", sp_stage, iters);
        if (gen > 0) stages("decode_per_token", sd_stage, static_cast<double>(iters) * gen);
    }
    return 0;
}

int usage() {
    std::fprintf(stderr,
                 "strata-needle --info MODEL.cact\n"
                 "strata-needle --serve --model MODEL.cact [--threads N]\n"
                 "strata-needle --bench MODEL.cact [--len L] [--gen G] [--iters N] [--threads N] [--profile]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string info_path, model, bench_path;
    bool serve_mode = false, prof = false;
    long long threads = 4, len = 256, gen = 32, iters = 5;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto val = [&]() -> std::string {
            if (i + 1 >= argc) std::exit(usage());
            return argv[++i];
        };
        auto num = [&](long long& v, long long lo, long long hi) {
            if (!parse_int(val(), v) || v < lo || v > hi) std::exit(usage());
        };
        if (a == "--info") info_path = val();
        else if (a == "--serve") serve_mode = true;
        else if (a == "--profile") prof = true;
        else if (a == "--model") model = val();
        else if (a == "--bench") bench_path = val();
        else if (a == "--threads") num(threads, 1, 256);
        else if (a == "--len") num(len, 1, 1 << 16);
        else if (a == "--gen") num(gen, 0, 1 << 16);
        else if (a == "--iters") num(iters, 1, 100000);
        else return usage();
    }
    if (!info_path.empty()) return info(info_path);
    if (!bench_path.empty()) return bench(bench_path, static_cast<int>(threads), static_cast<int>(len), static_cast<int>(gen), static_cast<int>(iters), prof);
    if (serve_mode && !model.empty()) return serve(model, static_cast<int>(threads));
    return usage();
}
