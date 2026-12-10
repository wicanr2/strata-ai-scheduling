// strata-needle：Needle 3 工具呼叫模型的 Strata 引擎（CPU）。權重直接 mmap 出貨的 needle3.cact。
//
// 用法：
//   strata-needle --info MODEL.cact
//   strata-needle --serve --model MODEL.cact [--threads N] [--seqs S]
//   strata-needle --bench MODEL.cact [--len L] [--gen G] [--iters N] [--threads N] [--seqs S] [--profile]
//   strata-needle --batch-check MODEL.cact [--threads N] [--seqs S]
//   --profile：另印 prefill 與逐 token 解碼中 gemm、attention、norm、rope 的平均耗時與其餘部分
//   --seqs S（S > 1）的 --bench：S 條序列各自 prefill，再以 BATCH 一起貪婪解碼 G 步，印每步時間
//   --batch-check：多條序列依固定的分段計畫餵 token，BATCH 的每段結果與單獨 FEED 逐位元比較（docs/31 §4 P3）
//
// 協定（每行一筆，與其他 Strata 引擎相同的行格式）。解碼由伺服器逐步驅動，文法限制、提示組成與分詞都在伺服器端。
// seq 省略時為 0；寫法同 strata-gemma4。seqs 為 1 時回應行與加入多條序列之前相同（沒有 seq= 欄位）。
//   啟動  INFO engine=strata-needle-0 arch=needle layers=N d_model=N heads=N kv_heads=N vocab=N max_seq=N window=N global=… engram_sites=…
//              cq=<位元>:<張量數>,… kv_window=N kv_bits=N confidence=0|1 threads=N seqs=N weights=mmap-cact
//         READY <max_seq>
//   請求  RESET [seq=S]                             清空序列 → OK 0
//         TRUNC [seq=S] <n>                         截斷到前 n 個 token（重用工具清單前綴）→ OK <n>
//         FEED [seq=S] [top=K] [dump=<路徑前綴>] <id,id,…>
//                                                   接在序列後面做前向 → R [seq=S] len=<長度> top=<id>:<logit>,… lse=<logsumexp> ms=<前向毫秒>
//         BATCH [top=K] <S>[/<K>]:<id,id,…> …      多條序列一起前向，每段回一行 R（依請求順序），ms 為整批時間；/<K> 是該段的 top
//         CONF [seq=S]                              信心頭對該序列目前整段打分 → C [seq=S] len=<長度> logit=<x> conf=<sigmoid(x)> ms=<毫秒>
//         失敗時 ERR <原因>
//   其他  QUIT
#include "needle_model.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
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

std::string r_line(const strata::needle::Model& m, const strata::needle::Step& st) {
    std::string s = "R ";
    if (m.seqs() > 1) s += "seq=" + std::to_string(st.seq) + " ";
    s += "len=" + std::to_string(st.length) + " top=";
    char buf[48];
    for (size_t i = 0; i < st.top.size(); ++i) {
        std::snprintf(buf, sizeof buf, "%s%d:%.9g", i ? "," : "", st.top[i].first, st.top[i].second);
        s += buf;
    }
    std::snprintf(buf, sizeof buf, " lse=%.9g ms=%.3f", static_cast<double>(st.lse), st.ms);
    return s + buf;
}

void handle(strata::needle::Model& m, const std::string& line) {
    const auto f = split(line);
    if (f.empty()) return;
    const std::string& cmd = f[0];
    if (cmd != "RESET" && cmd != "TRUNC" && cmd != "CONF" && cmd != "FEED" && cmd != "BATCH") {
        proto("ERR unknown command " + cmd);
        return;
    }
    std::string err;
    long long seq = 0, top = 1;
    std::string dump;
    std::vector<std::string> pos;  // 不是 key=value 的欄位
    for (size_t k = 1; k < f.size(); ++k) {
        const size_t eq = f[k].find('=');
        if (eq == std::string::npos) {
            pos.push_back(f[k]);
            continue;
        }
        const std::string key = f[k].substr(0, eq), val = f[k].substr(eq + 1);
        bool ok = true;
        if (key == "seq" && cmd != "BATCH") ok = parse_int(val, seq) && seq >= 0 && seq < 1 << 16;
        else if (key == "top" && (cmd == "FEED" || cmd == "BATCH")) ok = parse_int(val, top) && top >= 1 && top <= 1 << 16;
        else if (key == "dump" && cmd == "FEED") dump = val;
        else {
            proto("ERR unsupported key " + key);
            return;
        }
        if (!ok) {
            proto("ERR " + cmd + ": bad " + key);
            return;
        }
    }
    const std::string sfx = m.seqs() > 1 ? "seq=" + std::to_string(seq) + " " : "";
    if (cmd == "RESET") {
        if (!pos.empty() || !m.reset(static_cast<int>(seq), err)) {
            proto("ERR RESET: " + (err.empty() ? std::string("unexpected argument") : err));
            return;
        }
        proto("OK 0");
        return;
    }
    if (cmd == "TRUNC") {
        long long n = 0;
        if (pos.size() != 1 || !parse_int(pos[0], n) || n < 0 || n > 0x7fffffff || !m.truncate(static_cast<int>(seq), static_cast<int>(n), err)) {
            proto("ERR TRUNC: " + (err.empty() ? std::string("bad length") : err));
            return;
        }
        proto("OK " + std::to_string(m.length(static_cast<int>(seq))));
        return;
    }
    if (cmd == "CONF") {
        float logit = 0;
        double ms = 0;
        if (!pos.empty() || !m.confidence(static_cast<int>(seq), logit, ms, err)) {
            proto("ERR CONF: " + (err.empty() ? std::string("unexpected argument") : err));
            return;
        }
        char buf[192];
        std::snprintf(buf, sizeof buf, "C %slen=%d logit=%.7g conf=%.7g ms=%.3f", sfx.c_str(), m.length(static_cast<int>(seq)), static_cast<double>(logit),
                      1.0 / (1.0 + std::exp(-static_cast<double>(logit))), ms);
        proto(buf);
        return;
    }
    if (cmd == "FEED") {
        std::vector<int> ids;
        if (pos.size() != 1 || !parse_list(pos[0], ids)) {
            proto("ERR FEED: bad token list");
            return;
        }
        strata::needle::Step st;
        if (!m.feed(static_cast<int>(seq), ids, static_cast<int>(top), dump, st, err)) {
            proto("ERR " + err);
            return;
        }
        proto(r_line(m, st));
        return;
    }
    // BATCH
    std::vector<strata::needle::Seg> segs;
    for (const std::string& p : pos) {
        const size_t colon = p.find(':');
        strata::needle::Seg g;
        g.topk = static_cast<int>(top);
        std::string head = colon == std::string::npos ? std::string() : p.substr(0, colon);
        const size_t slash = head.find('/');
        long long sq = 0, k = top;
        bool ok = colon != std::string::npos && parse_list(p.substr(colon + 1), g.ids);
        if (ok && slash != std::string::npos) {
            ok = parse_int(head.substr(slash + 1), k) && k >= 1 && k <= 1 << 16;
            head = head.substr(0, slash);
        }
        ok = ok && parse_int(head, sq) && sq >= 0 && sq < 1 << 16;
        if (!ok) {
            proto("ERR BATCH: bad segment " + p);
            return;
        }
        g.seq = static_cast<int>(sq);
        g.topk = static_cast<int>(k);
        segs.push_back(std::move(g));
    }
    std::vector<strata::needle::Step> out;
    if (!m.batch(segs, out, err)) {
        proto("ERR " + err);
        return;
    }
    for (const auto& st : out) proto(r_line(m, st));
}

int serve(const std::string& path, int threads, int seqs) {
    strata::needle::Model m;
    std::string err;
    if (!m.load(path, threads, err, seqs)) {
        proto("ERR load: " + err);
        return 1;
    }
    proto("INFO engine=strata-needle-0 " + describe(m) + " threads=" + std::to_string(m.threads()) + " seqs=" + std::to_string(m.seqs()) +
          " weights=mmap-cact");
    proto("READY " + std::to_string(m.cfg().max_seq));
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (!line.empty()) handle(m, line);
    }
    return 0;
}

std::vector<int> synth(int len, int V, int salt) {
    std::vector<int> ids(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) ids[static_cast<size_t>(i)] = 300 + static_cast<int>((static_cast<long long>(i) * 7919 + static_cast<long long>(salt) * 104729) % (V - 600));
    return ids;
}

// 合成輸入：L 個 token 的 prefill，再貪婪解碼 G 步；第一輪暖機不計，回報中位數。
// seqs > 1：S 條序列各 prefill（不同的合成 token），再以 BATCH 一起解碼 G 步，回報每步時間。
int bench(const std::string& path, int threads, int seqs, int len, int gen, int iters, bool prof) {
    strata::needle::Model m;
    std::string err;
    if (!m.load(path, threads, err, seqs)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const int V = m.cfg().vocab;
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
        P = strata::cpu::Profile{};
        P.on = prof && it > 0;
        std::vector<int> next(static_cast<size_t>(seqs));
        double p = 0;
        for (int s = 0; s < seqs; ++s) {
            strata::needle::Step st;
            if (!m.reset(s, err) || !m.feed(s, synth(len, V, s), 1, "", st, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            next[static_cast<size_t>(s)] = st.top[0].first;
            p += st.ms;
        }
        add(pp, P);
        take_stages(sp_stage);
        double d = 0;
        P = strata::cpu::Profile{};
        P.on = prof && it > 0;
        for (int g = 0; g < gen; ++g) {
            if (seqs == 1) {
                strata::needle::Step st;
                if (!m.feed(0, {next[0]}, 1, "", st, err)) {
                    std::fprintf(stderr, "%s\n", err.c_str());
                    return 1;
                }
                next[0] = st.top[0].first;
                d += st.ms;
                continue;
            }
            std::vector<strata::needle::Seg> segs(static_cast<size_t>(seqs));
            for (int s = 0; s < seqs; ++s) segs[static_cast<size_t>(s)] = {s, {next[static_cast<size_t>(s)]}, 1};
            std::vector<strata::needle::Step> out;
            if (!m.batch(segs, out, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            for (int s = 0; s < seqs; ++s) next[static_cast<size_t>(s)] = out[static_cast<size_t>(s)].top[0].first;
            d += out[0].ms;
        }
        add(pd, P);
        take_stages(sd_stage);
        P.on = false;
        if (it == 0) continue;
        pre.push_back(p / seqs);
        if (gen) dec.push_back(d / gen);
    }
    std::vector<double> pre_sorted = pre, dec_sorted = dec;
    std::sort(pre_sorted.begin(), pre_sorted.end());
    std::sort(dec_sorted.begin(), dec_sorted.end());
    const double dm = dec_sorted.empty() ? 0.0 : dec_sorted[dec_sorted.size() / 2];
    if (seqs == 1)
        std::printf("BENCH len=%d gen=%d threads=%d iters=%d prefill_median_ms=%.3f decode_median_ms_per_token=%.3f\n", len, gen, m.threads(), iters,
                    pre_sorted[pre_sorted.size() / 2], dm);
    else
        std::printf("BENCH len=%d gen=%d threads=%d seqs=%d iters=%d prefill_median_ms=%.3f decode_median_ms_per_step=%.3f decode_ms_per_token=%.3f\n", len,
                    gen, m.threads(), seqs, iters, pre_sorted[pre_sorted.size() / 2], dm, dm / seqs);
    if (prof) {
        auto line = [](const char* what, const strata::cpu::Profile& q, double n, double mean) {
            std::printf("PROFILE %s mean_ms=%.3f gemm=%.3f attention=%.3f norm=%.3f rope=%.3f other=%.3f gemm_calls=%.1f pfor_calls=%.1f\n", what, mean, q.gemm / n,
                        q.attention / n, q.norm / n, q.rope / n, mean - (q.gemm + q.attention + q.norm + q.rope) / n, q.gemm_calls / n, q.pfor_calls / n);
        };
        double sp = 0, sd = 0;
        for (double x : pre) sp += x;
        for (double x : dec) sd += x;
        // prefill 的累計含全部 S 條序列；以每條平均
        line("prefill", pp, static_cast<double>(iters) * seqs, sp / iters);
        if (gen > 0) line(seqs == 1 ? "decode_per_token" : "decode_per_step", pd, static_cast<double>(iters) * gen, sd / iters);
        auto stages = [](const char* what, const double* a, double n) {
            std::printf("STAGES %s", what);
            for (int i = 0; i < strata::needle::Model::kStages; ++i) std::printf(" %s=%.3f", strata::needle::Model::stage_names()[i], a[i] / n);
            std::printf("\n");
        };
        stages("prefill", sp_stage, static_cast<double>(iters) * seqs);
        if (gen > 0) stages(seqs == 1 ? "decode_per_token" : "decode_per_step", sd_stage, static_cast<double>(iters) * gen);
    }
    return 0;
}

// --batch-check：S 條序列各有一份分段計畫（prefill、長度 1 到 7 的段、中途截斷一次、最後打信心分數）。
// 參考：一個只有一條序列的 Model 依序對每條序列 RESET 後照計畫 FEED。受測：一個 S 條序列的 Model 分輪執行，
// 每輪參與的序列不同，各自的下一段合成一個 BATCH（截斷在該輪的 BATCH 之前做）。每段的 top-8（id 與 logit）、lse、長度，
// 以及最後的信心 logit，兩邊必須逐位元相同。
int batch_check(const std::string& path, int threads, int seqs) {
    using strata::needle::Seg;
    using strata::needle::Step;
    if (seqs < 2) seqs = 4;
    strata::needle::Model ref, bat;
    std::string err;
    if (!ref.load(path, threads, err, 1) || !bat.load(path, threads, err, seqs)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const int V = ref.cfg().vocab, K = 8;
    struct Item {
        int trunc = -1;          // ≥ 0：先截斷回這個長度
        std::vector<int> ids;    // 這一段的 token
    };
    const int pattern[] = {1, 1, 1, 3, 1, 1, 7, 1, 2, 1, 1, 1, 4, 1, 1, 1, 1, 5, 1, 1, 1, 1, 6, 1};
    const int npat = static_cast<int>(sizeof pattern / sizeof pattern[0]);
    std::vector<std::vector<Item>> plan(static_cast<size_t>(seqs));
    for (int s = 0; s < seqs; ++s) {
        int len = 0, salt = 1000 + s;
        auto chunk = [&](int n) {
            Item it;
            it.ids = synth(n, V, salt++);
            len += n;
            return it;
        };
        plan[static_cast<size_t>(s)].push_back(chunk(37 + 61 * (s % 7)));  // prefill
        for (int i = 0; i < npat; ++i) {
            Item it = chunk(pattern[(i + 3 * s) % npat]);
            if (i == 10) {  // 截斷 5 個 token 後再接
                it.trunc = len - static_cast<int>(it.ids.size()) - 5;
                len = it.trunc + static_cast<int>(it.ids.size());
            }
            plan[static_cast<size_t>(s)].push_back(it);
        }
    }
    auto same = [](const Step& a, const Step& b) {
        if (a.length != b.length || a.top.size() != b.top.size() || std::memcmp(&a.lse, &b.lse, sizeof(float)) != 0) return false;
        for (size_t i = 0; i < a.top.size(); ++i)
            if (a.top[i].first != b.top[i].first || std::memcmp(&a.top[i].second, &b.top[i].second, sizeof(float)) != 0) return false;
        return true;
    };
    // 參考
    std::vector<std::vector<Step>> want(static_cast<size_t>(seqs));
    std::vector<float> want_conf(static_cast<size_t>(seqs));
    for (int s = 0; s < seqs; ++s) {
        if (!ref.reset(0, err)) return 1;
        for (const Item& it : plan[static_cast<size_t>(s)]) {
            Step st;
            if ((it.trunc >= 0 && !ref.truncate(0, it.trunc, err)) || !ref.feed(0, it.ids, K, "", st, err)) {
                std::fprintf(stderr, "ref: %s\n", err.c_str());
                return 1;
            }
            want[static_cast<size_t>(s)].push_back(st);
        }
        double ms = 0;
        if (ref.cfg().has_confidence && !ref.confidence(0, want_conf[static_cast<size_t>(s)], ms, err)) {
            std::fprintf(stderr, "ref conf: %s\n", err.c_str());
            return 1;
        }
    }
    // 受測：第 r 輪，序列 s 在 (r + s) % 3 != 0 時參與（沒有任何序列參與時全部參與）
    std::vector<size_t> next(static_cast<size_t>(seqs), 0);
    int rounds = 0, mismatch = 0, steps = 0, multi = 0;
    for (int r = 0;; ++r) {
        std::vector<int> who;
        for (int s = 0; s < seqs; ++s)
            if (next[static_cast<size_t>(s)] < plan[static_cast<size_t>(s)].size() && (r + s) % 3 != 0) who.push_back(s);
        if (who.empty())
            for (int s = 0; s < seqs; ++s)
                if (next[static_cast<size_t>(s)] < plan[static_cast<size_t>(s)].size()) who.push_back(s);
        if (who.empty()) break;
        std::vector<Seg> segs;
        for (int s : who) {
            const Item& it = plan[static_cast<size_t>(s)][next[static_cast<size_t>(s)]];
            if (it.trunc >= 0 && !bat.truncate(s, it.trunc, err)) {
                std::fprintf(stderr, "batch trunc: %s\n", err.c_str());
                return 1;
            }
            segs.push_back({s, it.ids, K});
        }
        std::vector<Step> out;
        if (!bat.batch(segs, out, err)) {
            std::fprintf(stderr, "batch: %s\n", err.c_str());
            return 1;
        }
        ++rounds;
        multi += segs.size() > 1;
        for (size_t i = 0; i < who.size(); ++i) {
            const int s = who[i];
            const Step& w = want[static_cast<size_t>(s)][next[static_cast<size_t>(s)]];
            ++steps;
            if (out[i].seq != s || !same(out[i], w)) {
                if (mismatch < 5)
                    std::printf("MISMATCH seq=%d item=%zu len=%d/%d top0=%d:%.9g/%d:%.9g\n", s, next[static_cast<size_t>(s)], out[i].length, w.length,
                                out[i].top[0].first, out[i].top[0].second, w.top[0].first, w.top[0].second);
                ++mismatch;
            }
            ++next[static_cast<size_t>(s)];
        }
    }
    int conf_bad = 0;
    for (int s = 0; s < seqs && bat.cfg().has_confidence; ++s) {
        float logit = 0;
        double ms = 0;
        if (!bat.confidence(s, logit, ms, err)) {
            std::fprintf(stderr, "batch conf: %s\n", err.c_str());
            return 1;
        }
        conf_bad += std::memcmp(&logit, &want_conf[static_cast<size_t>(s)], sizeof(float)) != 0;
    }
    std::printf("BATCHCHECK seqs=%d threads=%d rounds=%d multi_rounds=%d steps=%d mismatch=%d conf_mismatch=%d %s\n", seqs, threads, rounds, multi, steps,
                mismatch, conf_bad, mismatch == 0 && conf_bad == 0 ? "PASS" : "FAIL");
    return mismatch == 0 && conf_bad == 0 ? 0 : 1;
}

int usage() {
    std::fprintf(stderr,
                 "strata-needle --info MODEL.cact\n"
                 "strata-needle --serve --model MODEL.cact [--threads N] [--seqs S]\n"
                 "strata-needle --bench MODEL.cact [--len L] [--gen G] [--iters N] [--threads N] [--seqs S] [--profile]\n"
                 "strata-needle --batch-check MODEL.cact [--threads N] [--seqs S]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string info_path, model, bench_path, check_path;
    bool serve_mode = false, prof = false;
    long long threads = 4, len = 256, gen = 32, iters = 5, seqs = 1;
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
        else if (a == "--batch-check") check_path = val();
        else if (a == "--threads") num(threads, 1, 256);
        else if (a == "--seqs") num(seqs, 1, 256);
        else if (a == "--len") num(len, 1, 1 << 16);
        else if (a == "--gen") num(gen, 0, 1 << 16);
        else if (a == "--iters") num(iters, 1, 100000);
        else return usage();
    }
    if (!info_path.empty()) return info(info_path);
    if (!check_path.empty()) return batch_check(check_path, static_cast<int>(threads), static_cast<int>(seqs));
    if (!bench_path.empty())
        return bench(bench_path, static_cast<int>(threads), static_cast<int>(seqs), static_cast<int>(len), static_cast<int>(gen), static_cast<int>(iters), prof);
    if (serve_mode && !model.empty()) return serve(model, static_cast<int>(threads), static_cast<int>(seqs));
    return usage();
}
