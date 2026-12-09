// strata-laya：Laya 決策模型的 Strata 引擎（CPU）。
//
// 用法：
//   strata-laya --info MODEL.gguf --kv
//   strata-laya --serve --model MODEL.gguf [--threads N] [--f32-weights]
//   strata-laya --bench MODEL.gguf [--len L] [--options K] [--iters N] [--threads N] [--f32-weights] [--profile]
//   strata-laya --batch-check MODEL.gguf [--seqs N] [--len L] [--iters N] [--threads N]
//   --batch-check：N 條長度不同的合成序列，逐條 SCORE 與一次 BATCH 的 logits、act 必須逐位元相同（不同就以 1 結束），另印兩者的中位數時間
//   --profile：bench 另印每次前向中 gemm、attention、layer_norm、rope 的平均耗時與其餘部分
//   --f32-weights：矩陣載入時轉成 FP32 私有副本（INFO 的 weights=private-f32），不再與其他行程共用 mmap 頁
//
// 協定（每行一筆，與其他 Strata 引擎相同的行格式；Laya 不生成 token，改用 SCORE）：
//   啟動  INFO engine=strata-laya-0 arch=laya layers=N hidden=N heads=N vocab=N max_len=N head_layers=N actions=N threads=N weights=mmap-<型別>|private-f32 revision=<HF revision>
//         READY <max_len>
//   請求  SCORE qtype=<0 choice|1 score|2 noul> markers=<選項 [MASK] 位置,...> [dump=<路徑前綴>] <id,id,...>
//   回應  R logits=<每個選項的 logit,...> act=<回答機率>,<升級機率> ms=<前向毫秒>
//         失敗時 ERR <原因>
//   請求  BATCH <qtype>:<markers>:<id,id,...> <qtype>:<markers>:<id,...> ...   多條序列一起前向（Model::score_batch）
//   回應  每段一行 R（依請求順序，格式同 SCORE，ms 為整批時間）；任何一段不合法只回一行 ERR
//   其他  QUIT
// 序列組成（[CLS] 類型 question: 指令 [SEP] [MASK] 選項 … [SEP] 狀態 [SEP]）與溫度校準在伺服器端。
#include "laya_model.hpp"
#include "strata/kernels/cpu/dense.hpp"

#include <algorithm>
#include <cerrno>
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
        const std::string part = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
        long long v = 0;
        if (!parse_int(part, v) || v < 0 || v > 0x7fffffff) return false;
        out.push_back(static_cast<int>(v));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    return !out.empty();
}

std::string join(const std::vector<float>& v) {
    std::string s;
    char buf[32];
    for (size_t i = 0; i < v.size(); ++i) {
        std::snprintf(buf, sizeof buf, "%s%.9g", i ? "," : "", v[i]);
        s += buf;
    }
    return s;
}


int info(const std::string& path) {
    strata::laya::Model m;
    std::string err;
    if (!m.load(path, 1, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const auto& c = m.cfg();
    std::printf("arch=laya layers=%d hidden=%d heads=%d vocab=%d max_len=%d head_max_len=%d head_layers=%d actions=%d revision=%s code_revision=%s\n",
                c.layers, c.hidden, c.heads, c.vocab, c.max_len, c.head_max_len, c.head_layers, c.actions, c.revision.c_str(), c.code_revision.c_str());
    return 0;
}

bool handle(strata::laya::Model& m, const std::string& line) {
    std::vector<std::string> f;
    size_t i = 0;
    while (i < line.size()) {
        const size_t j = line.find(' ', i);
        if (j != i) f.push_back(line.substr(i, j == std::string::npos ? std::string::npos : j - i));
        if (j == std::string::npos) break;
        i = j + 1;
    }
    if (!f.empty() && f[0] == "BATCH") {
        if (f.size() < 2) {
            proto("ERR BATCH: no sequences");
            return true;
        }
        std::vector<strata::laya::Seq> seqs(f.size() - 1);
        for (size_t k = 1; k < f.size(); ++k) {
            const size_t a = f[k].find(':'), b = a == std::string::npos ? a : f[k].find(':', a + 1);
            long long qt = -1;
            if (b == std::string::npos || !parse_int(f[k].substr(0, a), qt) || !parse_list(f[k].substr(a + 1, b - a - 1), seqs[k - 1].markers) ||
                !parse_list(f[k].substr(b + 1), seqs[k - 1].ids)) {
                proto("ERR BATCH: bad segment " + std::to_string(k - 1));
                return true;
            }
            seqs[k - 1].qtype = static_cast<int>(qt);
        }
        std::vector<strata::laya::Result> rs;
        std::string err;
        if (!m.score_batch(seqs, rs, err)) {
            proto("ERR " + err);
            return true;
        }
        std::string out;
        char ms[32];
        for (const auto& r : rs) {
            std::snprintf(ms, sizeof ms, "%.3f", r.ms);
            out += "R logits=" + join(r.logits) + " act=" + join(r.act_probs) + " ms=" + ms + "\n";
        }
        out.pop_back();
        proto(out);
        return true;
    }
    if (f.empty() || f[0] != "SCORE") {
        proto("ERR unknown command " + (f.empty() ? std::string() : f[0]));
        return true;
    }
    long long qtype = -1;
    std::vector<int> markers, ids;
    std::string dump;
    for (size_t k = 1; k < f.size(); ++k) {
        const size_t eq = f[k].find('=');
        if (eq == std::string::npos) {
            if (k + 1 != f.size() || !parse_list(f[k], ids)) {
                proto("ERR SCORE: bad token list");
                return true;
            }
            continue;
        }
        const std::string key = f[k].substr(0, eq), val = f[k].substr(eq + 1);
        if (key == "qtype") {
            if (!parse_int(val, qtype)) {
                proto("ERR SCORE: bad qtype");
                return true;
            }
        } else if (key == "markers") {
            if (!parse_list(val, markers)) {
                proto("ERR SCORE: bad markers");
                return true;
            }
        } else if (key == "dump") {
            dump = val;
        } else {
            proto("ERR unsupported key " + key);
            return true;
        }
    }
    strata::laya::Result r;
    std::string err;
    if (!m.score(ids, markers, static_cast<int>(qtype), r, err, dump)) {
        proto("ERR " + err);
        return true;
    }
    char ms[32];
    std::snprintf(ms, sizeof ms, "%.3f", r.ms);
    proto("R logits=" + join(r.logits) + " act=" + join(r.act_probs) + " ms=" + ms);
    return true;
}

int serve(const std::string& path, int threads, bool f32) {
    strata::laya::Model m;
    std::string err;
    if (!m.load(path, threads, err, f32)) {
        proto("ERR load: " + err);
        return 1;
    }
    const auto& c = m.cfg();
    char buf[512];
    std::snprintf(buf, sizeof buf, "INFO engine=strata-laya-0 arch=laya layers=%d hidden=%d heads=%d vocab=%d max_len=%d head_layers=%d actions=%d threads=%d weights=%s revision=%s",
                  c.layers, c.hidden, c.heads, c.vocab, c.max_len, c.head_layers, c.actions, m.threads(), (m.f32_weights() ? std::string("private-f32") : "mmap-" + m.weight_type()).c_str(), c.revision.c_str());
    proto(buf);
    proto("READY " + std::to_string(c.max_len));
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (line.empty()) continue;
        handle(m, line);
    }
    return 0;
}

// 以合成輸入量前向時間：L 個 token、K 個選項，第一次為暖機不計
int bench(const std::string& path, int threads, int len, int options, int iters, bool f32, bool prof) {
    strata::laya::Model m;
    std::string err;
    if (!m.load(path, threads, err, f32)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const auto& c = m.cfg();
    std::vector<int> ids(static_cast<size_t>(len)), markers;
    for (int i = 0; i < len; ++i) ids[i] = 1000 + (i * 7919) % (c.vocab - 2000);
    ids[0] = c.cls;
    for (int k = 0; k < options; ++k) {
        const int p = 8 + k * 6;
        if (p < len) {
            ids[p] = c.mask;
            markers.push_back(p);
        }
    }
    std::vector<double> t;
    auto& P = strata::cpu::profile();
    for (int i = 0; i <= iters; ++i) {
        if (i == 1 && prof) {
            P = strata::cpu::Profile{};
            P.on = true;
        }
        strata::laya::Result r;
        if (!m.score(ids, markers, 0, r, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        if (i > 0) t.push_back(r.ms);
    }
    std::sort(t.begin(), t.end());
    std::printf("len=%d options=%d threads=%d iters=%d median_ms=%.3f min_ms=%.3f max_ms=%.3f weights=%s\n", len, options, threads, iters, t[t.size() / 2], t.front(), t.back(), m.f32_weights() ? "private-f32" : ("mmap-" + m.weight_type()).c_str());
    if (prof) {
        double sum = 0;
        for (double x : t) sum += x;
        const double n = static_cast<double>(t.size()), mean = sum / n;
        const double other = mean - (P.gemm + P.attention + P.norm + P.rope) / n;
        std::printf("profile mean_ms=%.3f gemm=%.3f attention=%.3f norm=%.3f rope=%.3f other=%.3f gemm_calls=%.1f\n", mean, P.gemm / n, P.attention / n,
                    P.norm / n, P.rope / n, other, static_cast<double>(P.gemm_calls) / n);
    }
    return 0;
}

// N 條合成序列：長度在 [len/2, len] 之間各不相同，選項 2 到 4 個，題型輪替。
// 逐條 score 與一次 score_batch 的 logits、act_probs 逐位元比較；iters 次取中位數時間（第一次為暖機不計）。
int batch_check(const std::string& path, int threads, int nseq, int len, int iters) {
    strata::laya::Model m;
    std::string err;
    if (!m.load(path, threads, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const auto& c = m.cfg();
    std::vector<strata::laya::Seq> seqs(nseq);
    std::string lens;
    for (int i = 0; i < nseq; ++i) {
        auto& s = seqs[i];
        const int L = std::max(16, len - (i * 53) % std::max(1, len / 2));
        s.ids.resize(L);
        for (int t = 0; t < L; ++t) s.ids[t] = 1000 + ((t + 31 * i) * 7919) % (c.vocab - 2000);
        s.ids[0] = c.cls;
        for (int k = 0; k < 2 + i % 3; ++k) {
            const int p = 8 + k * 6;
            if (p < L) {
                s.ids[p] = c.mask;
                s.markers.push_back(p);
            }
        }
        s.qtype = i % 3;
        lens += (i ? "," : "") + std::to_string(L);
    }
    auto same = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size() == b.size() && std::memcmp(a.data(), b.data(), sizeof(float) * a.size()) == 0;
    };
    std::vector<double> t_seq, t_batch;
    int diff = 0;
    for (int it = 0; it <= iters; ++it) {
        std::vector<strata::laya::Result> one(nseq), all;
        const auto a0 = std::chrono::steady_clock::now();
        for (int i = 0; i < nseq; ++i)
            if (!m.score(seqs[i].ids, seqs[i].markers, seqs[i].qtype, one[i], err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
        const auto a1 = std::chrono::steady_clock::now();
        if (!m.score_batch(seqs, all, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        const auto a2 = std::chrono::steady_clock::now();
        if (it > 0) {
            t_seq.push_back(std::chrono::duration<double, std::milli>(a1 - a0).count());
            t_batch.push_back(std::chrono::duration<double, std::milli>(a2 - a1).count());
        }
        for (int i = 0; i < nseq; ++i) diff += !same(one[i].logits, all[i].logits) || !same(one[i].act_probs, all[i].act_probs);
    }
    std::sort(t_seq.begin(), t_seq.end());
    std::sort(t_batch.begin(), t_batch.end());
    const double ms_seq = t_seq[t_seq.size() / 2], ms_batch = t_batch[t_batch.size() / 2];
    std::printf("batch-check seqs=%d lens=%s threads=%d iters=%d seq_ms=%.3f batch_ms=%.3f speedup=%.3f mismatches=%d %s\n", nseq, lens.c_str(), threads,
                iters, ms_seq, ms_batch, ms_seq / ms_batch, diff, diff ? "FAIL" : "PASS");
    return diff ? 1 : 0;
}

int usage() {
    std::fprintf(stderr,
                 "strata-laya --info MODEL.gguf --kv\n"
                 "strata-laya --serve --model MODEL.gguf [--threads N] [--f32-weights]\n"
                 "strata-laya --bench MODEL.gguf [--len L] [--options K] [--iters N] [--threads N] [--f32-weights] [--profile]\n"
                 "strata-laya --batch-check MODEL.gguf [--seqs N] [--len L] [--iters N] [--threads N]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string info_path, model, bench_path, check_path;
    bool serve_mode = false, f32 = false, prof = false;
    long long threads = 8, len = 256, options = 3, iters = 20, nseq = 8;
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
        else if (a == "--kv") {}
        else if (a == "--serve") serve_mode = true;
        else if (a == "--f32-weights") f32 = true;
        else if (a == "--profile") prof = true;
        else if (a == "--model") model = val();
        else if (a == "--bench") bench_path = val();
        else if (a == "--batch-check") check_path = val();
        else if (a == "--seqs") num(nseq, 1, 4096);
        else if (a == "--threads") num(threads, 1, 256);
        else if (a == "--len") num(len, 2, 1 << 16);
        else if (a == "--options") num(options, 2, 64);
        else if (a == "--iters") num(iters, 1, 100000);
        else return usage();
    }
    if (!info_path.empty()) return info(info_path);
    if (!check_path.empty()) return batch_check(check_path, static_cast<int>(threads), static_cast<int>(nseq), static_cast<int>(len), static_cast<int>(iters));
    if (!bench_path.empty()) return bench(bench_path, static_cast<int>(threads), static_cast<int>(len), static_cast<int>(options), static_cast<int>(iters), f32, prof);
    if (serve_mode && !model.empty()) return serve(model, static_cast<int>(threads), f32);
    return usage();
}
