// strata-gemma4：Gemma 4 E4B 文字部分的 Strata 引擎（CUDA）。權重讀 llama.cpp 轉出的 BF16 GGUF。
//
// 用法：
//   strata-gemma4 --info MODEL.gguf
//   strata-gemma4 --serve --model MODEL.gguf [--ctx N] [--chunk C] [--seqs S] [--lora NAME=PATH[@SCALE]]…
//   strata-gemma4 --bench MODEL.gguf [--len L] [--gen G] [--iters N] [--ctx N] [--chunk C] [--seqs S] [--lora NAME=PATH[@SCALE]]…
//
// 協定（每行一筆，與 strata-needle 相同的行格式）。解碼由伺服器逐步驅動，分詞與 chat template 在伺服器端。
// seq 省略時為 0。
//   啟動  INFO engine=strata-gemma4-0 arch=gemma4 … ctx=N chunk=N seqs=N ring=N gpu=<名稱> weights_gpu_mib=N state_gpu_mib=N
//              lora_gpu_mib=N loras=<名稱>:<rank>:<alpha>:<倍率>,… ple_table=host-mmap gemm=bf16w-fp32
//         READY <ctx>
//   請求  RESET [seq=S] [lora=<名稱>|none]         清空序列並綁定 LoRA → OK 0
//         TRUNC [seq=S] <n>                       截斷到前 n 個 token（重用前綴）→ OK <n>
//         FEED [seq=S] [top=K] [dump=<路徑前綴>] <id,id,…>
//                                                 接在序列後面做前向 → R seq=S len=<長度> top=<id>:<logit>,… lse=<logsumexp> ms=<前向毫秒>
//         BATCH [top=K] <S>:<id,id,…> <S>:<id,…> …  多條序列一起前向，每段回一行 R（依請求順序），ms 為整批時間
//         失敗時 ERR <原因>
//   其他  QUIT
#include "gemma4_model.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using strata::gemma4::LoraSpec;
using strata::gemma4::Model;
using strata::gemma4::Step;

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

// NAME=PATH[@SCALE]
bool parse_lora(const std::string& s, LoraSpec& sp) {
    const size_t eq = s.find('=');
    if (eq == std::string::npos || eq == 0) return false;
    sp.name = s.substr(0, eq);
    std::string rest = s.substr(eq + 1);
    const size_t at = rest.rfind('@');
    sp.scale = 1.f;
    if (at != std::string::npos) {
        char* end = nullptr;
        errno = 0;
        const double v = std::strtod(rest.c_str() + at + 1, &end);
        if (errno || !end || *end || at + 1 == rest.size()) return false;
        sp.scale = static_cast<float>(v);
        rest.resize(at);
    }
    sp.path = rest;
    return !sp.path.empty();
}

std::string describe(const Model& m) {
    namespace g = strata::gemma4;
    const auto& c = m.cfg();
    std::string gpu = c.gpu;
    std::replace(gpu.begin(), gpu.end(), ' ', '_');
    std::string loras;
    char buf[1024];
    for (const auto& l : m.loras()) {
        std::snprintf(buf, sizeof buf, "%s%s:%d:%g:%g", loras.empty() ? "" : ",", l.name.c_str(), l.rank, l.alpha, l.scale);
        loras += buf;
    }
    std::snprintf(buf, sizeof buf,
                  "arch=gemma4 layers=%d hidden=%d heads=%d kv_heads=%d head_dim_swa=%d head_dim_full=%d window=%d kv_layers=%d vocab=%d ple=%d ff=%d "
                  "softcap=%g eps=%g rope_base_full=%g rope_base_swa=%g ctx=%d chunk=%d seqs=%d ring=%d gpu=%s weights_gpu_mib=%.0f state_gpu_mib=%.0f "
                  "lora_gpu_mib=%.1f loras=%s ple_table=host-mmap gemm=bf16w-fp32",
                  g::kLayers, g::kHidden, g::kHeads, g::kKvHeads, g::kHeadSwa, g::kHeadFull, g::kWindow, g::kKvLayers, g::kVocab, g::kPle, g::kFF,
                  c.softcap, c.eps, c.rope_base_full, c.rope_base_swa, c.max_seq, c.chunk, c.n_seq, c.ring, gpu.c_str(), m.gpu_weight_bytes() / 1048576.0,
                  m.gpu_state_bytes() / 1048576.0, m.gpu_lora_bytes() / 1048576.0, loras.empty() ? "none" : loras.c_str());
    return buf;
}

std::string r_line(const Step& st) {
    std::string s = "R seq=" + std::to_string(st.seq) + " len=" + std::to_string(st.length) + " top=";
    char buf[48];
    for (size_t i = 0; i < st.top.size(); ++i) {
        std::snprintf(buf, sizeof buf, "%s%d:%.9g", i ? "," : "", st.top[i].first, st.top[i].second);
        s += buf;
    }
    std::snprintf(buf, sizeof buf, " lse=%.9g ms=%.3f", static_cast<double>(st.lse), st.ms);
    return s + buf;
}

void handle(Model& m, const std::string& line) {
    const auto f = split(line);
    if (f.empty()) return;
    const std::string& cmd = f[0];
    if (cmd != "RESET" && cmd != "TRUNC" && cmd != "FEED" && cmd != "BATCH") {
        proto("ERR unknown command " + cmd);
        return;
    }
    std::string err, dump, lora;
    long long seq = 0, top = 1;
    std::vector<std::string> pos;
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
        else if (key == "lora" && cmd == "RESET") lora = val;
        else {
            proto("ERR " + cmd + ": unsupported key " + key);
            return;
        }
        if (!ok) {
            proto("ERR " + cmd + ": bad " + key);
            return;
        }
    }
    const int s = static_cast<int>(seq);
    if (cmd == "RESET") {
        if (!pos.empty() || !m.reset(s, lora, err)) {
            proto("ERR RESET: " + (err.empty() ? std::string("unexpected argument") : err));
            return;
        }
        proto("OK 0");
        return;
    }
    if (cmd == "TRUNC") {
        long long n = 0;
        if (pos.size() != 1 || !parse_int(pos[0], n) || n < 0 || n > 0x7fffffff || !m.truncate(s, static_cast<int>(n), err)) {
            proto("ERR TRUNC: " + (err.empty() ? std::string("bad length") : err));
            return;
        }
        proto("OK " + std::to_string(m.length(s)));
        return;
    }
    if (cmd == "FEED") {
        std::vector<int> ids;
        if (pos.size() != 1 || !parse_list(pos[0], ids)) {
            proto("ERR FEED: bad token list");
            return;
        }
        Step st;
        if (!m.feed(s, ids, static_cast<int>(top), dump, st, err)) {
            proto("ERR " + err);
            return;
        }
        proto(r_line(st));
        return;
    }
    // BATCH
    std::vector<std::pair<int, std::vector<int>>> segs;
    for (const std::string& p : pos) {
        const size_t colon = p.find(':');
        long long sq = 0;
        std::vector<int> ids;
        if (colon == std::string::npos || !parse_int(p.substr(0, colon), sq) || sq < 0 || sq >= 1 << 16 || !parse_list(p.substr(colon + 1), ids)) {
            proto("ERR BATCH: bad segment " + p);
            return;
        }
        segs.emplace_back(static_cast<int>(sq), std::move(ids));
    }
    std::vector<Step> out;
    if (!m.batch(segs, static_cast<int>(top), out, err)) {
        proto("ERR " + err);
        return;
    }
    for (const Step& st : out) proto(r_line(st));
}

int info(const std::string& path) {
    std::string summary, err;
    if (!Model::inspect(path, summary, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("arch=gemma4 %s\n", summary.c_str());
    return 0;
}

int serve(const std::string& path, int ctx, int chunk, int seqs, const std::vector<LoraSpec>& loras) {
    Model m;
    std::string err;
    if (!m.load(path, ctx, chunk, seqs, loras, err)) {
        proto("ERR load: " + err);
        return 1;
    }
    proto("INFO engine=strata-gemma4-0 " + describe(m));
    proto("READY " + std::to_string(m.cfg().max_seq));
    std::string line;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        if (!line.empty()) handle(m, line);
    }
    return 0;
}

// 合成輸入：S 條序列各 prefill L 個 token（逐條），再以 BATCH 一起貪婪解碼 G 步；第 i 條序列綁第 i 組 LoRA（沒有就不用）。
// 第一輪暖機不計，回報中位數：prefill 是每條序列的時間，decode 是每一步（S 條各一個 token）的時間。
int bench(const std::string& path, int ctx, int chunk, int seqs, const std::vector<LoraSpec>& loras, int len, int gen, int iters) {
    Model m;
    std::string err;
    if (len + gen > ctx) {
        std::fprintf(stderr, "len+gen 超過 ctx\n");
        return 1;
    }
    if (!m.load(path, ctx, chunk, seqs, loras, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "%s\n", describe(m).c_str());
    const int V = strata::gemma4::kVocab;
    std::vector<double> pre, dec;
    for (int it = 0; it <= iters; ++it) {
        std::vector<int> next(static_cast<size_t>(seqs));
        for (int sidx = 0; sidx < seqs; ++sidx) {
            if (!m.reset(sidx, sidx < static_cast<int>(loras.size()) ? loras[sidx].name : "", err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            std::vector<int> ids(static_cast<size_t>(len));
            for (int i = 0; i < len; ++i) ids[i] = 300 + (i * 7919 + sidx * 104729) % (V - 600);
            Step st;
            if (!m.feed(sidx, ids, 1, "", st, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            if (it > 0) pre.push_back(st.ms);
            next[sidx] = st.top[0].first;
        }
        double d = 0;
        for (int g = 0; g < gen; ++g) {
            std::vector<std::pair<int, std::vector<int>>> segs;
            for (int sidx = 0; sidx < seqs; ++sidx) segs.emplace_back(sidx, std::vector<int>{next[sidx]});
            std::vector<Step> out;
            if (!m.batch(segs, 1, out, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            for (int sidx = 0; sidx < seqs; ++sidx) next[sidx] = out[sidx].top[0].first;
            d += out[0].ms;
        }
        if (it > 0 && gen) dec.push_back(d / gen);
    }
    std::sort(pre.begin(), pre.end());
    std::sort(dec.begin(), dec.end());
    std::printf("BENCH len=%d gen=%d chunk=%d iters=%d seqs=%d loras=%zu prefill_median_ms=%.3f decode_median_ms_per_step=%.3f\n", len, gen, chunk, iters, seqs,
                loras.size(), pre[pre.size() / 2], dec.empty() ? 0.0 : dec[dec.size() / 2]);
    return 0;
}

int usage() {
    std::fprintf(stderr,
                 "strata-gemma4 --info MODEL.gguf\n"
                 "strata-gemma4 --serve --model MODEL.gguf [--ctx N] [--chunk C] [--seqs S] [--lora NAME=PATH[@SCALE]]...\n"
                 "strata-gemma4 --bench MODEL.gguf [--len L] [--gen G] [--iters N] [--ctx N] [--chunk C] [--seqs S] [--lora NAME=PATH[@SCALE]]...\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string info_path, model, bench_path;
    bool serve_mode = false;
    long long ctx = 8192, chunk = 256, len = 512, gen = 32, iters = 3, seqs = 1;
    std::vector<LoraSpec> loras;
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
        else if (a == "--model") model = val();
        else if (a == "--bench") bench_path = val();
        else if (a == "--ctx") num(ctx, 1, 131072);
        else if (a == "--chunk") num(chunk, 1, 4096);
        else if (a == "--seqs") num(seqs, 1, strata::gemma4::kMaxSeqs);
        else if (a == "--len") num(len, 1, 131072);
        else if (a == "--gen") num(gen, 0, 1 << 16);
        else if (a == "--iters") num(iters, 1, 100000);
        else if (a == "--lora") {
            LoraSpec sp;
            if (!parse_lora(val(), sp)) return usage();
            loras.push_back(sp);
        } else return usage();
    }
    if (!info_path.empty()) return info(info_path);
    if (!bench_path.empty())
        return bench(bench_path, static_cast<int>(ctx), static_cast<int>(chunk), static_cast<int>(seqs), loras, static_cast<int>(len), static_cast<int>(gen),
                     static_cast<int>(iters));
    if (serve_mode && !model.empty()) return serve(model, static_cast<int>(ctx), static_cast<int>(chunk), static_cast<int>(seqs), loras);
    return usage();
}
