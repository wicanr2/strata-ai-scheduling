// strata-gemma4：Gemma 4 E4B 文字部分的 Strata 引擎（CUDA）。權重讀 llama.cpp 轉出的 BF16 GGUF。
//
// 用法：
//   strata-gemma4 --info MODEL.gguf
//   strata-gemma4 --serve --model MODEL.gguf [--ctx N] [--chunk C]
//   strata-gemma4 --bench MODEL.gguf [--len L] [--gen G] [--iters N] [--ctx N] [--chunk C]
//
// 協定（每行一筆，與 strata-needle 相同的行格式）。解碼由伺服器逐步驅動，分詞與 chat template 在伺服器端：
//   啟動  INFO engine=strata-gemma4-0 arch=gemma4 layers=N hidden=N heads=N kv_heads=N head_dim_swa=N head_dim_full=N window=N kv_layers=N
//              vocab=N ple=N … ctx=N chunk=N gpu=<名稱> weights_gpu_mib=N state_gpu_mib=N ple_table=host-mmap gemm=bf16w-fp32
//         READY <ctx>
//   請求  RESET                                   清空序列 → OK 0
//         TRUNC <n>                               截斷到前 n 個 token（重用前綴）→ OK <n>
//         FEED [top=K] [dump=<路徑前綴>] <id,id,…>  接在序列後面做前向 → R len=<長度> top=<id>:<logit>,… lse=<logsumexp> ms=<前向毫秒>
//         失敗時 ERR <原因>
//   其他  QUIT
#include "gemma4_model.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {

using strata::gemma4::Model;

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

std::string describe(const Model& m) {
    namespace g = strata::gemma4;
    const auto& c = m.cfg();
    std::string gpu = c.gpu;
    std::replace(gpu.begin(), gpu.end(), ' ', '_');
    char buf[640];
    std::snprintf(buf, sizeof buf,
                  "arch=gemma4 layers=%d hidden=%d heads=%d kv_heads=%d head_dim_swa=%d head_dim_full=%d window=%d kv_layers=%d vocab=%d ple=%d ff=%d "
                  "softcap=%g eps=%g rope_base_full=%g rope_base_swa=%g ctx=%d chunk=%d gpu=%s weights_gpu_mib=%.0f state_gpu_mib=%.0f "
                  "ple_table=host-mmap gemm=bf16w-fp32",
                  g::kLayers, g::kHidden, g::kHeads, g::kKvHeads, g::kHeadSwa, g::kHeadFull, g::kWindow, g::kKvLayers, g::kVocab, g::kPle, g::kFF,
                  c.softcap, c.eps, c.rope_base_full, c.rope_base_swa, c.max_seq, c.chunk, gpu.c_str(), m.gpu_weight_bytes() / 1048576.0,
                  m.gpu_state_bytes() / 1048576.0);
    return buf;
}

void handle(Model& m, const std::string& line) {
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
    strata::gemma4::Step st;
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

int info(const std::string& path) {
    std::string summary, err;
    if (!Model::inspect(path, summary, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("arch=gemma4 %s\n", summary.c_str());
    return 0;
}

int serve(const std::string& path, int ctx, int chunk) {
    Model m;
    std::string err;
    if (!m.load(path, ctx, chunk, err)) {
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

// 合成輸入：L 個 token 的 prefill，再貪婪解碼 G 步；第一輪暖機不計，回報中位數
int bench(const std::string& path, int ctx, int chunk, int len, int gen, int iters) {
    Model m;
    std::string err;
    if (len + gen > ctx) {
        std::fprintf(stderr, "len+gen 超過 ctx\n");
        return 1;
    }
    if (!m.load(path, ctx, chunk, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::fprintf(stderr, "%s\n", describe(m).c_str());
    const int V = strata::gemma4::kVocab;
    std::vector<int> ids(static_cast<size_t>(len));
    for (int i = 0; i < len; ++i) ids[i] = 300 + (i * 7919) % (V - 600);
    std::vector<double> pre, dec;
    for (int it = 0; it <= iters; ++it) {
        m.reset();
        strata::gemma4::Step st;
        if (!m.feed(ids, 1, "", st, err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        const double p = st.ms;
        double d = 0;
        for (int g = 0; g < gen; ++g) {
            if (!m.feed({st.top[0].first}, 1, "", st, err)) {
                std::fprintf(stderr, "%s\n", err.c_str());
                return 1;
            }
            d += st.ms;
        }
        if (it == 0) continue;
        pre.push_back(p);
        if (gen) dec.push_back(d / gen);
    }
    std::sort(pre.begin(), pre.end());
    std::sort(dec.begin(), dec.end());
    std::printf("BENCH len=%d gen=%d chunk=%d iters=%d prefill_median_ms=%.3f decode_median_ms_per_token=%.3f\n", len, gen, chunk, iters, pre[pre.size() / 2],
                dec.empty() ? 0.0 : dec[dec.size() / 2]);
    return 0;
}

int usage() {
    std::fprintf(stderr,
                 "strata-gemma4 --info MODEL.gguf\n"
                 "strata-gemma4 --serve --model MODEL.gguf [--ctx N] [--chunk C]\n"
                 "strata-gemma4 --bench MODEL.gguf [--len L] [--gen G] [--iters N] [--ctx N] [--chunk C]\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    std::string info_path, model, bench_path;
    bool serve_mode = false;
    long long ctx = 8192, chunk = 256, len = 512, gen = 32, iters = 3;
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
        else if (a == "--len") num(len, 1, 131072);
        else if (a == "--gen") num(gen, 0, 1 << 16);
        else if (a == "--iters") num(iters, 1, 100000);
        else return usage();
    }
    if (!info_path.empty()) return info(info_path);
    if (!bench_path.empty())
        return bench(bench_path, static_cast<int>(ctx), static_cast<int>(chunk), static_cast<int>(len), static_cast<int>(gen), static_cast<int>(iters));
    if (serve_mode && !model.empty()) return serve(model, static_cast<int>(ctx), static_cast<int>(chunk));
    return usage();
}
