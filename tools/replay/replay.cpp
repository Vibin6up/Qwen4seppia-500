// CPU-only prompt replay. Drives the request parser, chat template, render cache and tokenizer that
// the server runs before queue admission. Links no CUDA code and reads only GGUF metadata.
#include "core/gguf.h"
#include "models/qwen4/prompt_format.h"
#include "serve/openai.h"
#include "text/chat.h"
#include "text/tokenizer.h"

#include <sys/resource.h>
#include <time.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using namespace seppia;
using Json = nlohmann::ordered_json;

std::int64_t wall_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::int64_t cpu_ns() {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return static_cast<std::int64_t>(t.tv_sec) * 1000000000 + t.tv_nsec;
}

long peak_rss_kib() {
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    return u.ru_maxrss;
}

// Parser messages can quote the invalid bytes they reject.
std::string dump_line(const Json& row) { return row.dump(-1, ' ', false, Json::error_handler_t::replace) + '\n'; }

struct Request {
    Json meta;
    std::string body;
};

std::string from_hex(const std::string& hex) {
    std::string out;
    for (std::size_t i = 0; i + 1 < hex.size(); i += 2) out.push_back(static_cast<char>(std::stoi(hex.substr(i, 2), nullptr, 16)));
    return out;
}

std::vector<Request> read_requests(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path);
    std::vector<Request> out;
    for (std::string line; std::getline(in, line);) {
        if (line.empty()) continue;
        Json row = Json::parse(line);
        Request r;
        r.body = row.contains("body_hex") ? from_hex(row["body_hex"].get<std::string>()) : row["body"].get<std::string>();
        row.erase("body");
        row.erase("body_hex");
        r.meta = std::move(row);
        out.push_back(std::move(r));
    }
    return out;
}

struct Arm {
    std::string name;
    bool cached = false;
    bool fast = false;
};

struct Outcome {
    std::vector<int32_t> ids;
    std::string error;
    std::int64_t json_ns = 0;
    std::int64_t request_ns = 0;
    std::int64_t cpu_ns = 0;
#if REPLAY_STATS
    text::PromptStats stats;
#endif
};

Outcome run_one(const text::ChatFormat& fmt, const std::string& body, int max_model_len) {
    Outcome out;
#if REPLAY_STATS
    text::set_prompt_stats(&out.stats);
#endif
    const auto c0 = cpu_ns();
    const auto t0 = wall_ns();
    auto t1 = t0;
    try {
        // Same calls as serve/chat.cpp: parse the body, then parse_request renders and encodes.
        const Json json = Json::parse(body);
        t1 = wall_ns();
        serve::ChatRequest request = serve::parse_request(json, fmt, max_model_len);
        out.request_ns = wall_ns() - t1;
        out.cpu_ns = cpu_ns() - c0;
        out.ids = std::move(request.prompt_ids);
    } catch (const std::exception& e) {
        if (t1 == t0) t1 = wall_ns();
        out.request_ns = wall_ns() - t1;
        out.cpu_ns = cpu_ns() - c0;
        out.error = e.what();
    }
    out.json_ns = t1 - t0;
#if REPLAY_STATS
    text::set_prompt_stats(nullptr);
#endif
    return out;
}

[[maybe_unused]] std::size_t decoded_bytes(const text::Tokenizer& tok, const std::vector<int32_t>& ids, std::size_t count) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < count; ++i) n += tok.token_bytes_view(ids[i]).size();
    return n;
}

text::ChatFormat load_format(const std::string& gguf) {
    const gguf::File file{std::filesystem::path(gguf)};
    return text::ChatFormat::from_gguf(file, models::qwen4::chat_dialect());
}

text::ChatFormat clone_format(const text::ChatFormat& fmt, const std::string& chat_template) {
    return text::ChatFormat::from_parts(text::Tokenizer(fmt.tokenizer()), chat_template, models::qwen4::chat_dialect());
}

int encode_lines(const std::string& gguf, const std::string& input, const std::string& output, bool fast) {
    auto tok = text::Tokenizer::load(gguf);
#if REPLAY_FAST
    tok.set_fast_encode(fast);
#else
    if (fast) throw std::runtime_error("this build has no fast encoder");
#endif
    std::ifstream in(input);
    std::ofstream out(output);
    if (!in || !out) throw std::runtime_error("cannot open --encode files");
    for (std::string line; std::getline(in, line);) {
        const auto text = Json::parse(line).get<std::string>();
        out << Json(tok.encode(text, true)).dump() << '\n';
    }
    return 0;
}

int usage() {
    std::cerr << "replay --gguf FILE --requests IN.jsonl --out OUT.jsonl [--arms fresh,cached,fast-fresh,fast-cached]\n"
                 "       [--entries 4] [--reps 5] [--ctx 262144] [--dump-ids IDS.jsonl]\n"
                 "replay --gguf FILE --encode TEXTS.jsonl --out IDS.jsonl [--fast]\n";
    return 2;
}

int run(int argc, char** argv) {
    std::string gguf, requests_path, out_path, encode_path, dump_path, arms_arg = "fresh,cached";
    std::size_t entries = 4;
    int reps = 5;
    int ctx = 262144;
    bool fast = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        if (a == "--fast") {
            fast = true;
            continue;
        }
        if (i + 1 >= argc) return usage();
        const std::string v = argv[++i];
        if (a == "--gguf") gguf = v;
        else if (a == "--requests") requests_path = v;
        else if (a == "--out") out_path = v;
        else if (a == "--encode") encode_path = v;
        else if (a == "--dump-ids") dump_path = v;
        else if (a == "--arms") arms_arg = v;
        else if (a == "--entries") entries = std::stoul(v);
        else if (a == "--reps") reps = std::stoi(v);
        else if (a == "--ctx") ctx = std::stoi(v);
        else return usage();
    }
    if (gguf.empty() || out_path.empty() || (requests_path.empty() == encode_path.empty())) return usage();
    if (!encode_path.empty()) return encode_lines(gguf, encode_path, out_path, fast);

    std::vector<Arm> arms;
    for (std::size_t b = 0; b <= arms_arg.size();) {
        const std::size_t e = std::min(arms_arg.find(',', b), arms_arg.size());
        const std::string name = arms_arg.substr(b, e - b);
        if (name != "fresh" && name != "cached" && name != "fast-fresh" && name != "fast-cached") return usage();
        arms.push_back({name, name.ends_with("cached"), name.starts_with("fast")});
        b = e + 1;
    }
#if !REPLAY_FAST
    for (const Arm& a : arms) if (a.fast) throw std::runtime_error("this build has no fast encoder");
#endif
#if !REPLAY_STATS
    if (entries != 4) throw std::runtime_error("the shipped build always keeps four entries");
#endif

    std::string chat_template;
    {
        const gguf::File file{std::filesystem::path(gguf)};
        chat_template = std::string(file.kv_string("tokenizer.chat_template").value_or(""));
    }
    setenv("SEPPIA_FAST_PROMPT", "0", 1);
    const text::ChatFormat base = load_format(gguf);
    const std::vector<Request> requests = read_requests(requests_path);
    std::ofstream out(out_path);
    if (!out) throw std::runtime_error("cannot write " + out_path);

    // Reference: every prompt encoded in full by the baseline tokenizer with nothing cached.
    std::vector<Outcome> reference;
    for (const Request& r : requests) {
#if REPLAY_STATS
        base.configure_prompt_cache(0);
        reference.push_back(run_one(base, r.body, ctx));
#else
        const auto fmt = clone_format(base, chat_template);
        reference.push_back(run_one(fmt, r.body, ctx));
#endif
    }
    if (!dump_path.empty()) {
        std::ofstream dump(dump_path);
        for (std::size_t i = 0; i < requests.size(); ++i) {
            dump << dump_line(Json{{"seq", i}, {"class", requests[i].meta.value("class", "")}, {"error", reference[i].error},
                         {"ids", reference[i].ids}});
        }
        if (!dump) throw std::runtime_error("cannot write " + dump_path);
    }

    std::size_t mismatches = 0;
    for (int rep = 0; rep < reps; ++rep) {
        for (std::size_t a = 0; a < arms.size(); ++a) {
            const Arm& arm = arms[(a + static_cast<std::size_t>(rep)) % arms.size()];  // rotate the order
            // A new formatter per arm and repetition, so no state crosses arms.
            setenv("SEPPIA_FAST_PROMPT", arm.fast ? "1" : "0", 1);
            auto fmt = std::make_unique<text::ChatFormat>(clone_format(base, chat_template));
#if REPLAY_STATS
            fmt->configure_prompt_cache(arm.cached ? entries : 0);
#endif
            for (std::size_t i = 0; i < requests.size(); ++i) {
#if !REPLAY_STATS
                if (!arm.cached) fmt = std::make_unique<text::ChatFormat>(clone_format(base, chat_template));
#endif
                const Outcome got = run_one(*fmt, requests[i].body, ctx);
                const Outcome& want = reference[i];
                const bool same = got.ids == want.ids && got.error == want.error;
                Json row = requests[i].meta;
                row["seq"] = i;
                row["arm"] = arm.name;
                row["rep"] = rep;
                row["body_bytes"] = requests[i].body.size();
                row["error"] = got.error;
                row["tokens"] = got.ids.size();
                row["json_ns"] = got.json_ns;
                row["request_ns"] = got.request_ns;
                row["cpu_ns"] = got.cpu_ns;
                bool boundary = true;
#if REPLAY_STATS
                const text::PromptStats& s = got.stats;
                if (got.error.empty()) {
                    // Reused ids must cover exactly the reused bytes and stop on a reference token.
                    boundary = s.tokens == want.ids.size() && s.reused_tokens <= want.ids.size() &&
                               decoded_bytes(fmt->tokenizer(), want.ids, s.reused_tokens) == s.reused_bytes &&
                               decoded_bytes(fmt->tokenizer(), want.ids, want.ids.size()) == s.text_bytes &&
                               (s.reused_tokens == 0 || s.exact_hit ||
                                fmt->tokenizer().is_added(want.ids[s.reused_tokens - 1]));
                }
                row["text_bytes"] = s.text_bytes;
                row["common_bytes"] = s.common_bytes;
                row["reused_bytes"] = s.reused_bytes;
                row["encoded_bytes"] = s.encoded_bytes;
                row["reused_tokens"] = s.reused_tokens;
                row["entries"] = s.entries;
                row["retained_bytes"] = s.retained_bytes;
                row["exact_hit"] = s.exact_hit;
                row["replaced"] = s.replaced;
                row["evicted"] = s.evicted;
                row["normalize_ns"] = s.normalize_ns;
                row["template_ns"] = s.template_ns;
                row["lookup_ns"] = s.lookup_ns;
                row["encode_ns"] = s.encode_ns;
                row["insert_ns"] = s.insert_ns;
#endif
                row["ids_match"] = same;
                row["boundary_ok"] = boundary;
                row["peak_rss_kib"] = peak_rss_kib();
                out << dump_line(row);
                if (!same || !boundary) {
                    ++mismatches;
                    std::cerr << "MISMATCH arm=" << arm.name << " seq=" << i << " ids=" << same
                              << " boundary=" << boundary << '\n';
                }
            }
        }
    }
    out.flush();
    if (!out) throw std::runtime_error("cannot write " + out_path);
    std::cerr << requests.size() << " requests, " << arms.size() << " arms, " << reps << " reps, " << mismatches
              << " mismatches\n";
    return mismatches == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "replay: " << e.what() << '\n';
        return 2;
    }
}
