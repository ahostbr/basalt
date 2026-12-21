// tests/models/nemotronh/forward_test.cpp - the model end to end on a pack against tools/nemotronh_reference.py: the
// greedy tokens of a prompt, the last prompt row's logits, the same bits when the window runs again, the prompt read as
// a prompt, and a window whose first rows alone are kept.
//
//   nemotronh_forward_test PACK TOKENS EXPECTED [LOGITS.npy]
// TOKENS: the prompt's ids, comma-separated. EXPECTED: the reference's greedy ids after it (at least 5). LOGITS.npy: the
// reference's --logits-out (fp32 [rows][vocab]; its last row is compared). On a pack of random weights the reference
// runs with --engine-act: a float activation there picks other tokens than its q8_1 codes. Needs a GPU; exits 77
// without one or without the arguments.
// BASALT_NEMOTRONH_DRAFT=N: the pack's drafter is loaded, and N tokens after the prompt come once a row a window and
// once from windows of drafts (the drafts whose chances' product stays above each of a few floors): the same tokens,
// and each run's speed and kept drafts. BASALT_NEMOTRONH_DRAFT_ROWS=R: windows of at most R rows.
#include "models/nemotronh/adapter.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace basalt;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

std::vector<int32_t> ids(const char* csv) {   // the ids, or @FILE holding them
    std::vector<int32_t> v;
    std::stringstream in;
    if (csv[0] == '@') in << std::ifstream(csv + 1).rdbuf();
    else in << csv;
    std::string item;
    while (std::getline(in, item, ','))
        if (!item.empty()) v.push_back((int32_t) std::atoi(item.c_str()));
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (argc < 4 || cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: PACK TOKENS EXPECTED [LOGITS.npy] not given, or no GPU\n");
        return 77;
    }
    const std::vector<int32_t> prompt = ids(argv[2]), want = ids(argv[3]);
    const int n = (int) prompt.size();
    if (n < 2 || want.size() < 5) {
        std::fprintf(stderr, "a prompt of 2 tokens and 5 expected tokens at least\n");
        return 1;
    }
    const std::unique_ptr<model::ModelAdapter> a = models::nemotronh::make_adapter();
    model::LoadRequest req;
    req.paths = {argv[1]};
    req.max_context = 1024;
    if (const char* ctx = std::getenv("BASALT_NEMOTRONH_CONTEXT")) req.max_context = std::atoll(ctx);
    req.sessions = 1;
    if (const char* dir = std::getenv("BASALT_NEMOTRONH_DUMP")) req.diag_dump = dir;   // the stream before each layer
    const int draft_tokens = std::getenv("BASALT_NEMOTRONH_DRAFT") ? std::atoi(std::getenv("BASALT_NEMOTRONH_DRAFT")) : 0;
    req.draft = draft_tokens > 0;
    if (const char* rows = std::getenv("BASALT_NEMOTRONH_DRAFT_ROWS")) req.spec = std::atoi(rows);   // a window's rows at most
    if (const char* rows = std::getenv("BASALT_NEMOTRONH_PROMPT_ROWS")) req.diag_rows = std::atoi(rows);   // a prompt read's rows
    model::Started started;
    if (const model::Result e = a->start(req, started); !e.ok()) {
        std::fprintf(stderr, "start: %s\n", e.message.c_str());
        return 1;
    }
    model::ModelSession& s = *started.sessions.front();
    if (const model::Result e = s.prepare(); !e.ok()) {
        std::fprintf(stderr, "session: %s\n", e.message.c_str());
        return 1;
    }
    const int64_t nv = started.model->desc().n_vocab;
    const auto window = [&](const int32_t* tokens, int count, int64_t pos, int32_t* next, std::vector<float>* logits,
                            int32_t* rows) {
        model::DecodeRequest r;
        r.tokens = tokens, r.n_tokens = count, r.pos = pos, r.next_token = next, r.row_tokens = rows;
        if (logits) logits->resize((size_t) nv), r.logits = logits->data();
        if (const model::Result e = s.decode_window(r); !e.ok()) {
            std::fprintf(stderr, "decode: %s\n", e.message.c_str());
            std::exit(1);
        }
    };
    const auto greedy = [&](int32_t first, int64_t pos, int count) {   // the picks after `first` at pos, one row a window
        std::vector<int32_t> out;
        int32_t tok = first;
        for (int i = 0; i < count; ++i) {
            int32_t next = -1;
            window(&tok, 1, pos + i, &next, nullptr, nullptr);
            out.push_back(next);
            tok = next;
        }
        return out;
    };
    const auto same = [&](const std::vector<int32_t>& got, size_t from) {
        for (size_t i = 0; i < got.size(); ++i)
            if (from + i >= want.size() || got[i] != want[from + i]) return false;
        return true;
    };

    int32_t next = -1;
    std::vector<float> first, again;
    const auto p0 = std::chrono::steady_clock::now();
    window(prompt.data(), n, 0, &next, &first, nullptr);
    const double ps = std::chrono::duration<double>(std::chrono::steady_clock::now() - p0).count();
    std::printf("     the prompt's %d rows in %.3f s: %.0f tok/s\n", n, ps, n / ps);
    check(next == want[0], "the prompt's last row picks " + std::to_string(want[0]) + " (got " + std::to_string(next) + ")");
    const std::vector<int32_t> run = greedy(next, n, (int) want.size() - 1);
    int agree = 0;
    while (agree < (int) run.size() && run[(size_t) agree] == want[(size_t) agree + 1]) ++agree;
    check(agree == (int) run.size(),
          "greedy: " + std::to_string(agree) + " of " + std::to_string(run.size()) + " tokens after it as the reference");
    std::string ids;
    for (int32_t t : run) ids += (ids.empty() ? "" : ",") + std::to_string(t);
    std::printf("     greedy ids: %s\n", ids.c_str());
    if (const char* more = std::getenv("BASALT_NEMOTRONH_TIME")) {   // N more one-row windows, timed
        const int count = std::atoi(more);
        const auto t0 = std::chrono::steady_clock::now();
        const std::vector<int32_t> timed = greedy(run.back(), n + (int64_t) run.size(), count);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::printf("     %d one-row windows in %.3f s: %.1f tok/s\n", count, s, count / s);
        std::string tids;
        for (int32_t t : timed) tids += (tids.empty() ? "" : ",") + std::to_string(t);
        std::printf("     timed ids: %s\n", tids.c_str());
    }

    std::vector<float> ref;   // the reference's last row, when given
    if (argc > 4) {
        std::ifstream f(argv[4], std::ios::binary | std::ios::ate);
        const std::streamoff size = f ? (std::streamoff) f.tellg() : 0;
        if (size < (std::streamoff) (nv * 4)) {
            check(false, std::string("reading ") + argv[4]);
        } else {
            ref.resize((size_t) nv);
            f.seekg(size - (std::streamoff) (nv * 4));
            f.read((char*) ref.data(), (std::streamsize) (nv * 4));
            double worst = 0.0, scale = 0.0;
            for (int64_t i = 0; i < nv; ++i) {
                worst = std::max(worst, (double) std::fabs(first[(size_t) i] - ref[(size_t) i]));
                scale = std::max(scale, (double) std::fabs(ref[(size_t) i]));
            }
            const auto top5 = [nv](const std::vector<float>& v) {
                std::vector<int32_t> ix((size_t) nv);
                for (int64_t i = 0; i < nv; ++i) ix[(size_t) i] = (int32_t) i;
                std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](int32_t a, int32_t b) { return v[(size_t) a] > v[(size_t) b]; });
                ix.resize(5);
                return ix;
            };
            std::printf("     logits: max abs diff %.4g against a largest of %.4g\n", worst, scale);
            // the activations' rounding moves a row's logits by about 6 % of the largest on the release's weights
            check(worst <= 0.075 * scale, "the last prompt row's logits within 7.5 % of the reference's largest");
            // in the reference's order, but for neighbours the reference itself holds closer than that distance
            const std::vector<int32_t> te = top5(first), tr = top5(ref);
            bool order = true;
            for (size_t i = 0; i < 5; ++i)
                order = order && (te[i] == tr[i] || std::fabs(ref[(size_t) te[i]] - ref[(size_t) tr[i]]) <= worst);
            check(order, "its five likeliest tokens in the reference's order");
        }
    }

    int32_t n3 = -1;
    window(prompt.data(), n, 0, &n3, &again, nullptr);
    check(n3 == next && std::memcmp(first.data(), again.data(), first.size() * sizeof(float)) == 0,
          "the window again from position 0: the same logits bits");

    // the prompt read as a prompt, its last token a window
    {
        model::PrefillRequest p;
        p.tokens = prompt.data(), p.n_tokens = n - 1, p.pos = 0, p.total_tokens = n - 1;
        const auto q0 = std::chrono::steady_clock::now();
        const model::Result e = s.prefill_chunk(p);
        const double qs = std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
        std::printf("     the prompt's first %d rows as a prompt in %.3f s: %.0f tok/s\n", n - 1, qs, (n - 1) / qs);
        check(e.ok(), "the prompt's first rows as a prompt" + (e.ok() ? std::string() : ": " + e.message));
        int32_t n4 = -1;
        std::vector<float> after;
        window(&prompt[(size_t) n - 1], 1, n - 1, &n4, &after, nullptr);
        // a chunk's products read bf16 rows where a window's read q8_1 codes: the same pick, and the logits nearer the
        // reference's than the 7.5 % a window's are held to
        const bool bits = std::memcmp(first.data(), after.data(), first.size() * sizeof(float)) == 0;
        float gap = 0.f, top = 0.f;
        for (size_t i = 0; i < first.size(); ++i)
            gap = std::fmax(gap, std::fabs(first[i] - after[i])), top = std::fmax(top, std::fabs(first[i]));
        std::printf("     its last row's logits: %.4f of %.2f from the windows'\n", gap, top);
        float from_ref = 0.f, ref_top = 0.f;
        for (size_t i = 0; i < ref.size(); ++i)
            from_ref = std::fmax(from_ref, std::fabs(after[i] - ref[i])), ref_top = std::fmax(ref_top, std::fabs(ref[i]));
        if (!ref.empty()) std::printf("     and %.4f from the reference's\n", from_ref);
        check(n4 == next && (bits || ref.empty() || from_ref <= 0.075f * ref_top),
              bits ? "its last row after them: the same logits bits"
                   : "its last row after them: the same pick, the logits within 7.5 % of the reference's largest");
        const std::vector<int32_t> tail = greedy(n4, n, (int) run.size());
        int kept = 0;
        while (kept < (int) run.size() && tail[(size_t) kept] == run[(size_t) kept]) ++kept;
        std::printf("     %d of %d tokens after it as after the windows\n", kept, (int) run.size());
        std::string tids;
        for (int32_t x : tail) tids += (tids.empty() ? "" : ",") + std::to_string(x);
        std::printf("     ids after the prompt read: %s\n", tids.c_str());
        check(bits ? kept == (int) run.size() : kept >= 1, bits ? "and the same tokens after it" : "and the same token after it");
    }

    // a window of four rows whose first two are kept: the rows after it start from the state those two left
    {
        int32_t n5 = -1;
        window(prompt.data(), n, 0, &n5, nullptr, nullptr);
        const int32_t rows[4] = {want[0], want[1], want[0], want[0]};
        int32_t picks[4] = {-1, -1, -1, -1};
        window(rows, 4, n, nullptr, nullptr, picks);
        check(picks[0] == want[1] && picks[1] == want[2], "a four-row window's first two rows pick as the reference");
        check(same(greedy(want[2], n + 2, 2), 3), "two of its rows kept: the next two tokens as the reference");
    }
    if (draft_tokens > 0) {
        const int W = s.max_window();
        check(W > 1, "the pack's drafter is loaded: windows of " + std::to_string(W) + " rows");
        using clock = std::chrono::steady_clock;
        const auto secs = [](clock::time_point a) { return std::chrono::duration<double>(clock::now() - a).count(); };
        int32_t t0 = -1;
        window(prompt.data(), n, 0, &t0, nullptr, nullptr);
        auto at = clock::now();
        std::vector<int32_t> plain = greedy(t0, n, draft_tokens);
        const double plain_s = secs(at);
        std::printf("     %d tokens a row a window (the drafter's context kept): %.1f tok/s\n", draft_tokens, draft_tokens / plain_s);
        for (const float floor : {0.0f, 0.1f, 0.25f, 0.5f, 0.75f}) {
            window(prompt.data(), n, 0, &t0, nullptr, nullptr);
            std::vector<int32_t> out;
            int32_t tok = t0;
            int64_t pos = n;
            int windows = 0, offered = 0, tried = 0, kept = 0, by_row[16] = {}, row_n[16] = {};
            double draft_s = 0.0;
            at = clock::now();
            while ((int) out.size() < draft_tokens) {
                int32_t d_ids[16], rows[16], toks[16];
                float d_conf[16];
                int nd = 0;
                const auto d0 = clock::now();
                const model::Result b = s.draft_begin(tok, pos, W - 1);
                const model::Result e = b.ok() ? s.draft_end(d_ids, d_conf, W - 1, nd, {}) : b;
                draft_s += secs(d0);
                if (!e.ok()) {
                    check(false, "the drafter: " + e.message);
                    break;
                }
                int use = 0;
                for (float p = 1.0f; use < nd; ++use)
                    if ((p *= d_conf[use]) < floor) break;
                toks[0] = tok;
                std::copy(d_ids, d_ids + use, toks + 1);
                window(toks, use + 1, pos, nullptr, nullptr, rows);
                int a = 0;
                while (a < use && rows[a] == toks[a + 1]) ++a;
                for (int i = 0; i < use; ++i) ++row_n[i], by_row[i] += i < a;
                out.insert(out.end(), rows, rows + a + 1);
                tok = rows[a], pos += a + 1;
                ++windows, offered += nd, tried += use, kept += a;
            }
            const double run_s = secs(at);
            out.resize(std::min(out.size(), plain.size()));
            const bool equal = out.size() == plain.size() && std::equal(out.begin(), out.end(), plain.begin());
            std::string rowsum;
            for (int i = 0; i < W - 1 && row_n[i]; ++i) rowsum += " " + std::to_string(by_row[i]) + "/" + std::to_string(row_n[i]);
            std::printf("     floor %.2f: %.1f tok/s, %d windows, %d drafts offered, %d verified, %d kept (by row:%s), drafter %.2f ms a "
                        "block\n", floor, draft_tokens / run_s, windows, offered, tried, kept, rowsum.c_str(),
                        1e3 * draft_s / std::max(1, windows));
            check(equal, "drafted windows at floor " + std::to_string(floor) + ": the same tokens as a row a window");
        }
    }
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
