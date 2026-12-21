// src/models/nemotronh/pack.cpp - reads the Nemotron-H pack's meta section.
#include "models/nemotronh/pack.hpp"

#include <sstream>

namespace basalt::models::nemotronh {
namespace {

using core::Json;

constexpr int kTypeNvfp4 = 40;
constexpr int kAttnHeadDim = 128;
constexpr int kAttnMaxGroup = 16;   // query heads a key head serves at most (the shared attention's)

}  // namespace

uint64_t expert_blob_bytes(const Geometry& g) {
    return (uint64_t) g.n_ff_exp * (uint64_t) (g.n_embd / 64) * 36 + (uint64_t) g.n_embd * (uint64_t) (g.n_ff_exp / 64) * 36 + 16;
}

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "nemotronh") {
        err = path + ": not a nemotronh pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    std::string missing;
    auto k = [&](const std::string& s) {
        const Json* j = kv->get("nemotronh." + s);
        if (!j && missing.empty()) missing = "nemotronh." + s;
        return j;
    };
    auto num = [&](const std::string& s) {
        const Json* j = k(s);
        return j && j->is_number() ? j->num() : 0.0;
    };
    Geometry& g = p.geo;
    if (const Json* j = k("layer_pattern"); j && j->is_string()) g.pattern = j->s;
    g.n_embd = (int) num("embedding_length");
    g.n_vocab = (int) num("vocab_size");
    g.context_length = (int64_t) num("context_length");
    g.eps = (float) num("attention.layer_norm_rms_epsilon");
    g.n_head = (int) num("attention.head_count");
    g.n_kv = (int) num("attention.head_count_kv");
    g.head_dim = (int) num("attention.key_length");
    g.mamba.heads = (int) num("ssm.head_count");
    g.mamba.head_dim = (int) num("ssm.head_length");
    g.mamba.groups = (int) num("ssm.group_count");
    g.mamba.state = (int) num("ssm.state_size");
    g.mamba.conv = (int) num("ssm.conv_kernel");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_ff_shared = (int) num("expert_shared_feed_forward_length");
    g.routed_scale = (float) num("expert_weights_scale");
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    int counts[3] = {0, 0, 0};
    for (size_t i = 0; i < g.pattern.size(); ++i) {
        const char c = g.pattern[i];
        if (c != 'M' && c != '*' && c != 'E') {
            err = path + ": layer pattern: layer " + std::to_string(i) + " is '" + c + "' (M, * or E)";
            return false;
        }
        const Kind kind = c == 'M' ? Kind::Mamba : c == '*' ? Kind::Attn : Kind::Moe;
        g.blocks.push_back({kind, counts[(int) kind]++});
    }
    const bool attn_ok = g.count(Kind::Attn) == 0 ||
                         (g.head_dim == kAttnHeadDim && g.n_kv > 0 && g.n_head % g.n_kv == 0 && g.n_head / g.n_kv <= kAttnMaxGroup);
    const bool mamba_ok = g.count(Kind::Mamba) == 0 || (mamba_supported(g.mamba) && g.mamba.inner() % 128 == 0);
    const bool moe_ok = g.count(Kind::Moe) == 0 ||
                        (g.n_expert > 0 && g.n_expert % 32 == 0 && g.n_expert <= 512 && g.n_used > 0 && g.n_used <= kMaxSlots &&
                         g.n_used <= g.n_expert && g.n_ff_exp > 0 && g.n_ff_exp % 64 == 0 && g.n_ff_shared > 0 &&
                         g.n_ff_shared % 128 == 0);
    if (g.blocks.empty() || g.n_embd <= 0 || g.n_embd % 128 || g.n_embd > 8192 || g.n_vocab <= 0 || g.n_vocab % 16 || !attn_ok ||
        !mamba_ok || !moe_ok) {
        err = path + ": a Nemotron-H geometry this engine does not run";
        return false;
    }
    if (kv->get("nemotronh.dflash.block_count")) {   // the drafter (tools/convert/checkpoint_nemotronh.py --drafter)
        DraftGeometry& d = g.draft;
        d.layers = (int) num("dflash.block_count");
        d.block = (int) num("dflash.block_size");
        d.mask_id = (int) num("dflash.mask_token_id");
        if (const Json* j = k("dflash.target_layers"); j && j->is_array())
            for (const Json& t : j->items) d.targets.push_back((int) t.num());
        const int conv_kernel = (int) num("dflash.conv_kernel");
        d.conv_group = (int) num("dflash.conv_group");
        d.rank = (int) num("dflash.selector_rank");
        d.top_k = (int) num("dflash.selector_top_k");
        d.window = (int) num("dflash.sliding_window");
        d.causal = num("dflash.causal") != 0.0;
        d.n_head = (int) num("dflash.attention.head_count");
        d.n_kv = (int) num("dflash.attention.head_count_kv");
        d.head_dim = (int) num("dflash.attention.key_length");
        d.n_ff = (int) num("dflash.feed_forward_length");
        d.rope_base = (float) num("dflash.rope.freq_base");
        d.eps = (float) num("dflash.attention.layer_norm_rms_epsilon");
        if (!missing.empty()) {
            err = path + ": meta.gguf_kv lacks " + missing;
            return false;
        }
        bool targets_ok = !d.targets.empty() && (int) d.targets.size() <= kMaxDraftTaps;
        for (size_t j = 0; targets_ok && j < d.targets.size(); ++j)
            targets_ok = d.targets[j] >= (j ? d.targets[j - 1] + 1 : 0) && d.targets[j] + 1 < (int) g.blocks.size();
        if (d.layers < 1 || d.layers > 16 || d.block < 2 || d.block > kRows || d.mask_id < 0 || d.mask_id >= g.n_vocab || !targets_ok ||
            conv_kernel != 2 || d.conv_group < 1 || g.n_embd % d.conv_group || (4 * g.n_embd / d.conv_group) % 16 ||
            d.head_dim != kAttnHeadDim || d.n_kv < 1 || d.n_head % d.n_kv || d.n_head / d.n_kv > kAttnMaxGroup || d.n_ff < 128 ||
            d.n_ff % 128 || d.rank < 16 || d.rank % 16 || d.top_k < 1 || d.top_k > 64 || d.window < 1 || d.rope_base <= 0.f ||
            d.eps <= 0.f) {
            err = path + ": a drafter this engine does not run (rising target layers before the last, heads of 128, two-tap "
                  "convolutions, blocks of at most " + std::to_string(kRows) + " rows)";
            return false;
        }
    }
    const core::ModelFile::Section* sec = p.file.find("gguf");
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        if (!sec || !t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }

    const int n_moe = g.count(Kind::Moe);
    p.experts.assign((size_t) n_moe, ExpertLayer{});
    if (n_moe == 0) return true;
    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    std::vector<bool> seen((size_t) n_moe, false);
    const uint64_t blob = expert_blob_bytes(g);
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long l, gu, dt;
        unsigned long long off, by;
        if (!(ls >> l >> gu >> dt >> off >> by) || l < 0 || l >= n_moe || seen[(size_t) l] || gu != kTypeNvfp4 || dt != kTypeNvfp4 ||
            by != blob || off + by * (uint64_t) g.n_expert > p.experts_range.bytes) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        p.experts[(size_t) l] = {off, by};
        seen[(size_t) l] = true;
    }
    for (int l = 0; l < n_moe; ++l)
        if (!seen[(size_t) l]) {
            err = "experts.layout lists no experts for layer " + std::to_string(l);
            return false;
        }
    return true;
}

}  // namespace basalt::models::nemotronh
