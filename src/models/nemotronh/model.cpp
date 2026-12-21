// src/models/nemotronh/model.cpp - loads a Nemotron-H pack: every weight to the main card, the routed experts with them
// (a layer's blobs one after another, their addresses in a device table), then the context checked against what is left.
#include "models/nemotronh/model.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/log.hpp"
#include "basalt/models/vram_reserve.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/program/flag_rules.hpp"

#include <algorithm>

namespace basalt::models::nemotronh {
namespace {

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
// What the first windows take beside the session's buffers: the kernels' modules and the sampler's buffers.
constexpr uint64_t kModuleRoom = 256ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeMxfp8 = 46;

uint64_t mx8_bytes(int64_t rows, int64_t K) { return (uint64_t) rows * (uint64_t) (K / 128) * 132; }
int64_t pad16(int64_t n) { return (n + 15) / 16 * 16; }

}  // namespace

NemotronhModel::NemotronhModel() = default;

NemotronhModel::~NemotronhModel() {
    for (void* p : dev_) cudaFree(p);
    if (fd_ >= 0) platform::close_fd(fd_);
}

void* NemotronhModel::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (cudaMalloc(&p, std::max<uint64_t>(bytes, 16)) != cudaSuccess) {
        cudaGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

float* NemotronhModel::small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeF32 || t->bytes != floats * 4) {
        err = name + (t ? " is not F32 of " + std::to_string(floats) + " values" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    return static_cast<float*>(p);
}

bool NemotronhModel::mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                         std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeMxfp8 || K % 128 || rows % 16 || t->bytes != mx8_bytes(rows, K)) {
        err = name + (t ? " is not MXFP8 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {static_cast<const uint8_t*>(p), rows, K};
    weight_bytes_ += t->bytes;
    return true;
}

const uint16_t* NemotronhModel::bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file,
                                     std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->type != kTypeBF16 || t->bytes != (uint64_t) rows * K * 2) {
        err = name + (t ? " is not BF16 [" + std::to_string(rows) + "][" + std::to_string(K) + "]" : " is missing");
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    return static_cast<const uint16_t*>(p);
}

bool NemotronhModel::load_drafter(core::LoadPlan& reads, int file, std::string& err) {
    const Geometry& g = pack_.geo;
    const DraftGeometry& d = g.draft;
    auto w = std::make_unique<DraftWeights>();
    const uint64_t before = weight_bytes_;
    const int64_t E = g.n_embd, qd = (int64_t) d.n_head * d.head_dim, kd = (int64_t) d.n_kv * d.head_dim, dyn = 4 * E / d.conv_group;
    w->fc.assign(d.targets.size(), Mx8{});
    for (size_t j = 0; j < d.targets.size(); ++j)
        if (!mx8("dflash.fc." + std::to_string(j), E, E, reads, file, w->fc[j], err)) return false;
    if (!(w->hidden_norm = small("dflash.hidden_norm", (uint64_t) E, reads, file, err)) ||
        !(w->norm = small("dflash.norm", (uint64_t) E, reads, file, err)) ||
        !mx8("dflash.selector.hidden", d.rank, E, reads, file, w->sel_h, err) ||
        !(w->pred = bf16("dflash.selector.pred", g.n_vocab, d.rank, reads, file, err)) ||
        !(w->succ = bf16("dflash.selector.succ", g.n_vocab, d.rank, reads, file, err)))
        return false;
    w->layers.assign((size_t) d.layers, DraftLayer{});
    for (int l = 0; l < d.layers; ++l) {
        DraftLayer& L = w->layers[(size_t) l];
        const std::string b = "dflash.blk." + std::to_string(l) + ".";
        auto S = [&](const char* n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!mx8(b + "attn_q", qd, E, reads, file, L.q, err) || !mx8(b + "attn_k", kd, E, reads, file, L.k, err) ||
            !mx8(b + "attn_v", kd, E, reads, file, L.v, err) || !mx8(b + "attn_output", E, qd, reads, file, L.o, err) ||
            !mx8(b + "ffn_gate", d.n_ff, E, reads, file, L.gate, err) || !mx8(b + "ffn_up", d.n_ff, E, reads, file, L.up, err) ||
            !mx8(b + "ffn_down", E, d.n_ff, reads, file, L.down, err) ||
            !mx8(b + "attn_conv.weight", dyn, E, reads, file, L.conv_a, err) ||
            !mx8(b + "ffn_conv.weight", dyn, E, reads, file, L.conv_f, err) || !(L.attn_norm = S("attn_norm", (uint64_t) E)) ||
            !(L.ffn_norm = S("ffn_norm", (uint64_t) E)) || !(L.q_norm = S("attn_q_norm", (uint64_t) d.head_dim)) ||
            !(L.k_norm = S("attn_k_norm", (uint64_t) d.head_dim)) || !(L.base_a = S("attn_conv.base", (uint64_t) 4 * E)) ||
            !(L.base_f = S("ffn_conv.base", (uint64_t) 4 * E)))
            return false;
    }
    basalt::log::info("basalt nemotronh", "drafter: DFlash 2, %d layers, blocks of %d, %.2f GiB on the card", d.layers, d.block,
                      (double) (weight_bytes_ - before) / (double) kGiB);
    draft_ = std::move(w);
    return true;
}

model::Result NemotronhModel::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                   std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "nemotronh: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "nemotronh: " + err};
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "nemotronh: " + e}; };
    if (req.gpus.cards.size() > 1) return fail("the model runs on one card");
    if (req.sessions > 1) return fail("the model runs one slot");
    cudaGetDevice(&device_);
    diag_dump_ = req.diag_dump;
    prompt_rows_ = req.diag_rows;
    const Geometry& g = pack_.geo;
    desc_.arch = "nemotronh";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    desc_.expert_gate_up_type.assign(pack_.experts.size(), 40);
    desc_.expert_down_type.assign(pack_.experts.size(), 40);
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
    const int64_t E = g.n_embd, V = g.n_vocab;
    const MambaShape& ms = g.mamba;

    if (!(embd_ = bf16("token_embd", V, E, reads, file, err)) || !mx8("output", V, E, reads, file, head_, err) ||
        !(output_norm_ = small("output_norm", (uint64_t) E, reads, file, err)))
        return fail(err);
    if (!pack_.experts.empty() && pack_.experts_range.path != pack_.file.path())
        return fail("the experts section is in another part of the pack");
    const uint64_t blob = expert_blob_bytes(g);
    layers_.assign(g.blocks.size(), LayerWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        LayerWeights& w = layers_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(i) + ".";
        auto S = [&](const char* n, uint64_t f) { return small(b + n, f, reads, file, err); };
        if (!(w.norm = S("norm", (uint64_t) E))) return fail(err);
        if (w.b.kind == Kind::Mamba) {
            if (!mx8(b + "ssm_in", pad16(ms.proj()), E, reads, file, w.in, err) ||
                !mx8(b + "ssm_out", E, ms.inner(), reads, file, w.out, err) ||
                !(w.conv_w = S("ssm_conv", (uint64_t) ms.xbc() * ms.conv)) || !(w.conv_b = S("ssm_conv_bias", (uint64_t) ms.xbc())) ||
                !(w.a_log = S("ssm_a_log", (uint64_t) ms.heads)) || !(w.d = S("ssm_d", (uint64_t) ms.heads)) ||
                !(w.dt_bias = S("ssm_dt_bias", (uint64_t) ms.heads)) || !(w.ssm_norm = S("ssm_norm", (uint64_t) ms.inner())))
                return fail(err);
        } else if (w.b.kind == Kind::Attn) {
            const int64_t qd = (int64_t) g.n_head * g.head_dim, kd = (int64_t) g.n_kv * g.head_dim;
            if (!mx8(b + "attn_qkv", pad16(qd + 2 * kd), E, reads, file, w.in, err) ||
                !mx8(b + "attn_out", E, qd, reads, file, w.out, err))
                return fail(err);
        } else {
            if (!(w.router.w = bf16(b + "moe_router", g.n_expert, E, reads, file, err)) ||
                !(w.router_bias = S("moe_router_bias", (uint64_t) g.n_expert)) ||
                !mx8(b + "shexp_up", g.n_ff_shared, E, reads, file, w.in, err) ||
                !mx8(b + "shexp_down", E, g.n_ff_shared, reads, file, w.out, err))
                return fail(err);
            w.router.rows = g.n_expert, w.router.K = E;
            // the layer's routed experts, one after another as the pack holds them
            const ExpertLayer& el = pack_.experts[(size_t) w.b.index];
            const uint64_t bytes = blob * (uint64_t) g.n_expert;
            uint8_t* base = static_cast<uint8_t*>(device_buf(bytes));
            auto* tab = static_cast<unsigned long long*>(device_buf((uint64_t) g.n_expert * 8));
            if (!base || !tab) return fail("out of device memory loading layer " + std::to_string(i) + "'s experts");
            core::LoadItem it;
            it.file = file;
            it.off = pack_.experts_range.offset + el.offset;
            it.bytes = bytes;
            it.dev = base;
            it.device = device_;
            reads.add(it);
            std::vector<unsigned long long> at((size_t) g.n_expert);
            for (int e = 0; e < g.n_expert; ++e) at[(size_t) e] = (unsigned long long) (uintptr_t) (base + (uint64_t) e * blob);
            if (core::device_copy(tab, at.data(), at.size() * 8, cudaMemcpyHostToDevice) != cudaSuccess)
                return fail("the experts' table did not copy");
            w.experts = tab;
            expert_bytes_ += bytes;
        }
    }

    if (req.draft && g.draft.layers > 0) {
        if (!load_drafter(reads, file, err)) return fail(err);
        window_rows_ = std::clamp(req.spec >= 2 ? req.spec : g.draft.block, 1, g.draft.block);
    }

    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 64 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 64 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    basalt::core::gpu_mem_info(&free_b, &total_b);
    const program::VramReserve reserve =
        program::resolve_vram_reserve(req.vram_reserve_given, req.vram_reserve_mib, models::kNemotronhReserve.mib, 0);
    program::log_vram_reserve("basalt nemotronh", reserve);
    const uint64_t need = session_bytes(g, want, has_drafter()) + kModuleRoom;
    if (need + (uint64_t) reserve.mib * kMiB > free_b)
        return {model::Status::Error,
                core::refuse_settings("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) + " MiB, " +
                                      std::to_string(free_b >> 20) + " MiB available; lower --max-context")};
    ctx_ = want;
    basalt::log::info("basalt nemotronh", "weights: %.2f GiB dense, %.2f GiB of routed experts (NVFP4, all on the card); context "
                      "%lld, fp16 KV, a session %.0f MiB",
                      (double) weight_bytes_ / (double) kGiB, (double) expert_bytes_ / (double) kGiB, (long long) ctx_,
                      (double) session_bytes(g, want, has_drafter()) / 1048576.0);
    return {};
}

model::Result NemotronhModel::attach(const model::LoadRequest&, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    auto s = make_session(*this, err);
    if (!s) return {model::Status::Error, "nemotronh: " + err};
    sessions.push_back(std::move(s));
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    return {};
}

}  // namespace basalt::models::nemotronh
