// src/models/nemotronh/session.cpp - a Nemotron-H session: decode windows of up to kRows rows through the layers (a Mamba2
// mixer, an attention or a mixture of experts each), the prompt as the same windows, and the recurrent state a window may
// take back.
//
// A window reads the kept Mamba2 states and convolution histories and leaves its own end state beside them, with every
// row's convolution inputs and scan operands. The next call's position says how many of the window's rows were kept:
// all of them takes the window's end state, fewer runs the recorded rows again over the kept state.
//
// With the pack's DFlash 2 drafter (LoadRequest::draft): every window's rows leave the drafter's context in the session's
// rings, the residual after each target layer through its block of the feature projection, summed, normed and keyed per
// drafter layer at the row's position. A draft is one block after the last kept token: the token and mask tokens through
// the drafter's layers (spec/dflash2_block.hpp), the rows scored by the model's head, the selector's path through each
// row's candidates. A window verifies drafts as its rows: they change the speed only.
//
// A long prompt goes in chunks of kPromptRows rows instead: each layer's weights widened to BF16 for the chunk (exact for
// MXFP8 and NVFP4) and its products on the BF16 tensor cores through cuBLAS, the routed experts each over the rows that
// chose it. The rows are bf16 there, not a window's q8_1 codes, so a chunk's rows are near a window's, not its bits.
#include "models/nemotronh/model.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/device_take.hpp"
#include "basalt/core/graph.hpp"
#include "basalt/core/head_draws.hpp"
#include "basalt/core/window_sync.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/router.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/platform/cublas_library.hpp"
#include "basalt/spec/dflash2_block.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <map>
#include <set>
#include <stdexcept>

namespace basalt::models::nemotronh {
namespace bk = basalt::kernels;
namespace {

constexpr int kStage = 4;          // staging slots: a window's tokens wait in one until its copy ran
constexpr int kSlot = 5 * kRows;   // a slot: the tokens, the positions, the positions as [row][3]
constexpr int kTypeNvfp4 = 40;
constexpr float kNoCap = 0x1p64f;  // the gateless expert's cap, far above any activation: c tanh(u / c) is u
constexpr int kPromptRows = 8192;      // a prompt chunk's rows
constexpr int kPromptMin = 512;        // a prompt's last rows under this go as windows (a chunk widens every weight)
constexpr int kPromptAttnRows = 64;    // a chunk's rows one attention launch takes
constexpr int kPromptRingRows = 256;   // a chunk's rows one launch keys for the drafter
constexpr int kExpertBatch = 16;       // routed experts widened at a time
constexpr size_t kBlasWorkspace = 32ull << 20;

int64_t pad16(int64_t n) { return (n + 15) / 16 * 16; }

// A diagnostic start (LoadRequest::diag_dump): n floats of device memory to DIR/x_<pos0>_<i>.f32, the stream before
// layer i of the window at pos0 (i = the layer count: after the last).
void dump_rows(const std::string& dir, const float* d, size_t n, int i, int64_t pos0, cudaStream_t st) {
    if (dir.empty()) return;
    std::vector<float> h(n);
    cudaStreamSynchronize(st);
    cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost);
    char name[64];
    std::snprintf(name, sizeof name, "/x_%lld_%02d.f32", (long long) pos0, i);
    if (FILE* f = std::fopen((dir + name).c_str(), "wb")) {
        std::fwrite(h.data(), 4, n, f);
        std::fclose(f);
    }
}

bk::NativeExpertLayout expert_layout(const Geometry& g) {
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeNvfp4, kTypeNvfp4, g.n_embd, g.n_ff_exp);
    bk::native_expert_gateless(L, kNoCap);
    return L;
}

// The session's device buffers.
struct Bufs {
    int32_t *tok = nullptr, *pos = nullptr, *pos3 = nullptr, *pick = nullptr;
    float *x = nullptr, *hn = nullptr, *prod = nullptr, *upd = nullptr, *logits = nullptr, *lp = nullptr;
    void* hq = nullptr;
    // Mamba2: the kept states and the window's, the convolution histories, a window's recorded rows
    float *gs = nullptr, *gs_win = nullptr, *gconv = nullptr, *rec_conv = nullptr, *rec_in = nullptr, *rec_dtd = nullptr;
    float *y = nullptr, *gn = nullptr;
    void* gq = nullptr;
    // attention
    float *q = nullptr, *ao = nullptr, *attn_scr = nullptr;
    void* aq = nullptr;
    std::vector<uint16_t*> kc, vc;
    // experts
    float *rlog = nullptr, *rw = nullptr, *ex_rows = nullptr;
    int32_t *ids = nullptr, *ex_start = nullptr, *ex_ng = nullptr, *ex_dst = nullptr, *ex_tok = nullptr;
    unsigned long long* ex_ptr = nullptr;
    void *shq = nullptr, *ex_scr = nullptr;
};

// The drafter's buffers: a window's taps and their commit, a block's pass and its drafts, the session's rings.
struct DraftBufs {
    float *acc = nullptr, *tmp = nullptr, *cn = nullptr, *ck = nullptr, *cv = nullptr;   // [kRows][E] thrice, [kRows][kv]
    void* cq = nullptr;                    // q8_1 rows of a tap, then of the context's normed rows
    spec::dflash2::Scratch<float> s;       // a block; s.h holds the gate's product
    float* up = nullptr;                   // [block][ff] the up product
    void* act = nullptr;                   // q8_1 rows of a product's input [block][max(E, q, ff)]
    float *hraw = nullptr, *sel = nullptr, *lp = nullptr, *lp_scratch = nullptr, *pairs = nullptr;
    int32_t *tok = nullptr, *bpos = nullptr, *ids = nullptr;
    float* conf = nullptr;
    std::vector<uint16_t*> rk, rv;         // [layer] fp16 [cells][n_kv][hd], position p in cell p % cells
    int64_t cells = 0;                     // the window and a block past it
};

template <class Take>
void lay_draft(const Geometry& g, DraftBufs& d, Take&& take) {
    auto F = [&](int64_t floats) { return (float*) take((size_t) floats * 4); };
    auto I = [&](int64_t ints) { return (int32_t*) take((size_t) ints * 4); };
    const DraftGeometry& dg = g.draft;
    const int64_t E = g.n_embd, R = kRows, B = dg.block, V = g.n_vocab;
    const int64_t qd = (int64_t) dg.n_head * dg.head_dim, kd = (int64_t) dg.n_kv * dg.head_dim;
    d.cells = (int64_t) dg.window + 64;
    d.acc = F(R * E), d.tmp = F(R * E), d.cn = F(R * E), d.ck = F(R * kd), d.cv = F(R * kd);
    d.cq = take(bk::native_q8_1_bytes((int) E, (int) R));
    d.s.x = F(B * E), d.s.xn = F(B * E), d.s.dyn = F(B * 4 * E / dg.conv_group), d.s.bh = F(B * E), d.s.tmp = F(B * E);
    d.s.bq = F(B * qd), d.s.bqo = F(B * qd), d.s.bao = F(B * qd), d.s.bk = F(B * kd), d.s.bv = F(B * kd);
    d.s.battn = F((int64_t) bk::gqa_decode_scratch_floats(d.cells, (int) B, dg.n_head, dg.head_dim));
    d.s.h = F(B * dg.n_ff), d.up = F(B * dg.n_ff);
    d.act = take(bk::native_q8_1_bytes((int) std::max<int64_t>({E, qd, dg.n_ff}), (int) B));
    d.hraw = F(B * V), d.sel = F(B * dg.rank);
    d.lp = F(B * bk::kLogprobStride), d.lp_scratch = F((int64_t) bk::row_logprobs_scratch_floats((int) B, (int) V));
    d.pairs = F((int64_t) bk::candidate_path_pair_floats((int) B, dg.top_k));
    d.tok = I(B), d.bpos = I(B * 3), d.ids = I(B), d.conf = F(B);
    d.s.bpos = d.bpos;
    d.rk.assign((size_t) dg.layers, nullptr), d.rv.assign((size_t) dg.layers, nullptr);
    for (int l = 0; l < dg.layers; ++l) {
        d.rk[(size_t) l] = (uint16_t*) take((size_t) (d.cells * kd) * 2);
        d.rv[(size_t) l] = (uint16_t*) take((size_t) (d.cells * kd) * 2);
    }
}

spec::dflash2::Shape draft_shape(const Geometry& g) {
    const DraftGeometry& d = g.draft;
    spec::dflash2::Shape sh;
    sh.H = g.n_embd;
    sh.n_head = d.n_head, sh.n_kv = d.n_kv, sh.head_dim = d.head_dim;
    sh.conv_group = d.conv_group;
    sh.ld_dyn = 4 * (int64_t) g.n_embd / d.conv_group;
    sh.window = d.window;
    sh.causal = d.causal;
    sh.eps = d.eps;
    sh.rope = spec::dflash2::block_rope(d.head_dim, d.rope_base);
    return sh;
}

// The drafter's products (spec/dflash2_block.hpp's Ops): MXFP8 rows against the q8_1 codes of their inputs, as the model's.
struct DraftOps {
    const DraftWeights& w;
    const DraftGeometry& d;
    int E;
    float *xn, *up;
    void* abuf;
    void* s;

    using Kind = spec::dflash2::Kind;
    spec::dflash2::LayerVecs layer(int l) const {
        const DraftLayer& L = w.layers[(size_t) l];
        return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
    }
    int ff() const { return d.n_ff; }
    static void mul(const Mx8& m, const void* a, float* y, int R, void* s) {
        bk::native_mxfp8_mmvq(m.w, a, y, (int) m.K, (int) m.rows, R, s);
    }
    const void* norm(Kind, int, float* x, const float* nw, int R) {
        residual_norm(x, nullptr, nullptr, nullptr, 0, nw, d.eps, R, E, xn, abuf, s);
        return abuf;
    }
    // the MLP's activation is the gate's and the up's products themselves (swiglu leaves them)
    const void* act(Kind k, int, const float* x, int cols, int R) {
        if (k == Kind::Down) bk::native_swiglu_quantize_q8_1(x, up, abuf, cols, R, s);
        else bk::native_quantize_q8_1(x, abuf, cols, R, s);
        return abuf;
    }
    void prod(Kind k, int l, const void* a, float* y, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        mul(k == Kind::ConvA ? L.conv_a : k == Kind::ConvF ? L.conv_f : k == Kind::O ? L.o : L.down, a, y, R, s);
    }
    void qkv(int l, const float*, const void* a, float* q, float* k, float* v, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        mul(L.q, a, q, R, s);
        kv(l, a, k, v, R);
    }
    void swiglu(int l, const float*, const void* a, float* h, int R) {
        const DraftLayer& L = w.layers[(size_t) l];
        bk::native_mxfp8_mmvq_pair(L.gate.w, L.up.w, a, h, up, E, d.n_ff, R, s);
    }
    void kv(int l, const void* a, float* k, float* v, int n) {
        const DraftLayer& L = w.layers[(size_t) l];
        bk::native_mxfp8_mmvq_pair(L.k.w, L.v.w, a, k, v, E, (int) L.k.rows, n, s);
    }
};

// Every buffer through `take` (bytes -> device memory), in one order for the count and for the session.
template <class Take>
void lay(const Geometry& g, int64_t ctx, Bufs& b, Take&& take) {
    auto F = [&](int64_t floats) { return (float*) take((size_t) floats * 4); };
    auto I = [&](int64_t ints) { return (int32_t*) take((size_t) ints * 4); };
    const int64_t E = g.n_embd, R = kRows, V = g.n_vocab;
    const MambaShape& ms = g.mamba;
    const int n_mamba = g.count(Kind::Mamba), n_attn = g.count(Kind::Attn), n_moe = g.count(Kind::Moe);
    const int64_t qd = (int64_t) g.n_head * g.head_dim, kd = (int64_t) g.n_kv * g.head_dim;
    int64_t ld = 16;
    if (n_mamba) ld = std::max(ld, pad16(ms.proj()));
    if (n_attn) ld = std::max(ld, pad16(qd + 2 * kd));
    if (n_moe) ld = std::max<int64_t>(ld, g.n_ff_shared);
    b.tok = I(R), b.pos = I(R), b.pos3 = I(R * 3), b.pick = I(48);
    b.x = F(R * E), b.hn = F(R * E), b.prod = F(R * ld), b.upd = F(R * E);
    b.hq = take(bk::native_q8_1_bytes((int) E, (int) R));
    b.logits = F(R * V);
    b.lp = F((int64_t) bk::row_logprobs_scratch_floats((int) R, (int) V) + R * bk::kLogprobStride);
    if (n_mamba) {
        const int64_t sf = (int64_t) ms.heads * ms.head_dim * ms.state;
        b.gs = F(n_mamba * sf), b.gs_win = F(n_mamba * sf);
        b.gconv = F((int64_t) n_mamba * (ms.conv - 1) * ms.xbc());
        b.rec_conv = F(n_mamba * R * ms.xbc()), b.rec_in = F(n_mamba * R * ms.xbc());
        b.rec_dtd = F(n_mamba * R * 2 * ms.heads);
        b.y = F(R * ms.inner()), b.gn = F(R * ms.inner());
        b.gq = take(bk::native_q8_1_bytes(ms.inner(), (int) R));
    }
    if (n_attn) {
        b.q = F(R * qd), b.ao = F(R * qd);
        b.aq = take(bk::native_q8_1_bytes((int) qd, (int) R));
        b.attn_scr = F((int64_t) bk::gqa_decode_scratch_floats(ctx, (int) R, g.n_head, g.head_dim));
        b.kc.assign((size_t) n_attn, nullptr), b.vc.assign((size_t) n_attn, nullptr);
        for (int i = 0; i < n_attn; ++i) {
            b.kc[(size_t) i] = (uint16_t*) take((size_t) (ctx * kd) * 2);
            b.vc[(size_t) i] = (uint16_t*) take((size_t) (ctx * kd) * 2);
        }
    }
    if (n_moe) {
        const int64_t pairs = R * g.n_used;
        b.rlog = F(R * g.n_expert), b.rw = F(pairs), b.ids = I(pairs);
        b.shq = take(bk::native_q8_1_bytes(g.n_ff_shared, (int) R));
        b.ex_ptr = (unsigned long long*) take((size_t) pairs * 8);
        b.ex_start = I(pairs + 2), b.ex_ng = I(1), b.ex_dst = I(pairs), b.ex_tok = I(pairs);
        b.ex_scr = take(bk::native_expert_scratch_bytes(expert_layout(g), pairs));
        b.ex_rows = F(pairs * E);
    }
}

// A prompt chunk's buffers.
struct PromptBufs {
    int32_t *tok = nullptr, *pos = nullptr, *pos3 = nullptr;
    float *x = nullptr, *hn = nullptr, *upd = nullptr;
    float* prod = nullptr;      // a projection's rows; the routed experts' up products [pairs][ff]
    uint16_t* hb = nullptr;     // a product's input rows as bf16
    uint16_t* wd = nullptr;     // a projection widened
    void* blas_ws = nullptr;
    float *conv = nullptr, *in = nullptr, *dtd = nullptr, *y = nullptr, *gn = nullptr;
    float *q = nullptr, *attn_scr = nullptr;
    // experts: the router's choices, the pairs sorted by expert, their rows
    float *rlog = nullptr, *rw = nullptr, *e = nullptr;
    int32_t *ids = nullptr, *bounds = nullptr, *stok = nullptr, *sdst = nullptr, *sexp = nullptr, *at = nullptr;
    void* sort_scr = nullptr;
    uint16_t *xg = nullptr, *hh = nullptr, *wup = nullptr, *wdn = nullptr;
    // the drafter's context
    float *acc = nullptr, *tmp = nullptr, *cn = nullptr, *ck = nullptr, *cv = nullptr;
};

template <class Take>
void lay_prompt(const Geometry& g, int64_t ctx, bool drafter, PromptBufs& p, Take&& take) {
    auto F = [&](int64_t floats) { return (float*) take((size_t) floats * 4); };
    auto I = [&](int64_t ints) { return (int32_t*) take((size_t) ints * 4); };
    auto H = [&](int64_t halves) { return (uint16_t*) take((size_t) halves * 2); };
    const int64_t E = g.n_embd, C = kPromptRows, pairs = C * g.n_used;
    const MambaShape& ms = g.mamba;
    const int n_mamba = g.count(Kind::Mamba), n_attn = g.count(Kind::Attn), n_moe = g.count(Kind::Moe);
    const int64_t qd = (int64_t) g.n_head * g.head_dim, kd = (int64_t) g.n_kv * g.head_dim;
    int64_t ld = 16, wide = E, wmax = drafter ? E * E : 16;
    if (n_mamba) ld = std::max(ld, pad16(ms.proj())), wide = std::max<int64_t>(wide, ms.inner()), wmax = std::max({wmax, pad16(ms.proj()) * E, E * ms.inner()});
    if (n_attn) ld = std::max(ld, pad16(qd + 2 * kd)), wide = std::max(wide, qd), wmax = std::max({wmax, pad16(qd + 2 * kd) * E, E * qd});
    if (n_moe) ld = std::max<int64_t>(ld, g.n_ff_shared), wide = std::max<int64_t>(wide, g.n_ff_shared), wmax = std::max(wmax, g.n_ff_shared * E);
    p.tok = I(C), p.pos = I(C), p.pos3 = I(C * 3);
    p.x = F(C * E), p.hn = F(C * E), p.upd = F(C * E);
    p.prod = F(std::max(C * ld, n_moe ? pairs * g.n_ff_exp : 0));
    p.hb = H(C * wide), p.wd = H(wmax);
    p.blas_ws = take(kBlasWorkspace);
    if (n_mamba) {
        p.conv = F(C * ms.xbc()), p.in = F(C * ms.xbc()), p.dtd = F(C * 2 * ms.heads);
        p.y = F(C * ms.inner()), p.gn = F(C * ms.inner());
    }
    if (n_attn) {
        p.q = F(C * qd);
        p.attn_scr = F((int64_t) bk::gqa_decode_scratch_floats(ctx, kPromptAttnRows, g.n_head, g.head_dim));
    }
    if (n_moe) {
        p.rlog = F(C * g.n_expert), p.rw = F(pairs), p.ids = I(pairs);
        p.bounds = I(g.n_expert + 1), p.stok = I(pairs), p.sdst = I(pairs), p.sexp = I(pairs), p.at = I(pairs);
        p.sort_scr = take(bk::moe_sort_scratch((int) pairs, g.n_expert));
        p.xg = H(pairs * E), p.hh = H(pairs * g.n_ff_exp), p.e = F(pairs * E);
        p.wup = H((int64_t) kExpertBatch * g.n_ff_exp * E), p.wdn = H((int64_t) kExpertBatch * g.n_ff_exp * E);
    }
    if (drafter) {
        const int64_t dkd = (int64_t) g.draft.n_kv * g.draft.head_dim;
        p.acc = F(C * E), p.tmp = F(C * E), p.cn = F(C * E);
        p.ck = F(kPromptRingRows * dkd), p.cv = F(kPromptRingRows * dkd);
    }
}

class Session final : public model::ModelSession {
public:
    explicit Session(NemotronhModel& m) : m_(m), g_(m.geo()) {}
    ~Session() override {
        if (stream_) cudaStreamSynchronize(stream_);
        for (void* p : bufs_) cudaFree(p);
        if (io_h_) cudaFreeHost(io_h_);
        if (draft_h_) cudaFreeHost(draft_h_);
        if (prompt_h_) cudaFreeHost(prompt_h_);
        if (blas_) cublasDestroy((cublasHandle_t) blas_);
        for (cudaEvent_t e : stage_ev_)
            if (e) cudaEventDestroy(e);
        if (stream_) cudaStreamDestroy(stream_);
    }

    bool init(std::string& err);

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result copy_logits(int row, float* out) override;
    int max_window() const override { return m_.window_rows(); }
    bool copy_drafts() const override { return max_window() > 1; }
    model::Result draft_begin(int32_t anchor, int64_t pos, int n) override;
    model::Result draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed& need) override;
    std::string info_words() const override { return "kv=fp16"; }

private:
    model::Result stale() const {
        return {model::Status::Error, "nemotronh: the last window failed; the conversation starts again from position 0"};
    }
    bool settle(int64_t pos, std::string& err);
    void stage(const int32_t* tokens, int rows, int64_t pos0);
    void forward(const int32_t* tokens, int rows, int64_t pos0, int head);
    void body(int rows, int64_t pos0, int head, int64_t keys);
    int64_t keys_of(int64_t last) const;
    bool run(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err);
    const int32_t* draw(const model::DecodeRequest& r, int t0, int rows, std::string& err);
    bool chunks_ready();
    void chunk(const int32_t* tokens, int rows, int64_t pos0);
    void gemm(const uint16_t* w, int n_out, int K, const uint16_t* x, int rows, float* y);
    void dense(const Mx8& m, const uint16_t* x, int rows, float* y);

    NemotronhModel& m_;
    const Geometry& g_;
    Bufs b_;
    bk::NativeExpertLayout L_;
    std::vector<void*> bufs_;
    cudaStream_t stream_ = nullptr;
    cudaEvent_t stage_ev_[kStage] = {};
    int32_t* io_h_ = nullptr;     // pinned: kStage slots of [tokens kRows | positions kRows | positions [kRows][3]], then the picks
    int32_t* pick_h_ = nullptr;
    // the drafter: its buffers, the positions its rings hold (from .. end), its last block's drafts
    DraftBufs db_;
    spec::dflash2::Shape dshape_;
    int32_t* draft_h_ = nullptr;  // pinned: a block's tokens [kRows], its positions [kRows][3], the drafts [kRows], their chances
    // a prompt chunk: its buffers, its staging (tokens, positions, positions [row][3], the experts' bounds), cuBLAS
    PromptBufs p_;
    int32_t* prompt_h_ = nullptr;
    void* blas_ = nullptr;
    bool blas_tried_ = false;
    int64_t ring_from_ = 0, ring_end_ = 0;
    int pending_ = 0;
    std::map<uint64_t, core::CapturedGraph> dgraphs_;   // a block's pass by its rows and drafts
    std::set<uint64_t> ddirect_, dnocapture_;
    int stage_next_ = 0;
    // the last window: where it began, its rows (0: settled), whether its scan wrote the kept states themselves
    int64_t win_pos_ = 0;
    int win_rows_ = 0;
    bool win_inplace_ = false;
    bool stale_ = false;
    std::map<uint64_t, core::CapturedGraph> graphs_;   // by window shape: the keys' bound, head rows, rows
    std::set<uint64_t> direct_, nocapture_;            // shapes that ran direct once; shapes whose graph found no memory
    int head_rows_ = 0;
    core::HeadDraws draws_;
    int32_t* d_hist_ = nullptr;
    size_t d_hist_len_ = 0;
    int history_len_ = 0;
    bk::SamplerParams sampling_;
};

bool Session::init(std::string& err) {
    if (cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking) != cudaSuccess) {
        err = "cannot create the session's stream";
        return false;
    }
    for (cudaEvent_t& e : stage_ev_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create an event";
            return false;
        }
    bool ok = true;
    lay(g_, m_.context(), b_, [&](size_t bytes) { return core::device_take(bufs_, bytes, ok); });
    if (m_.has_drafter()) {
        lay_draft(g_, db_, [&](size_t bytes) { return core::device_take(bufs_, bytes, ok); });
        dshape_ = draft_shape(g_);
    }
    lay_prompt(g_, m_.context(), m_.has_drafter(), p_, [&](size_t bytes) { return core::device_take(bufs_, bytes, ok); });
    if (!ok) {
        cudaGetLastError();
        err = "out of device memory for the session";
        return false;
    }
    if (g_.count(Kind::Moe)) L_ = expert_layout(g_);
    void* h = nullptr;
    if (cudaHostAlloc(&h, ((size_t) 5 * kPromptRows + g_.n_expert + 1) * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the prompt's staging";
        return false;
    }
    prompt_h_ = (int32_t*) h;
    if (cudaHostAlloc(&h, ((size_t) kStage * kSlot + 32) * 4, cudaHostAllocDefault) != cudaSuccess) {
        err = "cannot pin the staging";
        return false;
    }
    io_h_ = (int32_t*) h;
    pick_h_ = io_h_ + (size_t) kStage * kSlot;
    if (m_.has_drafter()) {
        if (cudaHostAlloc(&h, (size_t) 6 * kRows * 4, cudaHostAllocDefault) != cudaSuccess) {
            err = "cannot pin the drafter's staging";
            return false;
        }
        draft_h_ = (int32_t*) h;
    }
    draws_.init(g_.n_vocab, [this](size_t bytes) {
        bool k = true;
        return core::device_take(bufs_, bytes, k);
    });
    if (cudaStreamSynchronize(stream_) != cudaSuccess) {
        err = "the session's setup failed";
        return false;
    }
    return true;
}

// The last window's first rows (the position says how many) into the kept states and the convolution histories.
bool Session::settle(int64_t pos, std::string& err) {
    const MambaShape& ms = g_.mamba;
    const int n_mamba = g_.count(Kind::Mamba);
    const size_t sf = (size_t) ms.heads * ms.head_dim * ms.state;
    if (pos == 0) {   // a new conversation
        win_rows_ = 0;
        win_pos_ = 0;
        if (n_mamba) {
            cudaMemsetAsync(b_.gs, 0, (size_t) n_mamba * sf * 4, stream_);
            cudaMemsetAsync(b_.gconv, 0, (size_t) n_mamba * (ms.conv - 1) * ms.xbc() * 4, stream_);
        }
        return true;
    }
    if (win_rows_ == 0) {
        if (pos != win_pos_) {
            err = "position " + std::to_string((long long) pos) + " is not where the conversation stands (" +
                  std::to_string((long long) win_pos_) + ")";
            return false;
        }
        return true;
    }
    const int64_t kept = pos - win_pos_;
    if (kept < 1 || kept > win_rows_ || (win_inplace_ && kept != win_rows_)) {
        err = "position " + std::to_string((long long) pos) + " is not reachable from the last window";
        return false;
    }
    const int n = (int) kept;
    if (n_mamba) {
        const int64_t xbc = ms.xbc();
        if (win_inplace_) {
        } else if (n == win_rows_) {
            cudaMemcpyAsync(b_.gs, b_.gs_win, (size_t) n_mamba * sf * 4, cudaMemcpyDeviceToDevice, stream_);
        } else {
            for (const LayerWeights& w : m_.layers())
                if (w.b.kind == Kind::Mamba) {
                    const size_t l = (size_t) w.b.index;
                    mamba_scan(b_.rec_conv + l * kRows * xbc, b_.rec_dtd + l * kRows * 2 * ms.heads, w.d, b_.gs + l * sf,
                               b_.gs + l * sf, n, ms, nullptr, stream_);
                }
        }
        mamba_conv_commit(b_.rec_in, (int64_t) kRows * xbc, b_.gconv, n_mamba, n, ms, stream_);
    }
    win_pos_ = pos;
    win_rows_ = 0;
    return true;
}

void Session::stage(const int32_t* tokens, int rows, int64_t pos0) {
    const int s = stage_next_;
    stage_next_ = (s + 1) % kStage;
    cudaEventSynchronize(stage_ev_[s]);   // the slot's last copy ran
    int32_t* h = io_h_ + (size_t) s * kSlot;
    int32_t* h3 = h + 2 * kRows;
    for (int r = 0; r < rows; ++r) h[r] = tokens[r], h[kRows + r] = h3[r * 3] = h3[r * 3 + 1] = h3[r * 3 + 2] = (int32_t) (pos0 + r);
    cudaMemcpyAsync(b_.tok, h, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(b_.pos, h + kRows, (size_t) rows * 4, cudaMemcpyHostToDevice, stream_);
    if (m_.has_drafter()) cudaMemcpyAsync(b_.pos3, h3, (size_t) rows * 12, cudaMemcpyHostToDevice, stream_);
    cudaEventRecord(stage_ev_[s], stream_);
}

// The bound on the keys a window's attention reads, in steps that keep the graphs few.
int64_t Session::keys_of(int64_t last) const {
    int64_t k = 1024;
    while (k < last + 1) k <<= 1;
    return std::min<int64_t>(k, m_.context());
}

// A window of `rows` rows at pos0, its logits of the last `head` rows: its graph by shape, launched after its staging. A
// shape's first window runs direct, as does every window of a diagnostic start.
void Session::forward(const int32_t* tokens, int rows, int64_t pos0, int head) {
    stage(tokens, rows, pos0);
    const int64_t keys = keys_of(pos0 + rows - 1);
    const uint64_t key = ((uint64_t) keys << 16) | ((uint64_t) head << 8) | (uint64_t) rows;
    const bk::PdlScope pdl(true, true);
    std::string err;
    const auto it = graphs_.find(key);
    if (it != graphs_.end()) {
        if (!it->second.launch(stream_, err)) throw std::runtime_error(err);
    } else if (!m_.diag_dump().empty() || direct_.insert(key).second || nocapture_.count(key) != 0) {
        body(rows, pos0, head, keys);
    } else {
        core::CapturedGraph gr;
        bool ok = gr.begin(stream_, err);
        if (ok) {
            body(rows, pos0, head, keys);
            ok = gr.end(stream_, err) && gr.launch(stream_, err);
        }
        if (ok) {
            graphs_.emplace(key, std::move(gr));
        } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran
            (void) cudaGetLastError();
            graphs_.clear();
            nocapture_.insert(key);
            body(rows, pos0, head, keys);
        } else {
            throw std::runtime_error(err);
        }
    }
    win_pos_ = pos0;
    win_rows_ = rows;
    win_inplace_ = rows == 1;
    // the rings hold the window's rows: a new conversation or a jump leaves only these
    if (pos0 == 0 || pos0 > ring_end_ || pos0 < ring_from_) ring_from_ = pos0;
    ring_end_ = pos0 + rows;
}

// The layers and the head over the staged rows. Nothing here depends on pos0 but the diagnostic dump's file names: the
// positions are device data, so a graph of it serves every window of its shape.
void Session::body(int rows, int64_t pos0, int head, int64_t keys) {
    const int E = g_.n_embd, k = g_.n_used;
    const MambaShape& ms = g_.mamba;
    const int64_t xbc = ms.xbc(), ctx = m_.context();
    const size_t sf = (size_t) ms.heads * ms.head_dim * ms.state;
    const int qd = g_.n_head * g_.head_dim;
    void* const st = stream_;
    const bool inplace = rows == 1;   // a row alone is kept or the conversation starts again: its scan writes the kept states
    embed_rows(m_.embedding(), b_.tok, rows, E, b_.x, st);
    // a mixer's update waits for the next layer's norm, which adds it in the same launch
    const float *upd = nullptr, *e = nullptr, *ew = nullptr;
    const DraftGeometry& dg = g_.draft;
    const bool drafts = m_.has_drafter();
    size_t tap = 0;
    for (const LayerWeights& w : m_.layers()) {
        const int li = (int) (&w - m_.layers().data());
        residual_norm(b_.x, upd, e, ew, k, w.norm, g_.eps, rows, E, b_.hn, b_.hq, st);
        dump_rows(m_.diag_dump(), b_.x, (size_t) rows * E, li, pos0, stream_);
        if (drafts && tap < dg.targets.size() && dg.targets[tap] + 1 == li) {   // the stream after a target layer
            bk::native_quantize_q8_1(b_.x, db_.cq, E, rows, st);
            bk::native_mxfp8_mmvq(m_.drafter().fc[tap].w, db_.cq, tap ? db_.tmp : db_.acc, E, E, rows, st);
            if (tap) bk::add_scaled(db_.acc, db_.tmp, nullptr, (int64_t) rows * E, st);
            ++tap;
        }
        upd = b_.upd, e = nullptr, ew = nullptr;
        const size_t l = (size_t) w.b.index;
        const int ld = (int) w.in.rows;
        if (w.b.kind == Kind::Mamba) {
            float* conv = b_.rec_conv + l * kRows * xbc;
            float* dtd = b_.rec_dtd + l * kRows * 2 * ms.heads;
            bk::native_mxfp8_mmvq(w.in.w, b_.hq, b_.prod, E, ld, rows, st);
            mamba_conv_prep(b_.prod, ld, w.conv_w, w.conv_b, b_.gconv + l * (ms.conv - 1) * xbc, w.a_log, w.dt_bias, rows, ms,
                            conv, b_.rec_in + l * kRows * xbc, dtd, st);
            mamba_scan(conv, dtd, w.d, b_.gs + l * sf, (inplace ? b_.gs : b_.gs_win) + l * sf, rows, ms, b_.y, st);
            mamba_gate_norm(b_.y, b_.prod, ld, w.ssm_norm, g_.eps, rows, ms, b_.gn, b_.gq, st);
            bk::native_mxfp8_mmvq(w.out.w, b_.gq, b_.upd, ms.inner(), E, rows, st);
        } else if (w.b.kind == Kind::Attn) {
            bk::native_mxfp8_mmvq(w.in.w, b_.hq, b_.prod, E, ld, rows, st);
            attn_split(b_.prod, ld, b_.pos, rows, g_.n_head, g_.n_kv, g_.head_dim, ctx, b_.q, b_.kc[l], b_.vc[l], st);
            bk::GqaWindowSeg seg;
            seg.k_cache = b_.kc[l], seg.v_cache = b_.vc[l];
            seg.pos0 = pos0, seg.T = rows, seg.hi = pos0 + rows;
            seg.window = ctx, seg.cap = ctx;
            seg.causal = true;
            seg.pos_dev = b_.pos;
            bk::gqa_window_attn_segs(b_.q, g_.n_head, g_.n_kv, g_.head_dim, &seg, 1, b_.attn_scr, keys, b_.ao, st);
            bk::native_quantize_q8_1(b_.ao, b_.aq, qd, rows, st);
            bk::native_mxfp8_mmvq(w.out.w, b_.aq, b_.upd, qd, E, rows, st);
        } else {
            bk::RouterArgs ra;
            ra.n_expert = g_.n_expert, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
            bk::router_bf16(b_.hn, w.router.w, w.router_bias, rows, ra, b_.rlog, b_.ids, b_.rw, st);
            // the shared expert, then the routed ones grouped by expert
            bk::native_mxfp8_mmvq(w.in.w, b_.hq, b_.prod, E, g_.n_ff_shared, rows, st);
            relu2_q8_1(b_.prod, nullptr, b_.shq, (int64_t) rows * g_.n_ff_shared, st);
            bk::native_mxfp8_mmvq(w.out.w, b_.shq, b_.upd, g_.n_ff_shared, E, rows, st);
            bk::moe_plan(b_.ids, rows, k, g_.n_expert, w.experts, b_.ex_ptr, b_.ex_start, b_.ex_ng, b_.ex_dst, b_.ex_tok, st);
            const int pairs = rows * k;
            bk::native_expert_grouped(L_, b_.ex_ptr, b_.ex_start, b_.ex_ng, b_.ex_dst, b_.ex_tok, std::min(pairs, g_.n_expert),
                                      pairs, b_.hq, b_.ex_scr, b_.ex_rows, st);
            e = b_.ex_rows, ew = b_.rw;
        }
    }
    residual_norm(b_.x, upd, e, ew, k, m_.output_norm(), g_.eps, rows, E, b_.hn, b_.hq, st);
    dump_rows(m_.diag_dump(), b_.x, (size_t) rows * E, (int) m_.layers().size(), pos0, stream_);
    if (head > 0)
        bk::native_mxfp8_mmvq(m_.head().w, (const uint8_t*) b_.hq + (size_t) (rows - head) * bk::native_q8_1_bytes(E, 1), b_.logits,
                              E, g_.n_vocab, head, st);
    if (drafts) {   // the rows' context into the rings at their positions (device data, as the window's)
        const DraftWeights& dw = m_.drafter();
        residual_norm(db_.acc, nullptr, nullptr, nullptr, 0, dw.hidden_norm, dg.eps, rows, E, db_.cn, db_.cq, st);
        DraftOps ops{dw, dg, E, nullptr, nullptr, nullptr, st};
        spec::dflash2::context_layers(ops, dg.layers, dshape_, db_.cq, db_.ck, db_.cv, b_.pos3, rows, db_.rk.data(), db_.rv.data(),
                                      pos0, db_.cells, stream_, b_.pos3);
    }
}

// cuBLAS for the prompt's chunks, opened at the first one; without it a prompt goes as windows.
bool Session::chunks_ready() {
    if (!blas_tried_) {
        blas_tried_ = true;
        cublasHandle_t h = nullptr;
        if (platform::cublas_library().loaded && cublasCreate(&h) == CUBLAS_STATUS_SUCCESS) {
            cublasSetMathMode(h, CUBLAS_DEFAULT_MATH);
            blas_ = h;
        }
    }
    return blas_ != nullptr;
}

// y [rows][n_out] = x [rows][K] times w [n_out][K], both bf16, summed in fp32.
void Session::gemm(const uint16_t* w, int n_out, int K, const uint16_t* x, int rows, float* y) {
    const float one = 1.f, zero = 0.f;
    const cublasStatus_t e = cublasGemmEx((cublasHandle_t) blas_, CUBLAS_OP_T, CUBLAS_OP_N, n_out, rows, K, &one, w, CUDA_R_16BF, K,
                                          x, CUDA_R_16BF, K, &zero, y, CUDA_R_32F, n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    if (e != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("a prompt chunk's product: cuBLAS status " + std::to_string((int) e));
}

void Session::dense(const Mx8& m, const uint16_t* x, int rows, float* y) {
    mx8_to_bf16(m.w, m.rows, (int) m.K, p_.wd, stream_);
    gemm(p_.wd, (int) m.rows, (int) m.K, x, rows, y);
}

// `rows` rows of a prompt at pos0 through the layers at once (no logits); the session stands settled after them.
void Session::chunk(const int32_t* tokens, int rows, int64_t pos0) {
    const int E = g_.n_embd, k = g_.n_used, T = rows, C = kPromptRows;
    const MambaShape& ms = g_.mamba;
    const int64_t xbc = ms.xbc(), ctx = m_.context();
    const size_t sf = (size_t) ms.heads * ms.head_dim * ms.state;
    const int qd = g_.n_head * g_.head_dim, ff = g_.n_ff_exp, ffs = g_.n_ff_shared, NE = g_.n_expert;
    void* const st = stream_;
    const DraftGeometry& dg = g_.draft;
    const bool drafts = m_.has_drafter();
    if (cudaStreamSynchronize(stream_) != cudaSuccess) throw std::runtime_error("the rows before the chunk failed");
    int32_t* h = prompt_h_;
    int32_t* bounds = h + 5 * C;
    for (int r = 0; r < T; ++r) h[r] = tokens[r], h[C + r] = h[2 * C + r * 3] = h[2 * C + r * 3 + 1] = h[2 * C + r * 3 + 2] = (int32_t) (pos0 + r);
    cudaMemcpyAsync(p_.tok, h, (size_t) T * 4, cudaMemcpyHostToDevice, stream_);
    cudaMemcpyAsync(p_.pos, h + C, (size_t) T * 4, cudaMemcpyHostToDevice, stream_);
    if (drafts) cudaMemcpyAsync(p_.pos3, h + 2 * C, (size_t) T * 12, cudaMemcpyHostToDevice, stream_);
    cublasSetStream((cublasHandle_t) blas_, stream_);
    cublasSetWorkspace((cublasHandle_t) blas_, p_.blas_ws, kBlasWorkspace);

    embed_rows(m_.embedding(), p_.tok, T, E, p_.x, st);
    const float* upd = nullptr;
    size_t tap = 0;
    for (const LayerWeights& w : m_.layers()) {
        const int li = (int) (&w - m_.layers().data());
        residual_norm(p_.x, upd, nullptr, nullptr, 0, w.norm, g_.eps, T, E, p_.hn, nullptr, st);
        if (drafts && tap < dg.targets.size() && dg.targets[tap] + 1 == li) {   // the stream after a target layer
            rows_to_bf16(p_.x, E, nullptr, T, E, p_.hb, st);
            dense(m_.drafter().fc[tap], p_.hb, T, tap ? p_.tmp : p_.acc);
            if (tap) bk::add_scaled(p_.acc, p_.tmp, nullptr, (int64_t) T * E, st);
            ++tap;
        }
        rows_to_bf16(p_.hn, E, nullptr, T, E, p_.hb, st);
        upd = p_.upd;
        const size_t l = (size_t) w.b.index;
        const int ld = (int) w.in.rows;
        if (w.b.kind == Kind::Mamba) {
            float* hist = b_.gconv + l * (ms.conv - 1) * xbc;
            dense(w.in, p_.hb, T, p_.prod);
            mamba_conv_prep(p_.prod, ld, w.conv_w, w.conv_b, hist, w.a_log, w.dt_bias, T, ms, p_.conv, p_.in, p_.dtd, st);
            mamba_scan(p_.conv, p_.dtd, w.d, b_.gs + l * sf, b_.gs + l * sf, T, ms, p_.y, st);
            mamba_conv_commit(p_.in, 0, hist, 1, T, ms, st);
            mamba_gate_norm(p_.y, p_.prod, ld, w.ssm_norm, g_.eps, T, ms, p_.gn, nullptr, st);
            rows_to_bf16(p_.gn, ms.inner(), nullptr, T, ms.inner(), p_.hb, st);
            dense(w.out, p_.hb, T, p_.upd);
        } else if (w.b.kind == Kind::Attn) {
            dense(w.in, p_.hb, T, p_.prod);
            attn_split(p_.prod, ld, p_.pos, T, g_.n_head, g_.n_kv, g_.head_dim, ctx, p_.q, b_.kc[l], b_.vc[l], st);
            for (int r0 = 0; r0 < T; r0 += kPromptAttnRows) {
                const int n = std::min(kPromptAttnRows, T - r0);
                bk::GqaWindowSeg seg;
                seg.k_cache = b_.kc[l], seg.v_cache = b_.vc[l];
                seg.pos0 = pos0 + r0, seg.T = n, seg.hi = pos0 + r0 + n;
                seg.window = ctx, seg.cap = ctx;
                seg.causal = true;
                bk::gqa_window_attn_segs(p_.q + (size_t) r0 * qd, g_.n_head, g_.n_kv, g_.head_dim, &seg, 1, p_.attn_scr,
                                         keys_of(pos0 + r0 + n - 1), nullptr, st, false, p_.hb + (size_t) r0 * qd);
            }
            dense(w.out, p_.hb, T, p_.upd);
        } else {
            bk::RouterArgs ra;
            ra.n_expert = NE, ra.n_embd = E, ra.k = k, ra.weight_scale = g_.routed_scale, ra.gate = bk::RouterGate::Sigmoid;
            bk::router_bf16(p_.hn, w.router.w, w.router_bias, T, ra, p_.rlog, p_.ids, p_.rw, st);
            // the shared expert
            dense(w.in, p_.hb, T, p_.prod);
            relu2_bf16(p_.prod, T, ffs, nullptr, nullptr, 0, p_.hb, st);
            dense(w.out, p_.hb, T, p_.upd);
            // the routed ones: the pairs sorted by expert, each expert's rows through its two matrices
            bk::moe_sort(p_.ids, T, k, NE, p_.sort_scr, p_.bounds, p_.stok, p_.sdst, p_.sexp, st);
            cudaMemcpyAsync(bounds, p_.bounds, (size_t) (NE + 1) * 4, cudaMemcpyDeviceToHost, stream_);
            if (cudaStreamSynchronize(stream_) != cudaSuccess) throw std::runtime_error("a prompt chunk's router failed");
            const int pairs = bounds[NE];
            if (pairs != T * k) throw std::runtime_error("a prompt chunk's router left pairs out");
            rows_to_bf16(p_.hn, E, p_.stok, pairs, E, p_.xg, st);
            float* up = p_.prod;
            for (int e0 = 0; e0 < NE; e0 += kExpertBatch) {
                const int n = std::min(kExpertBatch, NE - e0), b0 = bounds[e0], b1 = bounds[e0 + n];
                if (b1 == b0) continue;
                nvfp4_to_bf16(w.experts, e0, n, L_.up_off, ff, E, p_.wup, st);
                nvfp4_to_bf16(w.experts, e0, n, L_.down_off, E, ff, p_.wdn, st);
                for (int j = 0; j < n; ++j)
                    if (const int at = bounds[e0 + j], cnt = bounds[e0 + j + 1] - at; cnt > 0)
                        gemm(p_.wup + (size_t) j * ff * E, ff, E, p_.xg + (size_t) at * E, cnt, up + (size_t) at * ff);
                relu2_bf16(up + (size_t) b0 * ff, b1 - b0, ff, p_.sexp + b0, w.experts, L_.bytes - 16, p_.hh + (size_t) b0 * ff, st);
                for (int j = 0; j < n; ++j)
                    if (const int at = bounds[e0 + j], cnt = bounds[e0 + j + 1] - at; cnt > 0)
                        gemm(p_.wdn + (size_t) j * ff * E, E, ff, p_.hh + (size_t) at * ff, cnt, p_.e + (size_t) at * E);
            }
            pair_entries(p_.sdst, pairs, p_.at, st);
            expert_add(p_.upd, p_.e, p_.at, p_.rw, T, k, E, st);
        }
    }
    if (drafts) {   // the rows' context into the rings, as a window's
        struct Keys {
            Session& s;
            spec::dflash2::LayerVecs layer(int l) const {
                const DraftLayer& L = s.m_.drafter().layers[(size_t) l];
                return {L.attn_norm, L.ffn_norm, L.q_norm, L.k_norm, L.base_a, L.base_f};
            }
            void kv(int l, const void* a, float* kk, float* v, int n) {
                const DraftLayer& L = s.m_.drafter().layers[(size_t) l];
                s.dense(L.k, (const uint16_t*) a, n, kk);
                s.dense(L.v, (const uint16_t*) a, n, v);
            }
        } ops{*this};
        residual_norm(p_.acc, nullptr, nullptr, nullptr, 0, m_.drafter().hidden_norm, dg.eps, T, E, p_.cn, nullptr, st);
        rows_to_bf16(p_.cn, E, nullptr, T, E, p_.hb, st);
        for (int r0 = 0; r0 < T; r0 += kPromptRingRows) {
            const int n = std::min(kPromptRingRows, T - r0);
            spec::dflash2::context_layers(ops, dg.layers, dshape_, p_.hb + (size_t) r0 * E, p_.ck, p_.cv, p_.pos3 + (size_t) r0 * 3, n,
                                          db_.rk.data(), db_.rv.data(), pos0 + r0, db_.cells, stream_);
        }
    }
    win_pos_ = pos0 + T;
    win_rows_ = 0;
    win_inplace_ = false;
    if (pos0 == 0 || pos0 > ring_end_ || pos0 < ring_from_) ring_from_ = pos0;
    ring_end_ = pos0 + T;
}

// One block after `anchor`, the token at `pos`: the drafts a window of the session's rows can verify.
model::Result Session::draft_begin(int32_t anchor, int64_t pos, int n) {
    pending_ = 0;
    if (!m_.has_drafter()) return {model::Status::NotImplemented, "nemotronh: no drafter"};
    const DraftGeometry& dg = g_.draft;
    const DraftWeights& dw = m_.drafter();
    const int E = g_.n_embd;
    const int nd = (int) std::min<int64_t>({(int64_t) n, (int64_t) max_window() - 1, (int64_t) dg.block - 1, m_.context() - pos - 1});
    if (stale_ || nd < 1 || pos < 1 || pos - 1 < ring_from_ || pos > ring_end_) return {};
    // a causal block's row reads the rows before it: the drafts' rows alone give them as the whole block does
    const int R = dg.causal ? nd + 1 : dg.block;
    if (m_.context() - pos < R) return {};
    int32_t* h = draft_h_;
    h[0] = anchor;
    for (int t = 1; t < R; ++t) h[t] = dg.mask_id;
    for (int t = 0; t < R; ++t) h[kRows + t * 3] = h[kRows + t * 3 + 1] = h[kRows + t * 3 + 2] = (int32_t) (pos + t);
    void* const st = stream_;
    // the block's pass; `on_card`: the block's position read from the card (a graph of it serves every block of its rows)
    const auto pass = [&](bool on_card) {
        embed_rows(m_.embedding(), db_.tok, R, E, db_.s.x, st);
        DraftOps ops{dw, dg, E, db_.s.xn, db_.up, db_.act, st};
        const spec::dflash2::Seg seg{db_.rk.data(), db_.rv.data(), on_card ? 0 : pos,       R,      db_.cells,
                                     on_card ? 0 : ring_from_,   on_card ? db_.bpos : nullptr};
        const int r0[2] = {0, R};
        spec::dflash2::block_layers(ops, dg.layers, dshape_, db_.s, &seg, 1, r0, R, db_.cells, stream_);
        // the drafts' rows: normed, the model's head, the selector's projection, the path through each row's candidates
        residual_norm(db_.s.x + E, nullptr, nullptr, nullptr, 0, dw.norm, dg.eps, nd, E, db_.s.xn, db_.act, st);
        bk::native_mxfp8_mmvq(m_.head().w, db_.act, db_.hraw, E, g_.n_vocab, nd, st);
        bk::native_mxfp8_mmvq(dw.sel_h.w, db_.act, db_.sel, E, dg.rank, nd, st);
        bk::row_logprobs(db_.hraw, nd, g_.n_vocab, db_.tok + 1, dg.top_k, db_.lp, db_.lp_scratch, st);
        bk::candidate_path(db_.lp, bk::kLogprobStride, dg.top_k, db_.sel, dw.pred, dw.succ, dg.rank, db_.tok, nd, db_.ids, db_.conf,
                           bk::CandidateDraw{}, st, nullptr, nullptr, db_.pairs);
    };
    try {
        cudaMemcpyAsync(db_.tok, h, (size_t) R * 4, cudaMemcpyHostToDevice, stream_);
        cudaMemcpyAsync(db_.bpos, h + kRows, (size_t) R * 12, cudaMemcpyHostToDevice, stream_);
        const bk::PdlScope pdl(true, true);
        // a graph by the block's rows, as a window's by its shape; rings that do not start at 0 run direct
        const uint64_t key = ((uint64_t) R << 8) | (uint64_t) nd;
        std::string err;
        const auto it = dgraphs_.find(key);
        if (it != dgraphs_.end()) {
            if (!it->second.launch(stream_, err)) throw std::runtime_error(err);
        } else if (ring_from_ != 0 || !m_.diag_dump().empty() || ddirect_.insert(key).second || dnocapture_.count(key) != 0) {
            pass(false);
        } else {
            core::CapturedGraph gr;
            bool ok = gr.begin(stream_, err);
            if (ok) {
                pass(true);
                ok = gr.end(stream_, err) && gr.launch(stream_, err);
            }
            if (ok) {
                dgraphs_.emplace(key, std::move(gr));
            } else if (gr.status() == cudaErrorMemoryAllocation) {   // the graph found no device memory and nothing ran
                (void) cudaGetLastError();
                dgraphs_.clear();
                dnocapture_.insert(key);
                pass(false);
            } else {
                throw std::runtime_error(err);
            }
        }
    } catch (const std::exception& x) {
        return {model::Status::Error, std::string("nemotronh: the drafter: ") + x.what()};
    }
    cudaMemcpyAsync(h + 4 * kRows, db_.ids, (size_t) nd * 4, cudaMemcpyDeviceToHost, stream_);
    cudaMemcpyAsync(h + 5 * kRows, db_.conf, (size_t) nd * 4, cudaMemcpyDeviceToHost, stream_);
    pending_ = nd;
    return {};
}

model::Result Session::draft_end(int32_t* ids, float* conf, int max_n, int& n, const DraftNeed&) {
    n = 0;
    if (!m_.has_drafter()) return {model::Status::NotImplemented, "nemotronh: no drafter"};
    if (pending_ == 0) return {};
    const int got = pending_;
    pending_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "nemotronh: the drafter failed"};
    n = std::min(got, max_n);
    std::copy(draft_h_ + 4 * kRows, draft_h_ + 4 * kRows + n, ids);
    std::memcpy(conf, draft_h_ + 5 * kRows, (size_t) n * 4);
    return {};
}

bool Session::run(const int32_t* tokens, int rows, int64_t pos0, int head, std::string& err) {
    try {
        forward(tokens, rows, pos0, head);
    } catch (const std::exception& x) {
        err = x.what();
        return false;
    }
    return true;
}

const int32_t* Session::draw(const model::DecodeRequest& r, int t0, int rows, std::string& err) {
    bk::SamplerParams sp;
    if (r.sampling) sp = *r.sampling;
    else sp.greedy = true;
    if (!r.sampling) sp.temperature = 0.f;
    sp.counter += (uint64_t) t0;
    sp.logit_bias = draws_.bias();
    history_len_ = r.history != nullptr ? r.history_len : 0;
    if (history_len_ > 0) {
        const size_t n = (size_t) kRows * history_len_;
        if (d_hist_len_ < n) {
            bool ok = true;
            d_hist_ = (int32_t*) core::device_take(bufs_, n * 4, ok);
            if (!ok) {
                cudaGetLastError();
                err = "out of device memory for the sampling history";
                return nullptr;
            }
            d_hist_len_ = n;
        }
        cudaMemcpyAsync(d_hist_, r.history + (size_t) t0 * history_len_, (size_t) rows * history_len_ * 4, cudaMemcpyHostToDevice,
                        stream_);
    }
    sampling_ = sp;
    bk::sample_tokens(b_.logits, rows, g_.n_vocab, history_len_ > 0 ? d_hist_ : nullptr, history_len_, sp, b_.pick, stream_);
    if (cudaMemcpyAsync(pick_h_, b_.pick, (size_t) rows * 4, cudaMemcpyDeviceToHost, stream_) != cudaSuccess) {
        err = "the pick failed";
        return nullptr;
    }
    return pick_h_;
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "nemotronh: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "nemotronh: the window runs past the context"};
    std::string err;
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "nemotronh: " + err};
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "nemotronh: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!run(r.tokens + t0, n, r.pos + t0, head, err)) return {model::Status::Error, "nemotronh: " + err};
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, err);
        if (!p || core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "nemotronh: the pick failed"};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, b_.logits + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              cudaMemcpyDeviceToHost) != cudaSuccess)
            return {model::Status::Error, "nemotronh: copying the logits failed"};
    }
    if (core::window_sync::host_sync(stream_) != cudaSuccess) return {model::Status::Error, "nemotronh: the window failed"};
    stale_ = false;
    return {};
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "nemotronh: the prompt runs past the context"};
    std::string err;
    stale_ = true;   // until the rows are in
    if (!settle(r.pos, err)) return {model::Status::Error, "nemotronh: " + err};
    // LoadRequest::diag_rows: up to kRows, windows of that many rows; more, chunks of that many whatever the prompt's length
    const int asked = m_.prompt_rows();
    int t0 = 0;
    while (t0 < r.n_tokens) {
        if (r.stop && r.stop()) break;
        const int left = r.n_tokens - t0;
        const bool wide = (asked > kRows || (asked == 0 && left >= kPromptMin)) && chunks_ready();
        const int n = std::min(left, wide ? (asked > kRows ? std::min(asked, kPromptRows) : kPromptRows) : asked > 0 ? std::min(asked, kRows) : kRows);
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "nemotronh: " + err};
        if (wide) {
            try {
                chunk(r.tokens + t0, n, r.pos + t0);
            } catch (const std::exception& x) {
                return {model::Status::Error, std::string("nemotronh: ") + x.what()};
            }
        } else if (!run(r.tokens + t0, n, r.pos + t0, 0, err)) {
            return {model::Status::Error, "nemotronh: " + err};
        }
        t0 += n;
        if (r.progress && (wide || t0 % (64 * kRows) == 0 || t0 == r.n_tokens)) {
            cudaStreamSynchronize(stream_);
            r.progress(t0);
        }
    }
    head_rows_ = 0;
    if (cudaStreamSynchronize(stream_) != cudaSuccess) return {model::Status::Error, "nemotronh: the prompt failed"};
    if (t0 == r.n_tokens) stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    std::string e;
    if (!draws_.set_bias(bias, stream_, e)) return {model::Status::Error, "nemotronh: " + e};
    return {};
}

model::Result Session::resample_row(int row, const uint32_t* allow_mask, const float* bias, int32_t& token) {
    std::string e;
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "nemotronh: the row is not in the last window"};
    int32_t t = 0;
    const core::HeadRows h{b_.logits, stream_, d_hist_, history_len_};
    if (!draws_.redraw(h, row, sampling_, allow_mask, bias, false, b_.pick + 40, &t, e))
        return {model::Status::Error, "nemotronh: " + e};
    token = t;
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "nemotronh: the session keeps the last window's logits only"};
    float* d_out = b_.lp + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    const core::HeadRows h{b_.logits, stream_, d_hist_, history_len_};
    if (draws_.logprobs(h, row0, n, picks, top, b_.lp, d_out, b_.pick + 16, out) != core::HeadDraws::Logprobs::ok)
        return {model::Status::Error, "nemotronh: the log probabilities failed"};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "nemotronh: no logits for that row"};
    if (core::device_copy(out, b_.logits + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, cudaMemcpyDeviceToHost) != cudaSuccess)
        return {model::Status::Error, "nemotronh: copying the logits failed"};
    return {};
}

}  // namespace

uint64_t session_bytes(const Geometry& g, int64_t context, bool drafter) {
    Bufs b;
    DraftBufs d;
    uint64_t total = 0;
    const auto count = [&](size_t bytes) {
        total += std::max<size_t>(bytes, 16);
        return (void*) nullptr;
    };
    lay(g, context, b, count);
    if (drafter && g.draft.layers > 0) lay_draft(g, d, count);
    PromptBufs p;
    lay_prompt(g, context, drafter && g.draft.layers > 0, p, count);
    return total;
}

std::unique_ptr<model::ModelSession> make_session(NemotronhModel& model, std::string& err) {
    auto s = std::make_unique<Session>(model);
    if (!s->init(err)) return nullptr;
    return s;
}

}  // namespace basalt::models::nemotronh
