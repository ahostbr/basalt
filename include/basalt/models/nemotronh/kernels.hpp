// include/basalt/models/nemotronh/kernels.hpp - the Nemotron-H kernels: the residual's step into a block's norm, the
// Mamba2 mixer (causal depthwise convolution, the selective state update, the gated group norm), the attention's cache
// rows and the glue between the products.
//
// Every activation is fp32 rows ([rows][width], row-major) and every pointer device memory. A row's result never
// depends on how many rows share its call or where it sits among them. `stream` may be null.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::models::nemotronh {

constexpr int kRows = 16;        ///< rows of a decode window
constexpr int kMaxSlots = 16;    ///< routed experts a token at most
constexpr int kMaxTaps = 8;      ///< the convolution's taps at most
constexpr int kMaxDraftTaps = 8; ///< the layers a drafter reads at most

/// out[r] = bf16 table[tokens[r]] widened.
void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream);

/// The residual's step: x[r] += upd[r] + sum_j ew[r][j] e[r * k + j] (upd null: none; e null: none; k at most
/// kMaxSlots, j in slot order), then out[r] = x[r] * rsqrt(mean(x[r]^2) + eps) * norm and its q8_1 codes in out_q (the
/// bits of basalt::kernels::native_quantize_q8_1 of out). norm null: the step alone. width a multiple of 32, at most 8192.
void residual_norm(float* x, const float* upd, const float* e, const float* ew, int k, const float* norm, float eps, int rows,
                   int width, float* out, void* out_q, void* stream);

/// y = relu(x)^2 over n values (y null: not stored) and y's q8_1 codes in yq; n a multiple of 32.
void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, void* stream);

// ---- Mamba2 -------------------------------------------------------------------------------------------------------------

/// One Mamba2 layer's shapes. The in projection's row is [gate inner() | xBC xbc() | dt heads].
struct MambaShape {
    int heads = 64, head_dim = 64;   ///< inner() = heads * head_dim
    int groups = 8, state = 128;     ///< B and C hold groups * state values each; a group serves heads / groups heads
    int conv = 4;                    ///< the causal convolution's taps
    int inner() const { return heads * head_dim; }
    int xbc() const { return inner() + 2 * groups * state; }
    int proj() const { return 2 * inner() + 2 * groups * state + heads; }
};
/// Whether the kernels run the shape: heads a multiple of groups, inner() / groups a multiple of 32, state 64 or 128, 2 to
/// kMaxTaps taps.
bool mamba_supported(const MambaShape& s);

/// The causal depthwise convolution with bias of each row's xBC (proj rows `ld` apart) and SiLU into conv [rows][xbc]:
/// channel c of row r sums w[c][j] * its input conv - 1 - j rows back, the inputs before the call from `hist`
/// ([conv - 1][xbc], oldest first, left as it is); w is [xbc][conv]. The rows' inputs are copied to in_copy [rows][xbc].
/// dtd[r] = [dt | decay] per head: dt = softplus(proj dt + dt_bias), decay = exp(-dt exp(a_log)).
void mamba_conv_prep(const float* proj, int64_t ld, const float* w, const float* bias, const float* hist, const float* a_log,
                     const float* dt_bias, int rows, const MambaShape& s, float* conv, float* in_copy, float* dtd,
                     void* stream);
/// The convolution histories of `layers` layers (`in_stride` floats apart in `in`, rows of xbc floats; the histories one
/// after another) moved on by `rows` inputs.
void mamba_conv_commit(const float* in, int64_t in_stride, float* hist, int layers, int rows, const MambaShape& s,
                       void* stream);
/// The recurrence over the call's rows in order from `state` (fp32 [heads][head_dim][state]), the state after the last
/// row into state_out (it may be `state`): state = state * decay + (x dt) (x) B, the row's output y = state . C + d x
/// into out [rows][inner] (null: none). conv and dtd as mamba_conv_prep leaves them; d is [heads].
void mamba_scan(const float* conv, const float* dtd, const float* d, const float* state, float* state_out, int rows,
                const MambaShape& s, float* out, void* stream);
/// out[r][g] = rms(y[r][g] * silu(gate[r][g])) * w[g] per group of inner / groups values (eps); gate rows `ld` apart.
/// Also out's q8_1 codes in out_q.
void mamba_gate_norm(const float* y, const float* gate, int64_t ld, const float* w, float eps, int rows, const MambaShape& s,
                     float* out, void* out_q, void* stream);

// ---- a prompt chunk's products on the BF16 tensor cores -------------------------------------------------------------------

/// out[r] = row ids[r] of x (null: row r; rows `ld` floats apart) rounded to BF16 (nearest even).
void rows_to_bf16(const float* x, int64_t ld, const int32_t* ids, int64_t rows, int width, uint16_t* out, void* stream);
/// An MXFP8 matrix [rows][K] (block_mxfp8 rows, K a multiple of 128) as BF16 [rows][K]: every value exactly.
void mx8_to_bf16(const uint8_t* w, int64_t rows, int K, uint16_t* out, void* stream);
/// n NVFP4 matrices [rows][cols] (rows of 36-byte blocks of 64 values; matrix j at blobs[e0 + j] + off, blobs a device
/// table) as BF16 [n][rows][cols] without a matrix scale: each code times its block's UE4M3 scale, exactly.
void nvfp4_to_bf16(const unsigned long long* blobs, int e0, int n, size_t off, int rows, int cols, uint16_t* out, void* stream);
/// out[r] = relu(u[r])^2 rounded to BF16, rows of `width`. With `exp`: row r is (relu(u s_up))^2 s_down with the FP32
/// scales {., s_up, s_down, .} at blobs[exp[r]] + tail_off (a routed expert's tail).
void relu2_bf16(const float* u, int64_t rows, int width, const int32_t* exp, const unsigned long long* blobs, size_t tail_off,
                uint16_t* out, void* stream);
/// at[dst[i]] = i for i < n: where each (row, slot) pair stands among the pairs sorted by expert.
void pair_entries(const int32_t* dst, int64_t n, int32_t* at, void* stream);
/// upd[r] += sum_j rw[r k + j] e[at[r k + j]] for j < k in order (k at most kMaxSlots), rows of `width`.
void expert_add(float* upd, const float* e, const int32_t* at, const float* rw, int rows, int k, int width, void* stream);

// ---- attention ------------------------------------------------------------------------------------------------------------

/// A row's fused q|k|v product (rows `ld` apart: n_head * hd, then n_kv * hd twice): q to q_out [rows][n_head * hd], k
/// and v rounded to fp16 into the caches' cell pos[r] % cap ([cell][n_kv][hd] each).
void attn_split(const float* qkv, int64_t ld, const int32_t* pos, int rows, int n_head, int n_kv, int hd, int64_t cap,
                float* q_out, uint16_t* k_cache, uint16_t* v_cache, void* stream);

}  // namespace basalt::models::nemotronh
