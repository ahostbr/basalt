// src/models/nemotronh/kernels/ops.cu - the residual's step, the Mamba2 mixer and the attention's cache rows
// (basalt/models/nemotronh/kernels.hpp). A block per row (or per row and group), its sums in a fixed order, so a row's
// bits do not depend on the rows beside it.
#include "basalt/models/nemotronh/kernels.hpp"

#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace basalt::models::nemotronh {
namespace {

namespace bk = basalt::kernels;

constexpr int kThreads = 256;

void check(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("nemotronh ") + what + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// The block's sum of v (every thread gets it), in a fixed order.
__device__ float block_sum(float v) {
    __shared__ float part[kThreads / 32];
    __shared__ float total;
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.f;
        for (int i = 0; i < kThreads / 32; ++i) s += part[i];
        total = s;
    }
    __syncthreads();
    const float r = total;
    __syncthreads();
    return r;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
__device__ __forceinline__ float siluf(float x) { return x / (1.0f + expf(-x)); }

struct Q81 {   // a q8_1 block, as native_quantize_q8_1 writes it
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "q8_1 block");

// Value i of a q8_1 row set from the warp's lanes, lane l holding value i - i % 32 + l (every lane calls it).
__device__ __forceinline__ void q8_1_put(float xi, Q81* y, int64_t i) {
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    }
    const float d = bk::q8_1_finite(amax / 127.0f);
    y[i / 32].qs[i % 32] = bk::q8_1_quant(xi, d, amax);
    if (i % 32 == 0) y[i / 32].ds = bk::q8_1_ds(d, sum);
}

// The table may sit in host memory (a read there is one round trip over the bus), so a thread issues all its row's loads
// before its first store, kUnroll values at a time.
__global__ void __launch_bounds__(kThreads) embed_rows_kernel(const uint16_t* __restrict__ table, const int32_t* __restrict__ tokens,
                                                               int width, float* __restrict__ out) {
    constexpr int kUnroll = 12;
    const int r = blockIdx.x;
    const uint16_t* row = table + (size_t) tokens[r] * width;
    float* o = out + (size_t) r * width;
    for (int base = 0; base < width; base += kThreads * kUnroll) {
        uint16_t b[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            b[u] = i < width ? row[i] : (uint16_t) 0;
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const int i = base + u * kThreads + threadIdx.x;
            if (i < width) o[i] = __uint_as_float((uint32_t) b[u] << 16);
        }
    }
}

__global__ void __launch_bounds__(kThreads) residual_norm_kernel(float* __restrict__ x, const float* __restrict__ upd,
                                                                  const float* __restrict__ e, const float* __restrict__ ew,
                                                                  int k, const float* __restrict__ norm, float eps, int width,
                                                                  float* __restrict__ out, Q81* __restrict__ out_q) {
    bk::pdl_wait();
    const int r = blockIdx.x;
    float* xr = x + (size_t) r * width;
    // the slots' loads unrolled (k <= kMaxSlots), so they are in flight together; the sum keeps its slot order
    float wj[kMaxSlots];
#pragma unroll
    for (int j = 0; j < kMaxSlots; ++j) wj[j] = e && j < k ? ew[(size_t) r * k + j] : 0.f;
    float ss = 0.f;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        float a = upd ? upd[(size_t) r * width + i] : 0.f;
        if (e) {
            float ev[kMaxSlots];
#pragma unroll
            for (int j = 0; j < kMaxSlots; ++j) ev[j] = j < k ? e[((size_t) r * k + j) * width + i] : 0.f;
#pragma unroll
            for (int j = 0; j < kMaxSlots; ++j)
                if (j < k) a += wj[j] * ev[j];
        }
        const float v = xr[i] + a;
        xr[i] = v;
        ss += v * v;
    }
    if (!norm) return;
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) width + eps);
    float* o = out + (size_t) r * width;
    for (int i = threadIdx.x; i < width; i += kThreads) {
        const float v = xr[i] * inv * norm[i];
        o[i] = v;
        if (out_q) q8_1_put(v, out_q, (int64_t) r * width + i);
    }
}

__global__ void relu2_q8_1_kernel(const float* __restrict__ x, float* __restrict__ y, Q81* __restrict__ yq, int64_t n) {
    bk::pdl_wait();
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        const float v = fmaxf(x[i], 0.0f), s = v * v;
        if (y) y[i] = s;
        q8_1_put(s, yq, i);
    }
}

// A thread per (row, channel); the first block of a row also takes the row's dt and decay.
__global__ void __launch_bounds__(kThreads) mamba_conv_prep_kernel(const float* __restrict__ proj, int64_t ld,
                                                                    const float* __restrict__ w, const float* __restrict__ bias,
                                                                    const float* __restrict__ hist,
                                                                    const float* __restrict__ a_log,
                                                                    const float* __restrict__ dt_bias, int inner, int xbc,
                                                                    int heads, int taps, float dt_min,
                                                                    float* __restrict__ conv, float* __restrict__ in_copy,
                                                                    float* __restrict__ dtd) {
    const int r = blockIdx.y, c = blockIdx.x * kThreads + threadIdx.x;
    float wt[kMaxTaps], b = 0.f;   // the channel's taps, read before the wait
#pragma unroll
    for (int j = 0; j < kMaxTaps; ++j) wt[j] = c < xbc && j < taps ? w[(size_t) c * taps + j] : 0.f;
    if (c < xbc) b = bias[c];
    bk::pdl_wait();
    if (c < xbc) {
        float acc = 0.f;
        for (int j = 0; j < taps; ++j) {   // oldest first
            const int rr = r - (taps - 1 - j);
            acc += wt[j] * (rr >= 0 ? proj[(size_t) rr * ld + inner + c] : hist[(size_t) (taps - 1 + rr) * xbc + c]);
        }
        conv[(size_t) r * xbc + c] = siluf(acc + b);
        in_copy[(size_t) r * xbc + c] = proj[(size_t) r * ld + inner + c];
    }
    if (blockIdx.x == 0)
        for (int h = threadIdx.x; h < heads; h += kThreads) {
            const float dt = fmaxf(softplusf(proj[(size_t) r * ld + inner + xbc + h] + dt_bias[h]), dt_min);
            dtd[(size_t) r * 2 * heads + h] = dt;
            dtd[(size_t) r * 2 * heads + heads + h] = expf(-dt * expf(a_log[h]));
        }
}

__global__ void __launch_bounds__(kThreads) mamba_conv_commit_kernel(const float* in, int64_t in_stride, float* hist, int rows,
                                                                      int xbc, int taps) {
    bk::pdl_wait();
    const int l = blockIdx.y, c = blockIdx.x * kThreads + threadIdx.x;
    if (c >= xbc) return;
    float* h = hist + (size_t) l * (taps - 1) * xbc;
    const float* x = in + (size_t) l * in_stride;
    for (int j = 0; j < taps - 1; ++j) {   // ascending: a history row read here is not yet written
        const int src = rows + j;
        h[(size_t) j * xbc + c] = src < taps - 1 ? h[(size_t) src * xbc + c] : x[(size_t) (src - (taps - 1)) * xbc + c];
    }
}

// A warp per (head, value): the value's state row in registers (NV values a lane), the rows of the call in order.
constexpr int kScanWarps = 8;
template <int NV>
__global__ void __launch_bounds__(kScanWarps * 32) mamba_scan_kernel(const float* __restrict__ conv, const float* __restrict__ dtd,
                                                                     const float* __restrict__ d, const float* state,
                                                                     float* state_out, int rows, int heads, int head_dim,
                                                                     int groups, float* __restrict__ out) {
    bk::pdl_wait();
    const int lane = threadIdx.x & 31;
    const int gw = blockIdx.x * kScanWarps + (threadIdx.x >> 5);   // head * head_dim + value
    if (gw >= heads * head_dim) return;
    constexpr int N = NV * 32;
    const int h = gw / head_dim, g = h / (heads / groups), inner = heads * head_dim, xbc = inner + 2 * groups * N;
    float s[NV];
#pragma unroll
    for (int i = 0; i < NV; ++i) s[i] = state[(size_t) gw * N + lane + 32 * i];
    const float dh = d[h];
    for (int r = 0; r < rows; ++r) {
        const float* cr = conv + (size_t) r * xbc;
        const float x = cr[gw], decay = dtd[(size_t) r * 2 * heads + heads + h];
        const float xdt = x * dtd[(size_t) r * 2 * heads + h];
        float o = 0.f;
#pragma unroll
        for (int i = 0; i < NV; ++i) {
            s[i] = s[i] * decay + xdt * cr[inner + g * N + lane + 32 * i];
            o += s[i] * cr[inner + (groups + g) * N + lane + 32 * i];
        }
        o = warp_sum(o);
        if (lane == 0 && out) out[(size_t) r * inner + gw] = o + dh * x;
    }
#pragma unroll
    for (int i = 0; i < NV; ++i) state_out[(size_t) gw * N + lane + 32 * i] = s[i];
}

// A block per (row, group).
__global__ void __launch_bounds__(kThreads) mamba_gate_norm_kernel(const float* __restrict__ y, const float* __restrict__ gate,
                                                                    int64_t ld, const float* __restrict__ w, float eps,
                                                                    int inner, int gs, float* __restrict__ out,
                                                                    Q81* __restrict__ out_q) {
    bk::pdl_wait();
    const int r = blockIdx.y;
    const size_t base = (size_t) blockIdx.x * gs;
    const float* yr = y + (size_t) r * inner + base;
    const float* gr = gate + (size_t) r * ld + base;
    float* o = out + (size_t) r * inner + base;
    float ss = 0.f;
    for (int i = threadIdx.x; i < gs; i += kThreads) {
        const float t = yr[i] * siluf(gr[i]);
        o[i] = t;
        ss += t * t;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss) / (float) gs + eps);
    for (int i = threadIdx.x; i < gs; i += kThreads) {
        const float v = o[i] * inv * w[base + i];
        o[i] = v;
        if (out_q) q8_1_put(v, out_q, (int64_t) r * inner + (int64_t) base + i);
    }
}

__global__ void __launch_bounds__(kThreads) attn_split_kernel(const float* __restrict__ qkv, int64_t ld,
                                                               const int32_t* __restrict__ pos, int nq, int nk, int64_t cap,
                                                               float* __restrict__ q_out, __half* __restrict__ k_cache,
                                                               __half* __restrict__ v_cache) {
    bk::pdl_wait();
    const int r = blockIdx.y, i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= nq + 2 * nk) return;
    const float v = qkv[(size_t) r * ld + i];
    if (i < nq) {
        q_out[(size_t) r * nq + i] = v;
        return;
    }
    const size_t cell = (size_t) ((int64_t) pos[r] % cap) * nk;
    if (i < nq + nk) k_cache[cell + (i - nq)] = __float2half_rn(v);
    else v_cache[cell + (i - nq - nk)] = __float2half_rn(v);
}

unsigned blocks(int64_t n) { return (unsigned) ((n + kThreads - 1) / kThreads); }

}  // namespace

bool mamba_supported(const MambaShape& s) {
    return s.heads > 0 && s.head_dim > 0 && s.groups > 0 && s.heads % s.groups == 0 && (s.inner() / s.groups) % 32 == 0 &&
           s.inner() % s.groups == 0 && (s.state == 64 || s.state == 128) && s.conv >= 2 && s.conv <= kMaxTaps;
}

void embed_rows(const uint16_t* table, const int32_t* tokens, int rows, int width, float* out, void* stream) {
    if (rows <= 0) return;
    embed_rows_kernel<<<rows, kThreads, 0, (cudaStream_t) stream>>>(table, tokens, width, out);
    check("embed_rows");
}

void residual_norm(float* x, const float* upd, const float* e, const float* ew, int k, const float* norm, float eps, int rows,
                   int width, float* out, void* out_q, void* stream) {
    if (rows <= 0) return;
    if (e && k > kMaxSlots) throw std::runtime_error("nemotronh residual_norm: more than 16 slots a row");
    if (width % 32 || width > 8192) throw std::runtime_error("nemotronh residual_norm: a width of 32s, at most 8192");
    bk::launch_pdl(residual_norm_kernel, dim3((unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, x, upd, e, ew, k, norm,
                   eps, width, out, (Q81*) out_q);
    check("residual_norm");
}

void relu2_q8_1(const float* x, float* y, void* yq, int64_t n, void* stream) {
    if (n <= 0) return;
    if (n % 32) throw std::runtime_error("nemotronh relu2_q8_1: a multiple of 32 values");
    bk::launch_pdl(relu2_q8_1_kernel, dim3(std::min(blocks(n), 4096u)), dim3(kThreads), 0, (cudaStream_t) stream, x, y, (Q81*) yq,
                   n);
    check("relu2_q8_1");
}

void mamba_conv_prep(const float* proj, int64_t ld, const float* w, const float* bias, const float* hist, const float* a_log,
                     const float* dt_bias, int rows, const MambaShape& s, float* conv, float* in_copy, float* dtd,
                     void* stream) {
    if (rows <= 0) return;
    if (!mamba_supported(s)) throw std::runtime_error("nemotronh mamba_conv_prep: an unsupported shape");
    bk::launch_pdl(mamba_conv_prep_kernel, dim3(blocks(s.xbc()), (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, proj,
                   ld, w, bias, hist, a_log, dt_bias, s.inner(), s.xbc(), s.heads, s.conv, s.dt_min, conv, in_copy, dtd);
    check("mamba_conv_prep");
}

void mamba_conv_commit(const float* in, int64_t in_stride, float* hist, int layers, int rows, const MambaShape& s,
                       void* stream) {
    if (rows <= 0 || layers <= 0) return;
    bk::launch_pdl(mamba_conv_commit_kernel, dim3(blocks(s.xbc()), (unsigned) layers), dim3(kThreads), 0, (cudaStream_t) stream,
                   in, in_stride, hist, rows, s.xbc(), s.conv);
    check("mamba_conv_commit");
}

void mamba_scan(const float* conv, const float* dtd, const float* d, const float* state, float* state_out, int rows,
                const MambaShape& s, float* out, void* stream) {
    if (rows <= 0) return;
    if (!mamba_supported(s)) throw std::runtime_error("nemotronh mamba_scan: an unsupported shape");
    const dim3 grid((unsigned) ((s.inner() + kScanWarps - 1) / kScanWarps)), blk(kScanWarps * 32);
    const cudaStream_t st = (cudaStream_t) stream;
    if (s.state == 64)
        bk::launch_pdl(mamba_scan_kernel<2>, grid, blk, 0, st, conv, dtd, d, state, state_out, rows, s.heads, s.head_dim, s.groups,
                       out);
    else
        bk::launch_pdl(mamba_scan_kernel<4>, grid, blk, 0, st, conv, dtd, d, state, state_out, rows, s.heads, s.head_dim, s.groups,
                       out);
    check("mamba_scan");
}

void mamba_gate_norm(const float* y, const float* gate, int64_t ld, const float* w, float eps, int rows, const MambaShape& s,
                     float* out, void* out_q, void* stream) {
    if (rows <= 0) return;
    if (!mamba_supported(s)) throw std::runtime_error("nemotronh mamba_gate_norm: an unsupported shape");
    bk::launch_pdl(mamba_gate_norm_kernel, dim3((unsigned) s.groups, (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, y,
                   gate, ld, w, eps, s.inner(), s.inner() / s.groups, out, (Q81*) out_q);
    check("mamba_gate_norm");
}

void attn_split(const float* qkv, int64_t ld, const int32_t* pos, int rows, int n_head, int n_kv, int hd, int64_t cap,
                float* q_out, uint16_t* k_cache, uint16_t* v_cache, void* stream) {
    if (rows <= 0) return;
    const int nq = n_head * hd, nk = n_kv * hd;
    bk::launch_pdl(attn_split_kernel, dim3(blocks(nq + 2 * nk), (unsigned) rows), dim3(kThreads), 0, (cudaStream_t) stream, qkv, ld,
                   pos, nq, nk, cap, q_out, (__half*) k_cache, (__half*) v_cache);
    check("attn_split");
}

}  // namespace basalt::models::nemotronh
