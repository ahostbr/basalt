// src/models/nemotronh/kernels/kernels_parity.cpp - the Nemotron-H kernels against a host reference on random rows: the
// values within rounding, the q8_1 codes the bits of native_quantize_q8_1, and a window's rows the bits of the same rows
// in two calls. Needs a GPU; exits 77 without one. An argument is the seed (random otherwise, printed).
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/nemotronh/kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace basalt;
namespace nh = basalt::models::nemotronh;

namespace {

int g_failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_failures;
}

template <class T>
struct Dev {
    T* p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) {
        if (cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)) != cudaSuccess) std::exit(1);
        cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T));
    }
    explicit Dev(const std::vector<T>& v) : Dev(v.size()) { cudaMemcpy(p, v.data(), n * sizeof(T), cudaMemcpyHostToDevice); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    ~Dev() { cudaFree(p); }
    std::vector<T> get() const {
        std::vector<T> v(n);
        cudaDeviceSynchronize();
        cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return v;
    }
};

std::mt19937 g_rng;
std::vector<float> rnd(size_t n, float scale = 1.0f) {
    std::normal_distribution<float> d(0.0f, scale);
    std::vector<float> v(n);
    for (float& x : v) x = d(g_rng);
    return v;
}

// the largest |a - b| / max(1, |b|)
float rel(const std::vector<float>& a, const std::vector<float>& b) {
    float m = a.size() == b.size() ? 0.0f : INFINITY;
    for (size_t i = 0; i < a.size() && i < b.size(); ++i) m = std::fmax(m, std::fabs(a[i] - b[i]) / std::fmax(1.0f, std::fabs(b[i])));
    return m;
}

float silu(float x) { return x / (1.0f + std::exp(-x)); }

float half_to_float(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m + 1024), e - 25);
    return h & 0x8000 ? -v : v;
}

// the codes of `x` ([cols][k]) as native_quantize_q8_1 writes them
std::vector<uint8_t> codes(const Dev<float>& x, int k, int cols, cudaStream_t st) {
    Dev<uint8_t> q(kernels::native_q8_1_bytes(k, cols));
    kernels::native_quantize_q8_1(x.p, q.p, k, cols, st);
    cudaStreamSynchronize(st);
    return q.get();
}

void residual(cudaStream_t st) {
    const int rows = 3, width = 640, k = 6;
    const float eps = 1e-5f;
    const std::vector<float> x = rnd((size_t) rows * width), upd = rnd((size_t) rows * width), e = rnd((size_t) rows * k * width),
                             ew = rnd((size_t) rows * k), norm = rnd(width);
    std::vector<float> want_x(x.size()), want(x.size());
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int i = 0; i < width; ++i) {
            float a = upd[(size_t) r * width + i];
            for (int j = 0; j < k; ++j) a += ew[(size_t) r * k + j] * e[((size_t) r * k + j) * width + i];
            const float v = x[(size_t) r * width + i] + a;
            want_x[(size_t) r * width + i] = v;
            ss += (double) v * v;
        }
        const float inv = 1.0f / std::sqrt((float) (ss / width) + eps);
        for (int i = 0; i < width; ++i) want[(size_t) r * width + i] = want_x[(size_t) r * width + i] * inv * norm[i];
    }
    Dev<float> dx(x), dupd(upd), de(e), dew(ew), dnorm(norm), out(x.size());
    Dev<uint8_t> q(kernels::native_q8_1_bytes(width, rows));
    nh::residual_norm(dx.p, dupd.p, de.p, dew.p, k, dnorm.p, eps, rows, width, out.p, q.p, st);
    check(rel(dx.get(), want_x) < 1e-5f, "residual_norm: the residual after the step");
    check(rel(out.get(), want) < 1e-5f, "residual_norm: the normed rows");
    check(q.get() == codes(out, width, rows, st), "residual_norm: the q8_1 codes are native_quantize_q8_1's");
    // one row alone: the bits of that row among the others
    Dev<float> x1(std::vector<float>(x.begin() + width, x.begin() + 2 * width)), out1(width);
    nh::residual_norm(x1.p, dupd.p + width, de.p + (size_t) k * width, dew.p + k, k, dnorm.p, eps, 1, width, out1.p, nullptr, st);
    const std::vector<float> all = out.get(), one = out1.get();
    check(std::memcmp(all.data() + width, one.data(), width * sizeof(float)) == 0, "residual_norm: a row alone has the same bits");
    // the step alone, then the norm alone
    Dev<float> x2(x), out2(x.size());
    nh::residual_norm(x2.p, dupd.p, de.p, dew.p, k, nullptr, eps, rows, width, nullptr, nullptr, st);
    nh::residual_norm(x2.p, nullptr, nullptr, nullptr, 0, dnorm.p, eps, rows, width, out2.p, nullptr, st);
    check(rel(out2.get(), want) < 1e-5f, "residual_norm: the step and the norm in two calls");
}

void relu2(cudaStream_t st) {
    const int k = 256, cols = 3;
    const std::vector<float> x = rnd((size_t) k * cols, 3.0f);
    std::vector<float> want(x.size());
    for (size_t i = 0; i < x.size(); ++i) want[i] = x[i] > 0 ? x[i] * x[i] : 0.0f;
    Dev<float> dx(x), y(x.size());
    Dev<uint8_t> q(kernels::native_q8_1_bytes(k, cols));
    nh::relu2_q8_1(dx.p, y.p, q.p, (int64_t) x.size(), st);
    check(y.get() == want, "relu2_q8_1: the values");
    check(q.get() == codes(y, k, cols, st), "relu2_q8_1: the q8_1 codes are native_quantize_q8_1's");
}

void mamba(const nh::MambaShape& s, const char* name, cudaStream_t st) {
    const std::string tag = std::string("mamba ") + name + ": ";
    const int rows = 5, inner = s.inner(), xbc = s.xbc(), K = s.conv, H = s.heads, P = s.head_dim, N = s.state, G = s.groups;
    const int64_t ld = (s.proj() + 15) / 16 * 16;
    const float eps = 1e-5f;
    check(nh::mamba_supported(s), tag + "the shape is supported");
    const std::vector<float> proj = rnd((size_t) rows * ld), w = rnd((size_t) xbc * K, 0.5f), bias = rnd(xbc, 0.1f),
                             hist = rnd((size_t) (K - 1) * xbc), a_log = rnd(H, 0.5f), dt_bias = rnd(H), d = rnd(H),
                             state0 = rnd((size_t) H * P * N), nw = rnd(inner);
    // the host reference
    std::vector<float> conv((size_t) rows * xbc), dtd((size_t) rows * 2 * H), y((size_t) rows * inner), gated((size_t) rows * inner);
    std::vector<float> state = state0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < xbc; ++c) {
            float acc = 0;
            for (int j = 0; j < K; ++j) {
                const int rr = r - (K - 1 - j);
                acc += w[(size_t) c * K + j] * (rr >= 0 ? proj[(size_t) rr * ld + inner + c] : hist[(size_t) (K - 1 + rr) * xbc + c]);
            }
            conv[(size_t) r * xbc + c] = silu(acc + bias[c]);
        }
        for (int h = 0; h < H; ++h) {
            const float raw = proj[(size_t) r * ld + inner + xbc + h] + dt_bias[h];
            const float dt = std::fmax(raw > 20.0f ? raw : std::log1p(std::exp(raw)), s.dt_min);
            dtd[(size_t) r * 2 * H + h] = dt;
            dtd[(size_t) r * 2 * H + H + h] = std::exp(-dt * std::exp(a_log[h]));
        }
        const float* cr = conv.data() + (size_t) r * xbc;
        for (int h = 0; h < H; ++h) {
            const int g = h / (H / G);
            const float dt = dtd[(size_t) r * 2 * H + h], decay = dtd[(size_t) r * 2 * H + H + h];
            for (int p = 0; p < P; ++p) {
                const float x = cr[h * P + p];
                float* sr = state.data() + ((size_t) h * P + p) * N;
                double o = 0;
                for (int n = 0; n < N; ++n) {
                    sr[n] = sr[n] * decay + x * dt * cr[inner + g * N + n];
                    o += (double) sr[n] * cr[inner + (G + g) * N + n];
                }
                y[(size_t) r * inner + h * P + p] = (float) o + d[h] * x;
            }
        }
        const int gs = inner / G;
        for (int g = 0; g < G; ++g) {
            double ss = 0;
            for (int i = 0; i < gs; ++i) {
                const float t = y[(size_t) r * inner + g * gs + i] * silu(proj[(size_t) r * ld + g * gs + i]);
                gated[(size_t) r * inner + g * gs + i] = t;
                ss += (double) t * t;
            }
            const float inv = 1.0f / std::sqrt((float) (ss / gs) + eps);
            for (int i = 0; i < gs; ++i) gated[(size_t) r * inner + g * gs + i] *= inv * nw[g * gs + i];
        }
    }
    std::vector<float> hist_after((size_t) (K - 1) * xbc);
    for (int j = 0; j < K - 1; ++j)
        for (int c = 0; c < xbc; ++c) {
            const int src = rows + j;
            hist_after[(size_t) j * xbc + c] = src < K - 1 ? hist[(size_t) src * xbc + c] : proj[(size_t) (src - (K - 1)) * ld + inner + c];
        }

    Dev<float> dproj(proj), dw(w), dbias(bias), dhist(hist), da(a_log), ddt(dt_bias), dd(d), dstate(state0), dnw(nw);
    Dev<float> dconv(conv.size()), din(conv.size()), ddtd(dtd.size()), dy(y.size()), dstate1(state0.size()), dg(y.size());
    Dev<uint8_t> q(kernels::native_q8_1_bytes(inner, rows));
    nh::mamba_conv_prep(dproj.p, ld, dw.p, dbias.p, dhist.p, da.p, ddt.p, rows, s, dconv.p, din.p, ddtd.p, st);
    nh::mamba_scan(dconv.p, ddtd.p, dd.p, dstate.p, dstate1.p, rows, s, dy.p, st);
    nh::mamba_gate_norm(dy.p, dproj.p, ld, dnw.p, eps, rows, s, dg.p, q.p, st);
    check(rel(dconv.get(), conv) < 1e-5f, tag + "the convolution");
    check(rel(ddtd.get(), dtd) < 1e-5f, tag + "dt and the decay");
    check(rel(dy.get(), y) < 2e-4f, tag + "the scan's rows");
    check(rel(dstate1.get(), state) < 2e-4f, tag + "the state after the rows");
    check(dstate.get() == state0, tag + "the kept state is left as it was");
    check(rel(dg.get(), gated) < 2e-4f, tag + "the gated group norm");
    check(q.get() == codes(dg, inner, rows, st), tag + "the q8_1 codes are native_quantize_q8_1's");

    // two calls (2 rows, the histories moved on, then 3): the bits of the one call
    const int a = 2, b = rows - a;
    Dev<float> hist2(hist), conv2(conv.size()), in2(conv.size()), dtd2(dtd.size()), y2(y.size()), st2(state0), g2(y.size());
    nh::mamba_conv_prep(dproj.p, ld, dw.p, dbias.p, hist2.p, da.p, ddt.p, a, s, conv2.p, in2.p, dtd2.p, st);
    nh::mamba_scan(conv2.p, dtd2.p, dd.p, st2.p, st2.p, a, s, y2.p, st);
    nh::mamba_conv_commit(in2.p, 0, hist2.p, 1, a, s, st);
    nh::mamba_conv_prep(dproj.p + (size_t) a * ld, ld, dw.p, dbias.p, hist2.p, da.p, ddt.p, b, s, conv2.p + (size_t) a * xbc,
                        in2.p + (size_t) a * xbc, dtd2.p + (size_t) a * 2 * H, st);
    nh::mamba_scan(conv2.p + (size_t) a * xbc, dtd2.p + (size_t) a * 2 * H, dd.p, st2.p, st2.p, b, s, y2.p + (size_t) a * inner, st);
    nh::mamba_conv_commit(in2.p + (size_t) a * xbc, 0, hist2.p, 1, b, s, st);
    check(conv2.get() == dconv.get(), tag + "the convolution in two calls has the same bits");
    check(y2.get() == dy.get(), tag + "the scan in two calls has the same bits");
    check(st2.get() == dstate1.get(), tag + "the state in two calls has the same bits");
    check(hist2.get() == hist_after, tag + "the histories after the rows");
    Dev<float> hist3(hist);
    nh::mamba_conv_commit(din.p, 0, hist3.p, 1, rows, s, st);
    check(hist3.get() == hist_after, tag + "the histories moved on in one step");
}

void attention(cudaStream_t st) {
    const int rows = 4, n_head = 4, n_kv = 1, hd = 128, nq = n_head * hd, nk = n_kv * hd;
    const int64_t cap = 8, ld = nq + 2 * nk + 16;
    const std::vector<float> qkv = rnd((size_t) rows * ld, 4.0f);
    const std::vector<int32_t> pos = {6, 7, 8, 9};
    Dev<float> dqkv(qkv), q((size_t) rows * nq);
    Dev<int32_t> dpos(pos);
    Dev<uint16_t> kc((size_t) cap * nk), vc((size_t) cap * nk);
    nh::attn_split(dqkv.p, ld, dpos.p, rows, n_head, n_kv, hd, cap, q.p, kc.p, vc.p, st);
    const std::vector<float> gq = q.get();
    const std::vector<uint16_t> gk = kc.get(), gv = vc.get();
    bool q_ok = true, kv_ok = true, rest_ok = true;
    std::vector<char> written((size_t) cap, 0);
    for (int r = 0; r < rows; ++r) {
        const size_t cell = (size_t) (pos[r] % cap);
        written[cell] = 1;
        for (int i = 0; i < nq; ++i) q_ok = q_ok && gq[(size_t) r * nq + i] == qkv[(size_t) r * ld + i];
        for (int i = 0; i < nk; ++i) {
            const float k = qkv[(size_t) r * ld + nq + i], v = qkv[(size_t) r * ld + nq + nk + i];
            kv_ok = kv_ok && std::fabs(half_to_float(gk[cell * nk + i]) - k) <= std::fabs(k) * 0x1p-11f + 1e-7f &&
                    std::fabs(half_to_float(gv[cell * nk + i]) - v) <= std::fabs(v) * 0x1p-11f + 1e-7f;
        }
    }
    for (size_t c = 0; c < (size_t) cap; ++c)
        for (int i = 0; i < nk && !written[c]; ++i) rest_ok = rest_ok && gk[c * nk + i] == 0 && gv[c * nk + i] == 0;
    check(q_ok, "attn_split: the queries");
    check(kv_ok, "attn_split: the keys and values in their cells, rounded to fp16");
    check(rest_ok, "attn_split: the other cells are left");
}

void embed(cudaStream_t st) {
    const int vocab = 40, width = 3100, rows = 3;
    std::vector<uint16_t> table((size_t) vocab * width);
    for (uint16_t& b : table) b = (uint16_t) (g_rng() & 0x7fff) % 0x4400;   // finite bf16
    const std::vector<int32_t> tok = {7, 39, 0};
    Dev<uint16_t> dt(table);
    Dev<int32_t> dtok(tok);
    Dev<float> out((size_t) rows * width);
    nh::embed_rows(dt.p, dtok.p, rows, width, out.p, st);
    const std::vector<float> got = out.get();
    bool ok = true;
    for (int r = 0; r < rows; ++r)
        for (int i = 0; i < width; ++i) {
            const uint32_t bits = (uint32_t) table[(size_t) tok[r] * width + i] << 16;
            ok = ok && std::memcmp(&got[(size_t) r * width + i], &bits, 4) == 0;
        }
    check(ok, "embed_rows: the table's rows widened");
}

}  // namespace

int main(int argc, char** argv) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        std::printf("skip: no GPU\n");
        return 77;
    }
    const unsigned seed = argc > 1 ? (unsigned) std::strtoul(argv[1], nullptr, 10) : std::random_device{}();
    std::printf("seed %u\n", seed);
    g_rng.seed(seed);
    cudaStream_t st = nullptr;
    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) return 1;
    try {
        embed(st);
        residual(st);
        relu2(st);
        nh::MambaShape a;   // the mini pack's
        a.heads = 16, a.head_dim = 64, a.groups = 2, a.state = 64, a.conv = 4;
        mamba(a, "16x64 state 64", st);
        nh::MambaShape b;   // the release's state and group layout
        b.heads = 16, b.head_dim = 64, b.groups = 8, b.state = 128, b.conv = 4;
        mamba(b, "16x64 state 128", st);
        attention(st);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    cudaStreamDestroy(st);
    std::printf("%s\n", g_failures ? "FAILED" : "all ok");
    return g_failures ? 1 : 0;
}
