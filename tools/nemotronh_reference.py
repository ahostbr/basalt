"""PyTorch (CPU, float32) reference forward of Nemotron-H with a routed MoE: the parity oracle for the engine's
nemotronh port.

The formulas are those of transformers' models/nemotron_h/modeling_nemotron_h.py (Apache-2.0), written as plain torch
ops with the Mamba2 scan as its recurrence: per layer x += mixer(rms(x)); a Mamba2 mixer (in projection, depthwise causal
convolution, the selective state update with the time step clamped below as the full-sequence path clamps it, the gated
group norm, out projection), global causal attention without positions, and the MoE (sigmoid router with a choice bias,
gateless squared-ReLU experts, one shared expert). Every activation stays float32.

Weights come from a .basalt pack (the engine's own weights: MXFP8 and NVFP4 dequantized, BF16 widened).

    python tools/nemotronh_reference.py --pack M.basalt --tokens 1,2,3 --generate 32       # greedy tokens
    python tools/nemotronh_reference.py --pack M.basalt --tokens 1,2,3 --logits-out L.npy  # every row's logits
    python tools/nemotronh_reference.py --pack M.basalt --tokens 1,2,3 --dump DIR          # the stream after each layer

Needs torch and numpy.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
E4M3 = torch.nan_to_num(torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).to(torch.float32), nan=0.0)


def mxfp8_dequant(raw: np.ndarray, rows: int, cols: int) -> torch.Tensor:
    b = torch.from_numpy(raw.reshape(rows, cols // 128, 132).copy())
    sc = b[:, :, :4].to(torch.int32) - 127
    codes = E4M3[b[:, :, 4:].to(torch.int64)].reshape(rows, cols // 128, 4, 32)
    return (codes * torch.pow(2.0, sc.to(torch.float32))[..., None]).reshape(rows, cols)


def nvfp4_dequant(raw: np.ndarray, rows: int, cols: int, scale: float) -> torch.Tensor:
    """ggml NVFP4 rows (type 40): per 64 values four UE4M3 scales, then per 16 values eight bytes, value j in the low
    nibble of byte j and value j + 8 in the high one; times the matrix's FP32 scale."""
    b = torch.from_numpy(raw.reshape(rows, cols // 64, 36).copy())
    s = E4M3[b[:, :, :4].to(torch.int64)]
    q = b[:, :, 4:].to(torch.int64).reshape(rows, cols // 64, 4, 8)
    v = torch.cat([E2M1[q & 15], E2M1[q >> 4]], dim=-1)
    return (v * s[..., None]).reshape(rows, cols) * scale


def rms(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


ENGINE_ACT = False   # --engine-act: activations rounded as the engine's kernels read them


def act(x: torch.Tensor) -> torch.Tensor:
    """x as a product reads it: itself, or with --engine-act its q8_1 blocks (32 values, int8 codes, an fp16 scale)."""
    if not ENGINE_ACT:
        return x
    b = x.reshape(-1, 32)
    amax = b.abs().amax(-1, keepdim=True)
    d = amax / 127.0
    v = b / torch.where(d > 0, d, torch.ones_like(d))
    q = (torch.sign(v) * torch.floor(v.abs() + 0.5)).clamp(-127, 127)
    return (q * d.half().float()).reshape(x.shape)


def f16(x: torch.Tensor) -> torch.Tensor:
    return x.half().float() if ENGINE_ACT else x


class PackWeights:
    """Tensors of a .basalt pack by Basalt name, as float32."""

    def __init__(self, path: str):
        from model_file import ModelFile
        self.mf = ModelFile(path)
        self.meta = json.loads(self.mf.read("meta"))
        self.kv = self.meta["gguf_kv"]
        self.tens = self.meta["tensors"]
        self.gpath, self.goff, _ = self.mf.at("gguf")
        self.elayers = {}
        if "experts" in self.mf.names():
            self.epath, self.eoff, self.esize = self.mf.at("experts")
            for line in self.mf.read("experts.layout").decode().splitlines():
                if line.startswith("#") or not line.strip():
                    continue
                l, _, _, off, blob = (int(x) for x in line.split())
                self.elayers[l] = (off, blob)
        self.cache: dict[str, torch.Tensor] = {}

    def get(self, name: str) -> torch.Tensor:
        if name in self.cache:
            return self.cache[name]
        t = self.tens[name]
        shape = list(reversed(t["shape"]))
        raw = np.fromfile(self.gpath, dtype=np.uint8, count=t["bytes"], offset=self.goff + t["offset"])
        if t["type"] == "F32":
            v = torch.from_numpy(raw.view("<f4").copy()).reshape(shape)
        elif t["type"] == "BF16":
            v = torch.from_numpy(raw.view("<u2").astype(np.int32) << 16).view(torch.float32).reshape(shape)
        elif t["type"] == "MXFP8":
            v = mxfp8_dequant(raw, shape[0], int(np.prod(shape[1:])))
        else:
            raise ValueError(f"{name}: type {t['type']}")
        self.cache[name] = v
        return v

    def expert(self, layer: int, e: int, h: int, ff: int) -> tuple[torch.Tensor, torch.Tensor]:
        """(up [ff][h], down [h][ff]) of expert `e` of MoE layer `layer` (its index among the MoE layers)."""
        off, blob = self.elayers[layer]
        raw = np.fromfile(self.epath, dtype=np.uint8, count=blob, offset=self.eoff + off + e * blob)
        up_b, dn_b = ff * (h // 64 * 36), h * (ff // 64 * 36)
        tail = raw[up_b + dn_b:up_b + dn_b + 16].view("<f4")
        return nvfp4_dequant(raw[:up_b], ff, h, float(tail[1])), nvfp4_dequant(raw[up_b:up_b + dn_b], h, ff, float(tail[2]))


class Model:
    def __init__(self, w: PackWeights):
        self.w = w
        kv, A = w.kv, "nemotronh."
        self.pattern = kv[A + "layer_pattern"]
        self.h = kv[A + "embedding_length"]
        self.eps = float(kv[A + "attention.layer_norm_rms_epsilon"])
        self.n_head, self.n_kv, self.hd = kv[A + "attention.head_count"], kv[A + "attention.head_count_kv"], kv[A + "attention.key_length"]
        self.m_heads, self.m_hd = kv[A + "ssm.head_count"], kv[A + "ssm.head_length"]
        self.m_groups, self.m_state, self.m_conv = kv[A + "ssm.group_count"], kv[A + "ssm.state_size"], kv[A + "ssm.conv_kernel"]
        self.m_inner = self.m_heads * self.m_hd
        self.m_xbc = self.m_inner + 2 * self.m_groups * self.m_state
        self.dt_min = float(kv[A + "ssm.time_step_min"])
        self.n_expert, self.top_k = kv[A + "expert_count"], kv[A + "expert_used_count"]
        self.ff, self.scale = kv[A + "expert_feed_forward_length"], float(kv[A + "expert_weights_scale"])
        self.moe_index = {i: n for n, i in enumerate(i for i, k in enumerate(self.pattern) if k == "E")}
        self.reset()

    def reset(self):
        self.conv = {}      # layer -> the last conv_kernel - 1 rows of xBC
        self.ssm = {}       # layer -> [heads][head_dim][state]
        self.kv_rows = {}   # layer -> (k [t][n_kv][hd], v)
        self.routes = []    # per call and MoE layer: the chosen experts [rows][top_k]

    # ---- mixers: x [T][h] new rows after the rows already seen
    def mamba(self, i: int, x: torch.Tensor) -> torch.Tensor:
        b, w = f"blk.{i}.", self.w
        T, H, P, N, G = x.shape[0], self.m_heads, self.m_hd, self.m_state, self.m_groups
        p = act(x) @ w.get(b + "ssm_in")[:2 * self.m_inner + 2 * G * N + H].T
        z, xbc, dt = p.split([self.m_inner, self.m_xbc, H], dim=-1)
        K = self.m_conv
        hist = self.conv.get(i, torch.zeros(K - 1, self.m_xbc))
        seq = torch.cat([hist, xbc], dim=0)
        self.conv[i] = seq[-(K - 1):].clone()
        cw = w.get(b + "ssm_conv")                                    # [xbc][K]: tap K - 1 is the current row
        xbc = F.silu(sum(seq[k:k + T] * cw[:, k] for k in range(K)) + w.get(b + "ssm_conv_bias"))
        xs, B, C = xbc.split([self.m_inner, G * N, G * N], dim=-1)
        dt = torch.clamp(F.softplus(dt + w.get(b + "ssm_dt_bias")), min=self.dt_min)
        A = -torch.exp(w.get(b + "ssm_a_log"))
        D = w.get(b + "ssm_d")
        state = self.ssm.get(i, torch.zeros(H, P, N))
        y = torch.empty(T, H, P)
        for t in range(T):
            xt = xs[t].view(H, P)
            Bt = B[t].view(G, N).repeat_interleave(H // G, dim=0)
            Ct = C[t].view(G, N).repeat_interleave(H // G, dim=0)
            state = state * torch.exp(dt[t] * A)[:, None, None] + (xt * dt[t][:, None])[:, :, None] * Bt[:, None, :]
            y[t] = (state * Ct[:, None, :]).sum(-1) + D[:, None] * xt
        self.ssm[i] = state
        y = (y.reshape(T, self.m_inner) * F.silu(z)).view(T, G, self.m_inner // G)
        y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).reshape(T, self.m_inner) * w.get(b + "ssm_norm")
        return act(y) @ w.get(b + "ssm_out").T

    def attention(self, i: int, x: torch.Tensor) -> torch.Tensor:
        b, w = f"blk.{i}.", self.w
        T, nh, nk, hd = x.shape[0], self.n_head, self.n_kv, self.hd
        p = act(x) @ w.get(b + "attn_qkv")[:(nh + 2 * nk) * hd].T
        q, k, v = p.split([nh * hd, nk * hd, nk * hd], dim=-1)
        k, v = f16(k).view(T, nk, hd), f16(v).view(T, nk, hd)
        if i in self.kv_rows:
            k, v = torch.cat([self.kv_rows[i][0], k]), torch.cat([self.kv_rows[i][1], v])
        self.kv_rows[i] = (k, v)
        S = k.shape[0]
        q = q.view(T, nk, nh // nk, hd)
        mask = (torch.arange(S)[None, :] > (S - T + torch.arange(T))[:, None])[:, None, None, :]
        if ENGINE_ACT:
            o = self.attention_engine(q, k, v, mask).reshape(T, nh * hd)
        else:
            att = torch.einsum("tkgd,skd->tkgs", q, k) * hd ** -0.5
            att = att.masked_fill(mask, float("-inf")).softmax(-1)
            o = torch.einsum("tkgs,skd->tkgd", att, v).reshape(T, nh * hd)
        return act(o) @ w.get(b + "attn_out").T

    def attention_engine(self, q, k, v, mask, chunk: int = 32) -> torch.Tensor:
        """The attention as the engine's kernel sums it: the scaled query in fp16, scores to base 2, an online softmax over
        chunks of 32 cells whose probabilities enter the value sum in fp16 and the normalizer in fp32."""
        s = torch.einsum("tkgd,skd->tkgs", (q * (math.log2(math.e) * self.hd ** -0.5)).half().float(), k)
        s = s.masked_fill(mask, float("-inf"))
        m = torch.full(s.shape[:-1], float("-inf"))
        l = torch.zeros(s.shape[:-1])
        o = torch.zeros(*s.shape[:-1], self.hd)
        for c0 in range(0, s.shape[-1], chunk):
            sc = s[..., c0:c0 + chunk]
            mn = torch.maximum(m, sc.amax(-1))
            p = torch.exp2(sc - mn[..., None])
            al = torch.exp2(m - mn)
            l = l * al + p.sum(-1)
            o = o * al[..., None] + torch.einsum("tkgs,skd->tkgd", p.half().float(), v[c0:c0 + chunk])
            m = mn
        return o / l[..., None]

    def moe(self, i: int, x: torch.Tensor) -> torch.Tensor:
        b, w = f"blk.{i}.", self.w
        s = torch.sigmoid(x @ w.get(b + "moe_router").T)
        idx = (s + w.get(b + "moe_router_bias")).topk(self.top_k, dim=-1).indices
        wt = s.gather(1, idx)
        wt = wt / (wt.sum(-1, keepdim=True) + 1e-20) * self.scale
        self.routes.append(idx.clone())
        xq = act(x)
        out = act(relu2(xq @ w.get(b + "shexp_up").T)) @ w.get(b + "shexp_down").T
        li = self.moe_index[i]
        for e in idx.unique().tolist():   # one expert in memory at a time: the release's are 40 MB each as float
            up, dn = w.expert(li, e, self.h, self.ff)
            t, j = (idx == e).nonzero(as_tuple=True)
            out[t] += wt[t, j, None] * (act(relu2(xq[t] @ up.T)) @ dn.T)
        return out

    def forward(self, tokens, dump=None, last=False) -> torch.Tensor:
        """The logits [T][vocab] of new `tokens` after the rows already seen (`last`: of the last row alone)."""
        w = self.w
        x = w.get("token_embd")[torch.as_tensor(tokens, dtype=torch.int64)].clone()
        for i, kind in enumerate(self.pattern):
            hn = rms(x, w.get(f"blk.{i}.norm"), self.eps)
            x = x + (self.mamba(i, hn) if kind == "M" else self.attention(i, hn) if kind == "*" else self.moe(i, hn))
            if dump is not None:
                dump.append(x.clone())
        vocab = w.kv["nemotronh.vocab_size"]
        if last:
            x = x[-1:]
        return act(rms(x, w.get("output_norm"), self.eps)) @ w.get("output")[:vocab].T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--tokens", required=True, help="comma-separated token ids, or @FILE holding them")
    ap.add_argument("--generate", type=int, default=0, help="greedy tokens to generate after the prompt")
    ap.add_argument("--logits-out", help="write every prompt row's logits [T][vocab] as .npy")
    ap.add_argument("--dump", metavar="DIR", help="write the stream after each layer for the prompt rows as layer_NN.npy")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--dump-at", metavar="P,..", help="with --chunk and --dump: the stream of the 16 rows at each position, into DIR/at_P")
    ap.add_argument("--logits-at", metavar="N,..", help="with --chunk and --dump: the last row's logits after each prefix of N tokens, into DIR/logits_N.npy")
    ap.add_argument("--chunk", type=int, default=0, help="read the prompt this many rows at a time (a long prompt's memory); the logits are then the last row's")
    ap.add_argument("--engine-act", action="store_true",
                    help="round activations as the engine does: q8_1 blocks into every product, fp16 keys and values")
    a = ap.parse_args()
    global ENGINE_ACT
    ENGINE_ACT = a.engine_act
    torch.set_num_threads(a.threads)
    torch.set_grad_enabled(False)
    m = Model(PackWeights(a.pack))
    text = pathlib.Path(a.tokens[1:]).read_text() if a.tokens.startswith("@") else a.tokens
    tokens = [int(t) for t in text.split(",") if t.strip()]
    dump = [] if a.dump and not a.dump_at and not a.logits_at else None
    if a.chunk:
        at = sorted(int(p) for p in a.dump_at.split(",")) if a.dump_at else []
        ends = sorted(int(p) for p in a.logits_at.split(",")) if a.logits_at else []
        cuts = sorted(set(list(range(0, len(tokens), a.chunk)) + at + [min(p + 16, len(tokens)) for p in at] + ends + [len(tokens)]))
        for i, j in zip(cuts, cuts[1:]):
            rows = [] if i in at else None
            logits = m.forward(tokens[i:j], rows, last=True)
            if rows is not None:   # the stream after each layer for the 16 rows at i
                d = pathlib.Path(a.dump) / f"at_{i}"
                d.mkdir(parents=True, exist_ok=True)
                for n, x in enumerate(rows):
                    np.save(d / f"layer_{n:02d}.npy", x.numpy())
            if j in ends:   # the logits after a prefix of j tokens
                d = pathlib.Path(a.dump)
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / f"logits_{j}.npy", logits.numpy())
            print(f"rows {j}", file=sys.stderr, flush=True)
    else:
        logits = m.forward(tokens, dump)
    if a.logits_out:
        np.save(a.logits_out, logits.numpy())
    if a.dump and dump:
        d = pathlib.Path(a.dump)
        d.mkdir(parents=True, exist_ok=True)
        for i, x in enumerate(dump):
            np.save(d / f"layer_{i:02d}.npy", x.numpy())
    out = []
    nxt = int(logits[-1].argmax())
    for _ in range(a.generate):
        out.append(nxt)
        nxt = int(m.forward([nxt])[-1].argmax())
    print(json.dumps({"prompt": tokens, "next": int(logits[-1].argmax()), "generated": out}))


if __name__ == "__main__":
    main()
