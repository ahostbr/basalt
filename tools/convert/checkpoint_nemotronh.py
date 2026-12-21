"""A nemotronh pack (NVIDIA Nemotron-H with a routed MoE: Mamba2 mixers, global attention without positions, gateless
squared-ReLU experts beside one shared expert) straight from a Model Optimizer NVFP4 checkpoint (config.json,
model-NNNNN-of-NNNNN.safetensors, tokenizer.json, tokenizer_config.json, chat_template.jinja), for
tools/convert/convert.py.

  experts             per MoE layer, n_expert blobs of [up | down] in ggml NVFP4 (type 40): the checkpoint's E2M1 codes
                      and UE4M3 scales, the nibbles moved into 64-value blocks, then FP32 {s_up, s_up, s_down, 0}
  experts.layout      one `layer 40 40 offset blob_bytes` line per MoE layer, in layer order
  gguf                every other tensor under Basalt's nemotronh names:
                        - the Mamba2 projections, the attention projections, the shared experts and the output head:
                          MXFP8 (type 46) with the smallest power-of-two scale per 32 values, one rounding from BF16
                        - routers and the token embedding: BF16 as stored
                        - norms, convolutions, Mamba2's A_log / D / dt_bias, router biases: F32
  tokenizer/*, meta   from config.json and the tokenizer files

--drafter DIR adds a DFlash 2 block drafter for the model (a DFlash2DraftModel release: config.json and one
model.safetensors of BF16 tensors) as dflash.* tensors of the gguf section:
  dflash.fc.J         the feature projection [H][T H] cut by columns into one [H][H] matrix per target layer J
  dflash.blk.L.attn_q / attn_k / attn_v / attn_output / ffn_gate / ffn_up / ffn_down / attn_conv.weight /
  ffn_conv.weight, dflash.selector.hidden
                      MXFP8 as the model's own projections
  dflash.selector.pred / succ
                      the selector's codebooks [vocab][rank], BF16 as stored
  the norms and the convolutions' base kernels [2][2][H]: F32
The drafter has no embedding or head: it reads the model's.

Needs numpy.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import pathlib
import sys
import tempfile
import time

import numpy as np

import checkpoint as C
import model_sections as S
from checkpoint_experts import nvfp4_rows
from fp8_fp4_codecs import _e4m3_f32_into

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import TENSOR_ALIGN, Stream  # noqa: E402

ARCH = "nemotronh"
NVFP4, MXFP8 = 40, 46
TYPE_ID = {"F32": 0, "BF16": 30, "MXFP8": MXFP8}
EXPERTS_PER_JOB = 8
ROWS_PER_JOB = 2048
TEXT = "backbone."
# the pre-tokenizer split of the release's tokenizer.json (the cased-letter expression without contractions, one digit a piece)
SPLIT = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
         r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
         r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def pad16(n: int) -> int:
    return (n + 15) // 16 * 16


def mxfp8_rows(x: np.ndarray) -> bytes:
    """[rows][K] values as MXFP8 (type 46): per 32 values the smallest power of two that brings their largest magnitude
    within E4M3's 448, the codes rounded to nearest even."""
    rows, K = x.shape
    if K % 128:
        raise S.ConvertError(f"an MXFP8 matrix has a multiple of 128 columns, not {K}")
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(rows, K // 32, 32)
    au = np.abs(b).max(axis=2).view(np.uint32)
    exp = (au >> np.uint32(23)).astype(np.int32)
    if (exp == 255).any():
        raise S.ConvertError("non-finite weight")
    e = np.where(exp > 0, exp - 135 + ((au & np.uint32(0x7FFFFF)) > np.uint32(0x600000)), -127)
    e = np.clip(e, -127, 127)
    work = np.ldexp(b, -e[:, :, None]).astype(np.float32)
    np.clip(work, -448.0, 448.0, out=work)
    flat = work.reshape(-1)
    codes = np.empty(flat.size, dtype=np.uint8)
    step = min(flat.size, 1 << 16)
    _e4m3_f32_into(flat, codes, np.empty(step, np.uint32), np.empty(step, np.uint32), np.empty(step, np.uint32),
                   np.empty(step, np.bool_), keep_neg_zero=False)
    out = np.empty((rows, K // 128, 132), dtype=np.uint8)
    out[:, :, :4] = (e + 127).astype(np.uint8).reshape(rows, K // 128, 4)
    out[:, :, 4:] = codes.reshape(rows, K // 128, 128)
    return out.tobytes()


class Checkpoint(C.Checkpoint):
    def need(self, name: str, dtype, shape=None):
        if name not in self.t:
            raise S.ConvertError(f"{self.dir.name}: no tensor {name}")
        _, _, dt, sh, _ = self.t[name]
        if dt not in ((dtype,) if isinstance(dtype, str) else dtype) or (shape is not None and sh != list(shape)):
            raise S.ConvertError(f"{name} is {dt} {sh}, expected {dtype} {list(shape) if shape is not None else ''}")

    def f32(self, name: str) -> float:
        self.need(name, "F32")
        v = self.values(name).reshape(-1)
        if v.size != 1:
            raise S.ConvertError(f"{name} holds {v.size} values, expected one")
        return float(v[0])


class Geometry:
    """The model's shape from config.json, checked against what the engine runs."""

    def __init__(self, ck: Checkpoint):
        c = ck.config
        if c.get("model_type") != "nemotron_h":
            raise S.ConvertError(f"config.json: model_type {c.get('model_type')!r}, expected 'nemotron_h'")
        for k, want in (("mlp_hidden_act", "relu2"), ("mamba_hidden_act", "silu"), ("use_conv_bias", True),
                        ("use_bias", False), ("mamba_proj_bias", False), ("mlp_bias", False), ("attention_bias", False),
                        ("n_group", 1), ("topk_group", 1), ("norm_topk_prob", True), ("n_shared_experts", 1),
                        ("tie_word_embeddings", False)):
            if c.get(k, want) != want:
                raise S.ConvertError(f"config.json: {k} = {c.get(k)!r}; the engine runs {want!r}")
        self.pattern = c["hybrid_override_pattern"]
        if len(self.pattern) != int(c["num_hidden_layers"]):
            raise S.ConvertError("config.json: hybrid_override_pattern does not cover num_hidden_layers")
        if set(self.pattern) - set("M*E"):
            raise S.ConvertError(f"config.json: layers {sorted(set(self.pattern) - set('M*E'))}; the engine runs M, * and E")
        self.moe = [i for i, k in enumerate(self.pattern) if k == "E"]
        self.h = int(c["hidden_size"])
        self.vocab = int(c["vocab_size"])
        self.eps = float(c["layer_norm_epsilon"])
        self.context = int(c["max_position_embeddings"])
        self.m_heads = int(c["mamba_num_heads"])
        self.m_hd = int(c["mamba_head_dim"])
        self.m_inner = self.m_heads * self.m_hd
        self.m_groups = int(c["n_groups"])
        self.m_state = int(c["ssm_state_size"])
        self.m_conv = int(c["conv_kernel"])
        self.m_xbc = self.m_inner + 2 * self.m_groups * self.m_state
        self.m_in = 2 * self.m_inner + 2 * self.m_groups * self.m_state + self.m_heads
        self.n_head = int(c["num_attention_heads"])
        self.n_kv = int(c["num_key_value_heads"])
        self.hd = int(c["head_dim"])
        self.n_expert = int(c["n_routed_experts"])
        self.top_k = int(c["num_experts_per_tok"])
        self.ff = int(c["moe_intermediate_size"])
        self.ff_sh = int(c["moe_shared_expert_intermediate_size"])
        self.scale = float(c["routed_scaling_factor"])
        q = c.get("quantization_config") or {}
        if self.moe and q.get("quant_algo") != "NVFP4":
            raise S.ConvertError(f"config.json: quant_algo {q.get('quant_algo')!r}; the routed experts are read as NVFP4")
        if self.h % 128 or self.m_inner % 128 or self.ff_sh % 128:
            raise S.ConvertError("config.json: hidden_size, the Mamba2 inner width and the shared expert's width must be "
                                 "multiples of 128 (MXFP8 rows)")
        if self.ff % 64 or self.n_expert % 32 or self.n_expert > 512:
            raise S.ConvertError("config.json: moe_intermediate_size must be a multiple of 64, n_routed_experts a multiple "
                                 "of 32 up to 512")
        if self.hd != 128 or self.n_head % self.n_kv or self.n_head // self.n_kv > 16:
            raise S.ConvertError("config.json: the engine's attention runs head_dim 128 and at most 16 heads a KV head")
        if self.m_heads % self.m_groups or self.vocab % 16:
            raise S.ConvertError("config.json: mamba_num_heads must divide into n_groups, vocab_size be a multiple of 16")


class Plan:
    """The gguf section: (name, type, [rows, cols] or [n], bytes or an MXFP8 job spec, how)."""

    def __init__(self, ck: Checkpoint, g: Geometry):
        self.ck, self.g = ck, g
        self.items: list[tuple[str, str, list[int], object, str]] = []
        H = g.h
        q_rows, kv_rows = g.n_head * g.hd, g.n_kv * g.hd
        for i, kind in enumerate(g.pattern):
            p, b = f"{TEXT}layers.{i}.", f"blk.{i}."
            m = p + "mixer."
            self.f32(b + "norm", p + "norm.weight", [H])
            if kind == "M":
                self.mx(b + "ssm_in", [m + "in_proj.weight"], [g.m_in], H)
                self.f32(b + "ssm_conv", m + "conv1d.weight", [g.m_xbc, g.m_conv], src_shape=[g.m_xbc, 1, g.m_conv])
                self.f32(b + "ssm_conv_bias", m + "conv1d.bias", [g.m_xbc])
                self.f32(b + "ssm_a_log", m + "A_log", [g.m_heads])
                self.f32(b + "ssm_d", m + "D", [g.m_heads])
                self.f32(b + "ssm_dt_bias", m + "dt_bias", [g.m_heads])
                self.f32(b + "ssm_norm", m + "norm.weight", [g.m_inner])
                self.mx(b + "ssm_out", [m + "out_proj.weight"], [H], g.m_inner)
            elif kind == "*":
                self.mx(b + "attn_qkv", [m + "q_proj.weight", m + "k_proj.weight", m + "v_proj.weight"],
                        [q_rows, kv_rows, kv_rows], H)
                self.mx(b + "attn_out", [m + "o_proj.weight"], [H], q_rows)
            else:
                self.bf16(b + "moe_router", m + "gate.weight", [g.n_expert, H])
                self.f32(b + "moe_router_bias", m + "gate.e_score_correction_bias", [g.n_expert])
                self.mx(b + "shexp_up", [m + "shared_experts.up_proj.weight"], [g.ff_sh], H)
                self.mx(b + "shexp_down", [m + "shared_experts.down_proj.weight"], [H], g.ff_sh)
        self.f32("output_norm", TEXT + "norm_f.weight", [H])
        self.bf16("token_embd", TEXT + "embeddings.weight", [g.vocab, H])
        self.mx("output", ["lm_head.weight"], [g.vocab], H)

    def f32(self, name, src, shape, src_shape=None, ck=None):
        ck = ck or self.ck
        ck.need(src, ("BF16", "F32"), src_shape or shape)
        self.items.append((name, "F32", shape, lambda: ck.values(src).astype("<f4").tobytes(), "f32"))

    def bf16(self, name, src, shape, ck=None):
        ck = ck or self.ck
        ck.need(src, "BF16", shape)
        self.items.append((name, "BF16", shape, lambda: ck.raw(src).tobytes(), "bf16"))

    def mx(self, name, srcs, rows, cols, ck=None, col0=0, src_cols=None):
        """BF16 matrices stacked by rows into one MXFP8 matrix, zero rows added up to a multiple of 16. `col0`,
        `src_cols`: the matrix is columns col0 .. col0 + cols - 1 of sources src_cols wide."""
        ck = ck or self.ck
        for s, r in zip(srcs, rows):
            ck.need(s, "BF16", [r, src_cols or cols])
        self.items.append((name, "MXFP8", [pad16(sum(rows)), cols], ("mx", srcs, rows, cols, ck, col0, src_cols or cols),
                           "mxfp8_own"))

    @staticmethod
    def type_bytes(type_name, shape):
        n = int(np.prod(shape))
        return {"F32": 4 * n, "BF16": 2 * n, "MXFP8": n // 128 * 132}[type_name]

    def mx_jobs(self, spec):
        _, srcs, rows, cols, ck, col0, src_cols = spec
        for s, r in zip(srcs, rows):
            path, off, _, _, _ = ck.t[s]
            for r0 in range(0, r, ROWS_PER_JOB):
                yield ("mx", path, off, r0, min(r, r0 + ROWS_PER_JOB), cols, col0, src_cols)

    def mx_chunks(self, pool, name, spec):
        _, _, rows, cols = spec[:4]
        for blob in S.bounded_imap(pool, _job, self.mx_jobs(spec), 8):
            if isinstance(blob, str):
                raise S.ConvertError(f"{name}: {blob}")
            yield blob
        pad = pad16(sum(rows)) - sum(rows)
        if pad:
            yield bytes(pad * cols // 128 * 132)


def _job(args):
    kind = args[0]
    if kind == "mx":
        _, path, off, r0, r1, cols, col0, src_cols = args
        raw = np.fromfile(path, dtype="<u2", count=(r1 - r0) * src_cols, offset=off + r0 * src_cols * 2)
        raw = np.ascontiguousarray(raw.reshape(r1 - r0, src_cols)[:, col0:col0 + cols])
        w = (raw.astype(np.uint32) << np.uint32(16)).view(np.float32)
        try:
            return mxfp8_rows(w)
        except S.ConvertError as e:
            return str(e)
    if kind == "experts":
        out = []
        for label, mats, tail in args[1]:
            for wp, woff, sp, soff, rows, cols in mats:
                codes = np.fromfile(wp, np.uint8, rows * cols // 2, offset=woff).reshape(rows, cols // 2)
                sc = np.fromfile(sp, np.uint8, rows * cols // 16, offset=soff).reshape(rows, cols // 16)
                if (sc & 0x80).any() or (sc == 0x7F).any():
                    return f"{label}: a UE4M3 scale with the sign bit set or NaN"
                out.append(nvfp4_rows(codes, sc).tobytes())
            out.append(tail)
        return b"".join(out)
    return f"unknown job {kind}"


D_MX = {   # pack suffix under dflash.blk.L. -> release name under layers.L.
    "attn_q": "self_attn.q_proj.weight", "attn_k": "self_attn.k_proj.weight", "attn_v": "self_attn.v_proj.weight",
    "attn_output": "self_attn.o_proj.weight", "ffn_gate": "mlp.gate_proj.weight", "ffn_up": "mlp.up_proj.weight",
    "ffn_down": "mlp.down_proj.weight", "attn_conv.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv.weight": "mlp_conv.kernel_projection.weight",
}
D_F32 = {   # the same for the vectors: (release name, values; 0: the model's width)
    "attn_norm": ("input_layernorm.weight", 0), "ffn_norm": ("post_attention_layernorm.weight", 0),
    "attn_q_norm": ("self_attn.q_norm.weight", 1), "attn_k_norm": ("self_attn.k_norm.weight", 1),
    "attn_conv.base": ("attention_conv.base_kernel", 4), "ffn_conv.base": ("mlp_conv.base_kernel", 4),
}


class DraftGeometry:
    """The drafter's shape from its config.json, checked against the model's and against what the engine runs."""

    def __init__(self, dck: Checkpoint, g: Geometry):
        c = dck.config
        if c.get("architectures") != ["DFlash2DraftModel"]:
            raise S.ConvertError(f"{dck.dir}: not a DFlash2DraftModel")
        dc = c.get("dflash_config") or {}
        self.layers = int(c["num_hidden_layers"])
        self.h, self.ff, self.vocab = int(c["hidden_size"]), int(c["intermediate_size"]), int(c["vocab_size"])
        self.n_head, self.n_kv, self.hd = int(c["num_attention_heads"]), int(c["num_key_value_heads"]), int(c["head_dim"])
        self.eps = float(c["rms_norm_eps"])
        rope = c.get("rope_parameters") or {}
        self.theta = float(rope.get("rope_theta", c.get("rope_theta", 0)))
        self.window = int(c["sliding_window"])
        self.causal = bool(c.get("is_causal", False))
        self.block = int(dc["block_size"])
        self.mask = int(dc["mask_token_id"])
        self.targets = [int(t) for t in dc["target_layer_ids"]]
        self.conv_kernel, self.conv_group = int(dc["conv_kernel_size"]), int(dc["conv_group_size"])
        self.rank, self.top_k = int(dc["selector_rank"]), int(dc["selector_top_k"])
        if self.h != g.h or self.vocab != g.vocab or int(c.get("draft_vocab_size", self.vocab)) != g.vocab:
            raise S.ConvertError(f"{dck.dir}: the drafter's width or vocabulary differs from the model's")
        if not self.targets or self.targets != sorted(set(self.targets)) or self.targets[0] < 0 \
                or self.targets[-1] >= len(g.pattern) - 1:
            raise S.ConvertError(f"{dck.dir}: target layers {self.targets}; the engine taps rising layers before the last")
        for k, want in (("hidden_act", "silu"), ("attention_bias", False), ("use_gemma_norm", False),
                        ("attention_sink_bias", False), ("has_embed_tokens", False), ("use_sliding_window", True)):
            if c.get(k, want) != want:
                raise S.ConvertError(f"{dck.dir}: {k} = {c.get(k)!r}; the engine runs {want!r}")
        for k, want in (("output_multiplier", 1.0), ("final_logit_softcapping", None), ("projector_type", None),
                        ("attention_value_scale", None), ("attention_sink_bias", False), ("attention_mode", "gqa")):
            if dc.get(k, want) != want:
                raise S.ConvertError(f"{dck.dir}: dflash_config.{k} = {dc.get(k)!r}; the engine runs {want!r}")
        if set(c.get("layer_types", [])) != {"sliding_attention"} or rope.get("rope_type", "default") != "default" \
                or rope.get("use_fope", False) or float(rope.get("partial_rotary_factor", 1.0)) != 1.0 or self.theta <= 0:
            raise S.ConvertError(f"{dck.dir}: the engine runs sliding-window layers with the default rotation of whole heads")
        if self.conv_kernel != 2 or self.h % self.conv_group or (4 * self.h // self.conv_group) % 16:
            raise S.ConvertError(f"{dck.dir}: the engine runs two-tap convolutions over whole groups")
        if not 0 <= self.mask < self.vocab or not 2 <= self.block <= 16:
            raise S.ConvertError(f"{dck.dir}: mask token {self.mask} or block {self.block} out of range")
        if not 1 <= self.top_k <= 64 or self.rank % 32 or not 0 < self.rank <= 1024:
            raise S.ConvertError(f"{dck.dir}: selector rank {self.rank} / top-k {self.top_k}")
        if self.hd != 128 or self.n_head % self.n_kv or self.ff % 128 or (self.n_head * self.hd) % 128:
            raise S.ConvertError(f"{dck.dir}: the engine runs heads of 128 and MXFP8 rows of whole 128-value blocks")

    def kv(self) -> dict:
        A = ARCH + ".dflash."
        return {A + "block_count": self.layers, A + "block_size": self.block, A + "mask_token_id": self.mask,
                A + "target_layers": self.targets, A + "conv_kernel": self.conv_kernel, A + "conv_group": self.conv_group,
                A + "selector_rank": self.rank, A + "selector_top_k": self.top_k, A + "sliding_window": self.window,
                A + "causal": int(self.causal), A + "attention.head_count": self.n_head,
                A + "attention.head_count_kv": self.n_kv, A + "attention.key_length": self.hd,
                A + "feed_forward_length": self.ff, A + "rope.freq_base": C.f32(self.theta),
                A + "attention.layer_norm_rms_epsilon": C.f32(self.eps)}


def add_drafter(plan: Plan, dck: Checkpoint) -> DraftGeometry:
    """The drafter's tensors appended to `plan` from the drafter release `dck`."""
    dg = DraftGeometry(dck, plan.g)
    H, n = dg.h, len(dg.targets)
    qd, kd, dyn = dg.n_head * dg.hd, dg.n_kv * dg.hd, 4 * H // dg.conv_group
    for j in range(n):
        plan.mx(f"dflash.fc.{j}", ["fc.weight"], [H], H, ck=dck, col0=j * H, src_cols=n * H)
    plan.f32("dflash.hidden_norm", "hidden_norm.weight", [H], ck=dck)
    plan.f32("dflash.norm", "norm.weight", [H], ck=dck)
    plan.mx("dflash.selector.hidden", ["candidate_selector.hidden_projection.weight"], [dg.rank], H, ck=dck)
    plan.bf16("dflash.selector.pred", "candidate_selector.predecessor_codebook", [dg.vocab, dg.rank], ck=dck)
    plan.bf16("dflash.selector.succ", "candidate_selector.successor_codebook", [dg.vocab, dg.rank], ck=dck)
    shapes = {"attn_q": (qd, H), "attn_k": (kd, H), "attn_v": (kd, H), "attn_output": (H, qd), "ffn_gate": (dg.ff, H),
              "ffn_up": (dg.ff, H), "ffn_down": (H, dg.ff), "attn_conv.weight": (dyn, H), "ffn_conv.weight": (dyn, H)}
    used = {"fc.weight", "hidden_norm.weight", "norm.weight"} | {s for s in dck.t if s.startswith("candidate_selector.")}
    for l in range(dg.layers):
        P, b = f"layers.{l}.", f"dflash.blk.{l}."
        for suf, src in D_MX.items():
            rows, cols = shapes[suf]
            plan.mx(b + suf, [P + src], [rows], cols, ck=dck)
            used.add(P + src)
        for suf, (src, kind) in D_F32.items():
            if kind == 4:
                plan.f32(b + suf, P + src, [4 * H], src_shape=[2, 2, H], ck=dck)
            else:
                plan.f32(b + suf, P + src, [dg.hd if kind else H], ck=dck)
            used.add(P + src)
    left = sorted(set(dck.t) - used)
    if left:
        raise S.ConvertError("drafter tensors with no pack counterpart: " + ", ".join(left[:8]))
    return dg


class Experts:
    """The `experts` section: per MoE layer n_expert blobs of [up | down] in ggml NVFP4 and the FP32 scale tail."""

    def __init__(self, ck: Checkpoint, g: Geometry):
        self.ck, self.g = ck, g
        self.blob_bytes = g.ff * S.nvfp4_row_bytes(g.h) + g.h * S.nvfp4_row_bytes(g.ff) + S.NVFP4_TAIL
        self.roles = (("up_proj", g.ff, g.h), ("down_proj", g.h, g.ff))
        self.layers = []
        off = 0
        for li, i in enumerate(g.moe):
            for e in range(g.n_expert):
                for role, rows, cols in self.roles:
                    b = f"{TEXT}layers.{i}.mixer.experts.{e}.{role}."
                    ck.need(b + "weight", "U8", [rows, cols // 2])
                    ck.need(b + "weight_scale", "F8_E4M3", [rows, cols // 16])
                    ck.need(b + "weight_scale_2", "F32")
            self.layers.append((li, off, self.blob_bytes))
            off += self.blob_bytes * g.n_expert
        self.total = off

    def layout_text(self) -> bytes:
        head = (f"# experts v6: layer gu_type d_type offset blob_bytes (n_expert {self.g.n_expert}, total {self.total}; "
                f"blob [up | down], no gate, then FP32 {{s_up, s_up, s_down, 0}})\n")
        return (head + "".join(f"{l} {NVFP4} {NVFP4} {o} {b}\n" for l, o, b in self.layers)).encode()

    def jobs(self):
        g = self.g
        for i in g.moe:
            for e0 in range(0, g.n_expert, EXPERTS_PER_JOB):
                batch = []
                for e in range(e0, min(g.n_expert, e0 + EXPERTS_PER_JOB)):
                    mats, s2 = [], []
                    for role, rows, cols in self.roles:
                        b = f"{TEXT}layers.{i}.mixer.experts.{e}.{role}."
                        wp, woff, _, _, _ = self.ck.t[b + "weight"]
                        sp, soff, _, _, _ = self.ck.t[b + "weight_scale"]
                        mats.append((wp, woff, sp, soff, rows, cols))
                        v = self.ck.f32(b + "weight_scale_2")
                        if not np.isfinite(v) or v <= 0:
                            raise S.ConvertError(f"{b}weight_scale_2 is {v}")
                        s2.append(v)
                    tail = np.array([s2[0], s2[0], s2[1], 0.0], "<f4").tobytes()
                    batch.append((f"layer {i} expert {e}", mats, tail))
                yield ("experts", batch)


def model_kv(ck: Checkpoint, g: Geometry, name: str) -> dict:
    d = ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8")) if (d / "generation_config.json").is_file() else {}
    card = C.front_matter(d / "README.md")
    A = ARCH + "."
    kv = {"general.architecture": ARCH, "general.type": "model", "general.name": name}
    if "license" in card:
        kv["general.license"] = card["license"]
    for k, key in (("top_k", "general.sampling.top_k"), ("top_p", "general.sampling.top_p"),
                   ("temperature", "general.sampling.temp")):
        if k in gen:
            kv[key] = int(gen[k]) if k == "top_k" else C.f32(gen[k])
    kv.update({
        A + "block_count": len(g.pattern),
        A + "layer_pattern": g.pattern,
        A + "context_length": g.context,
        A + "embedding_length": g.h,
        A + "vocab_size": g.vocab,
        A + "attention.layer_norm_rms_epsilon": C.f32(g.eps),
        A + "attention.head_count": g.n_head,
        A + "attention.head_count_kv": g.n_kv,
        A + "attention.key_length": g.hd,
        A + "ssm.head_count": g.m_heads,
        A + "ssm.head_length": g.m_hd,
        A + "ssm.group_count": g.m_groups,
        A + "ssm.state_size": g.m_state,
        A + "ssm.conv_kernel": g.m_conv,
        A + "expert_count": g.n_expert,
        A + "expert_used_count": g.top_k,
        A + "expert_feed_forward_length": g.ff,
        A + "expert_shared_feed_forward_length": g.ff_sh,
        A + "expert_weights_scale": C.f32(g.scale),
        A + "expert_layer_count": len(g.moe),
        "general.file_type": NVFP4,
        "general.quantization_version": 2,
    })
    kv.update(C.tokenizer_kv(ck, ARCH, SPLIT))
    eos = gen.get("eos_token_id", ck.config.get("eos_token_id"))
    if eos is not None:
        kv[A + "eos_token_ids"] = [int(x) for x in (eos if isinstance(eos, list) else [eos])]
    return kv


def build(a, Job, fingerprint, die) -> None:
    import tokenizer
    out = pathlib.Path(a.out)
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = Checkpoint(a.checkpoint)
        g = Geometry(ck)
        plan = Plan(ck, g)
        dck = Checkpoint(a.drafter, single=True) if getattr(a, "drafter", None) else None
        dg = add_drafter(plan, dck) if dck else None
        experts = Experts(ck, g)
        name = a.name or "Nemotron-H NVFP4"
        kv = model_kv(ck, g, name)
        if dg:
            kv.update(dg.kv())
    except S.ConvertError as e:
        die(str(e))
    partial, w = S.stage_pack(out)
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)

            def expert_chunks():
                for blob in S.bounded_imap(pool, _job, experts.jobs(), 8):
                    if isinstance(blob, str):
                        raise S.ConvertError(blob)
                    yield blob
            job.chunks("experts", expert_chunks())
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            parts = []
            for name_, type_name, shape, fn, _ in plan.items:
                nbytes = Plan.type_bytes(type_name, shape)
                if isinstance(fn, tuple):
                    parts.append(Stream(nbytes, plan.mx_chunks(pool, name_, fn)))
                else:
                    data = fn()
                    if len(data) != nbytes:
                        raise S.ConvertError(f"{name_}: {len(data)} bytes, expected {nbytes}")
                    parts.append(data)
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {}
            for (name_, type_name, shape, fn, how), off in zip(plan.items, offs):
                tens[name_] = {"type": type_name, "type_id": TYPE_ID[type_name], "shape": list(reversed(shape)),
                               "bytes": Plan.type_bytes(type_name, shape), "offset": off, "how": how}
                if isinstance(fn, tuple):
                    tens[name_]["rows"] = list(fn[2])
            meta = {
                "format": "basalt",
                "version": 2,
                "name": name,
                "arch": ARCH,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck.shards],
                "gguf_kv": kv,
                "tensors": tens,
                "config": ck.config,
                "checkpoint": {
                    "dir": pathlib.Path(a.checkpoint).name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "tokenizer_sha256": hashlib.sha256((ck.dir / "tokenizer.json").read_bytes()).hexdigest(),
                    "experts_nvfp4": "up_proj / down_proj E2M1 codes and UE4M3 block scales as stored (nibbles moved "
                                     "into ggml NVFP4 blocks, type 40), weight_scale_2 in each blob's FP32 tail",
                    "mxfp8_own": "BF16 rounded once to E4M3 under the smallest power-of-two block-32 scale",
                },
            }
            if dck:
                meta["drafter"] = {"dir": dck.dir.name,
                                   "config_sha256": hashlib.sha256((dck.dir / "config.json").read_bytes()).hexdigest(),
                                   "sources": [{"path": p.name, "size": p.stat().st_size,
                                                "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)}
                                               for p in dck.shards]}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    S.publish_pack(partial, out, a.force)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
