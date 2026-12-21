"""End-to-end tests for tools/convert/checkpoint_nemotronh.py: a synthetic mini Nemotron-H checkpoint (two Mamba2
layers, one attention layer, three MoE layers, a small byte-level tokenizer) is converted with convert.py --checkpoint;
the pack's sections, tensor table, bit-exact NVFP4 experts, MXFP8 roundings and metadata are checked.

    python tools/convert/test_checkpoint_nemotronh.py --make DIR      # only write the mini checkpoint to DIR
"""
from __future__ import annotations

import json
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import checkpoint_nemotronh as N  # noqa: E402
from checkpoint_experts import nvfp4_quantize, nvfp4_rows  # noqa: E402
from model_file import ModelFile  # noqa: E402
from test_checkpoint import needs_regex  # noqa: E402

SPECIALS = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_RESULTS]",
            "[/TOOL_RESULTS]", "[TOOL_CALLS]", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
            "</tool_call>"]


def config() -> dict:
    return {
        "model_type": "nemotron_h", "hidden_size": 256, "num_hidden_layers": 6, "hybrid_override_pattern": "ME*EME",
        "vocab_size": 512, "layer_norm_epsilon": 1e-05, "max_position_embeddings": 4096, "tie_word_embeddings": False,
        "mamba_num_heads": 16, "mamba_head_dim": 64, "n_groups": 2, "ssm_state_size": 64, "conv_kernel": 4,
        "chunk_size": 128, "time_step_min": 0.001, "mamba_hidden_act": "silu", "use_conv_bias": True, "use_bias": False,
        "mamba_proj_bias": False, "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 128,
        "attention_bias": False, "n_routed_experts": 32, "num_experts_per_tok": 6, "moe_intermediate_size": 128,
        "intermediate_size": 128, "moe_shared_expert_intermediate_size": 256, "n_shared_experts": 1, "n_group": 1,
        "topk_group": 1, "norm_topk_prob": True, "routed_scaling_factor": 2.5, "mlp_hidden_act": "relu2",
        "mlp_bias": False, "bos_token_id": 1, "eos_token_id": 11, "pad_token_id": 0,
        "quantization_config": {"quant_algo": "NVFP4", "quant_method": "modelopt"},
    }


def tokenizer_files() -> tuple[dict, dict]:
    import tokenizer as T
    b2u = T.bytes_to_unicode()
    vocab = {t: i for i, t in enumerate(SPECIALS)}
    for b in range(256):
        vocab[b2u[b]] = len(vocab)
    merges = [("t", "h"), ("th", "e"), ("i", "n")]
    for a, b in merges:
        vocab[a + b] = len(vocab)
    tj = {
        "model": {"type": "BPE", "vocab": vocab, "merges": [list(m) for m in merges], "ignore_merges": True},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": N.SPLIT}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]},
        "added_tokens": [{"id": i, "content": t, "special": i < 12} for i, t in enumerate(SPECIALS)],
    }
    tc = {"bos_token": "<s>", "eos_token": "<|im_end|>", "pad_token": "<|im_end|>", "unk_token": "<unk>",
          "add_bos_token": False}
    return tj, tc


def write_safetensors(path: pathlib.Path, tensors: dict) -> None:
    header, body = {}, bytearray()
    for name, (dt, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [len(body), len(body) + len(raw)]}
        body.extend(raw)
    hb = json.dumps(header, separators=(",", ":")).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        f.write(body)


def bf16(x: np.ndarray) -> np.ndarray:
    return (np.ascontiguousarray(x, dtype=np.float32).view(np.uint32) >> 16).astype("<u2")


def make_release(root: pathlib.Path, rng: np.random.Generator, cfg: dict | None = None) -> None:
    """A checkpoint in the release's layout: `backbone.` names, BF16 tensors, the routed experts as Model Optimizer's
    NVFP4 (codes, UE4M3 block scales, one FP32 scale a matrix) rounded from normal values."""
    cfg = cfg or config()
    H, V = cfg["hidden_size"], cfg["vocab_size"]
    mh = cfg["mamba_num_heads"]
    inner = mh * cfg["mamba_head_dim"]
    xbc = inner + 2 * cfg["n_groups"] * cfg["ssm_state_size"]
    q_rows, kv_rows = cfg["num_attention_heads"] * cfg["head_dim"], cfg["num_key_value_heads"] * cfg["head_dim"]
    ff, ff_sh, ne = cfg["moe_intermediate_size"], cfg["moe_shared_expert_intermediate_size"], cfg["n_routed_experts"]
    t = {}

    def mat(name, rows, cols, gain=1.0):
        t[name] = ("BF16", bf16(rng.normal(0, gain / np.sqrt(cols), size=(rows, cols))))

    def vec(name, n, mean=1.0, sd=0.1):
        t[name] = ("BF16", bf16(mean + sd * rng.normal(size=n)))

    t["backbone.embeddings.weight"] = ("BF16", bf16(rng.normal(0, 1.0, size=(V, H))))
    for i, kind in enumerate(cfg["hybrid_override_pattern"]):
        p = f"backbone.layers.{i}."
        m = p + "mixer."
        vec(p + "norm.weight", H)
        if kind == "M":
            mat(m + "in_proj.weight", inner + xbc + mh, H)
            t[m + "conv1d.weight"] = ("BF16", bf16(rng.normal(0, 0.5, size=(xbc, 1, cfg["conv_kernel"]))))
            vec(m + "conv1d.bias", xbc, 0.0, 0.1)
            t[m + "A_log"] = ("BF16", bf16(np.log(np.arange(1, mh + 1, dtype=np.float32))))
            vec(m + "D", mh)
            vec(m + "dt_bias", mh, 0.0, 1.0)
            vec(m + "norm.weight", inner)
            mat(m + "out_proj.weight", H, inner)
        elif kind == "*":
            mat(m + "q_proj.weight", q_rows, H, 4.0)
            mat(m + "k_proj.weight", kv_rows, H, 4.0)
            mat(m + "v_proj.weight", kv_rows, H)
            mat(m + "o_proj.weight", H, q_rows)
        else:
            mat(m + "gate.weight", ne, H)
            t[m + "gate.e_score_correction_bias"] = ("F32", (0.05 * rng.normal(size=ne)).astype("<f4"))
            mat(m + "shared_experts.up_proj.weight", ff_sh, H)
            mat(m + "shared_experts.down_proj.weight", H, ff_sh)
            for e in range(ne):
                for role, rows, cols in (("up_proj", ff, H), ("down_proj", H, ff)):
                    codes, sc, s2 = nvfp4_quantize(rng.normal(0, 1.0 / np.sqrt(cols), size=(rows, cols)).astype(np.float32))
                    b = f"{m}experts.{e}.{role}."
                    t[b + "weight"] = ("U8", codes)
                    t[b + "weight_scale"] = ("F8_E4M3", sc)
                    t[b + "weight_scale_2"] = ("F32", np.array(s2, "<f4"))
                    t[b + "input_scale"] = ("F32", np.array(1.0, "<f4"))
    vec("backbone.norm_f.weight", H)
    mat("lm_head.weight", V, H)
    names = list(t)
    root.mkdir(parents=True, exist_ok=True)
    half = len(names) // 2
    write_safetensors(root / "model-00001-of-00002.safetensors", {n: t[n] for n in names[:half]})
    write_safetensors(root / "model-00002-of-00002.safetensors", {n: t[n] for n in names[half:]})
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "generation_config.json").write_text(json.dumps({"bos_token_id": 1, "eos_token_id": [2, 11], "pad_token_id": 0}))
    tj, tc = tokenizer_files()
    (root / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    (root / "tokenizer_config.json").write_text(json.dumps(tc))
    (root / "chat_template.jinja").write_text("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}")


def convert(root: pathlib.Path, out: pathlib.Path, *extra: str):
    return subprocess.run([sys.executable, str(HERE / "convert.py"), "--checkpoint", str(root), "--out", str(out), "--workers", "2",
                           *extra], capture_output=True, text=True, check=False)


@needs_regex
class TestNemotronHPack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        base = pathlib.Path(cls.td.name)
        cls.root, cls.out = base / "ckpt", base / "mini.basalt"
        make_release(cls.root, np.random.default_rng(5))
        cls.proc = convert(cls.root, cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_converts(self):
        self.assertEqual(self.proc.returncode, 0, f"stdout:\n{self.proc.stdout}\nstderr:\n{self.proc.stderr}")

    def test_sections_meta_and_layout(self):
        mf = ModelFile(str(self.out))
        for s in ("experts", "experts.layout", "gguf", "meta", "tokenizer/vocab.json", "tokenizer/merges.txt"):
            self.assertIn(s, mf.names())
        meta = json.loads(mf.read("meta"))
        kv = meta["gguf_kv"]
        self.assertEqual((meta["arch"], kv["nemotronh.block_count"], kv["nemotronh.layer_pattern"]), ("nemotronh", 6, "ME*EME"))
        self.assertEqual((kv["nemotronh.expert_layer_count"], kv["nemotronh.expert_count"]), (3, 32))
        self.assertEqual((kv["tokenizer.ggml.pre"], kv["tokenizer.ggml.eos_token_id"], kv["tokenizer.ggml.bos_token_id"]),
                         ("nemotronh", 11, 1))
        self.assertEqual(kv["nemotronh.eos_token_ids"], [2, 11])
        lines = [l for l in mf.read("experts.layout").decode().splitlines() if not l.startswith("#")]
        blob = 128 * (256 // 64 * 36) + 256 * (128 // 64 * 36) + 16
        self.assertEqual(lines, [f"{i} 40 40 {i * 32 * blob} {blob}" for i in range(3)])
        self.assertEqual(mf.section("experts")[1], 3 * 32 * blob)
        for n in mf.names():
            self.assertTrue(mf.verify(n), n)

    def test_experts_are_the_checkpoints_bits(self):
        mf = ModelFile(str(self.out))
        ck = N.Checkpoint(self.root)
        raw = mf.read("experts")
        blob = 128 * (256 // 64 * 36) + 256 * (128 // 64 * 36) + 16
        for li, layer in enumerate((1, 3, 5)):
            for e in (0, 31):
                want, s2 = b"", []
                for role, rows, cols in (("up_proj", 128, 256), ("down_proj", 256, 128)):
                    b = f"backbone.layers.{layer}.mixer.experts.{e}.{role}."
                    want += nvfp4_rows(ck.raw(b + "weight").reshape(rows, cols // 2),
                                       ck.raw(b + "weight_scale").reshape(rows, cols // 16)).tobytes()
                    s2.append(ck.f32(b + "weight_scale_2"))
                want += np.array([s2[0], s2[0], s2[1], 0.0], "<f4").tobytes()
                at = (li * 32 + e) * blob
                self.assertEqual(raw[at:at + blob], want, f"layer {layer} expert {e}")

    def test_tensor_table_and_roundings(self):
        mf = ModelFile(str(self.out))
        ck = N.Checkpoint(self.root)
        t = json.loads(mf.read("meta"))["tensors"]
        gguf = mf.read("gguf")
        self.assertEqual((t["blk.0.ssm_in"]["type"], t["blk.0.ssm_in"]["how"], t["blk.0.ssm_in"]["shape"]),
                         ("MXFP8", "mxfp8_own", [256, 2320]))
        self.assertEqual(t["blk.2.attn_qkv"]["shape"], [256, 768])
        self.assertEqual((t["token_embd"]["type"], t["blk.1.moe_router"]["type"], t["blk.0.ssm_conv"]["type"]),
                         ("BF16", "BF16", "F32"))
        self.assertEqual(t["blk.0.ssm_conv"]["shape"], [4, 1280])
        for name, e in t.items():
            self.assertEqual(e["offset"] % N.TENSOR_ALIGN, 0, name)
        for name, srcs in (("blk.0.ssm_out", ["backbone.layers.0.mixer.out_proj.weight"]),
                           ("blk.2.attn_qkv", [f"backbone.layers.2.mixer.{r}_proj.weight" for r in "qkv"]),
                           ("output", ["lm_head.weight"])):
            want = N.mxfp8_rows(np.concatenate([ck.values(s) for s in srcs]))
            self.assertEqual(gguf[t[name]["offset"]:t[name]["offset"] + t[name]["bytes"]], want, name)
        e = t["blk.1.moe_router_bias"]
        got = np.frombuffer(gguf[e["offset"]:e["offset"] + e["bytes"]], "<f4")
        np.testing.assert_array_equal(got, ck.values("backbone.layers.1.mixer.gate.e_score_correction_bias"))

    def test_rows_are_padded_to_sixteen(self):
        cfg = config()
        cfg["mamba_num_heads"], cfg["n_groups"] = 8, 2      # in_proj rows 512 + 768 + 8 = 1288
        root, out = pathlib.Path(self.td.name) / "odd", pathlib.Path(self.td.name) / "odd.basalt"
        make_release(root, np.random.default_rng(7), cfg)
        r = convert(root, out)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        mf = ModelFile(str(out))
        e = json.loads(mf.read("meta"))["tensors"]["blk.0.ssm_in"]
        self.assertEqual((e["shape"], e["rows"]), ([256, 1296], [1288]))
        tail = mf.read("gguf")[e["offset"] + 1288 * 2 * 132:e["offset"] + e["bytes"]]
        self.assertEqual(tail, bytes(8 * 2 * 132))

    def test_refuses_another_model_shape(self):
        cfg = config()
        cfg["hybrid_override_pattern"] = "ME*E-E"
        root = pathlib.Path(self.td.name) / "mlp"
        make_release(root, np.random.default_rng(8), dict(cfg, hybrid_override_pattern="ME*EME"))
        (root / "config.json").write_text(json.dumps(cfg))
        r = convert(root, pathlib.Path(self.td.name) / "mlp.basalt")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("the engine runs M, * and E", r.stdout + r.stderr)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--make":
        make_release(pathlib.Path(sys.argv[2]), np.random.default_rng(5))
    else:
        unittest.main()
