// src/models/nemotronh/pack.hpp - the Nemotron-H .basalt pack as the loader sees it: geometry from the meta's gguf_kv, the
// tensor table and the experts layout (tools/convert/checkpoint_nemotronh.py writes it).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/nemotronh/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::nemotronh {

/// A layer's mixer, by the pattern's letter: M a Mamba2 mixer, * an attention, E a mixture of experts.
enum class Kind : int { Mamba, Attn, Moe };

/// One layer: `index` counts the layers of its kind before it (its state, its caches, its experts' layer).
struct Block {
    Kind kind = Kind::Mamba;
    int index = 0;
};

/// The pack's DFlash 2 block drafter (meta.gguf_kv nemotronh.dflash.*, its dflash.* tensors); layers 0: none.
struct DraftGeometry {
    int layers = 0, block = 0, mask_id = 0;
    std::vector<int> targets;   ///< the model's layers whose outputs it reads, rising
    int conv_group = 0, rank = 0, top_k = 0, window = 0;
    int n_head = 0, n_kv = 0, head_dim = 0, n_ff = 0;
    float rope_base = 0.f, eps = 1e-5f;
    bool causal = false;
};

struct Geometry {
    std::string pattern;
    std::vector<Block> blocks;
    int n_embd = 0, n_vocab = 0;
    int64_t context_length = 0;
    float eps = 1e-5f;
    int n_head = 0, n_kv = 0, head_dim = 0;   // attention
    MambaShape mamba;
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_ff_shared = 0;
    float routed_scale = 1.f;
    DraftGeometry draft;

    int count(Kind k) const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == k;
        return n;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

/// A MoE layer's routed experts: n_expert blobs of `blob_bytes` one after another, `offset` inside the experts section.
struct ExpertLayer {
    uint64_t offset = 0, blob_bytes = 0;
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< per MoE layer
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// The bytes of one routed expert as the pack stores it: NVFP4 up rows, NVFP4 down rows, the FP32 scale tail.
uint64_t expert_blob_bytes(const Geometry& g);

/// Opens the pack and fills `p`. False with `err` when it is not a Nemotron-H pack, is malformed or has a layout this
/// engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::nemotronh
