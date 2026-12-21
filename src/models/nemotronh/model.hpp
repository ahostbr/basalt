// src/models/nemotronh/model.hpp - a loaded Nemotron-H pack: every weight on the main card as the pack stores it (MXFP8
// projections, the routed experts' NVFP4 blobs, BF16 routers and embedding, FP32 vectors).
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/nemotronh/pack.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
class LoadPlan;
}

namespace basalt::models::nemotronh {

constexpr int64_t kDefaultContext = 8192;

/// An MXFP8 matrix [rows][K] (rows a multiple of 16: the pack pads them with zero rows).
struct Mx8 {
    const uint8_t* w = nullptr;
    int64_t rows = 0, K = 0;
};
/// A BF16 matrix [rows][K].
struct Bf16 {
    const uint16_t* w = nullptr;
    int64_t rows = 0, K = 0;
};

struct LayerWeights {
    Block b;
    const float* norm = nullptr;
    /// The mixer's two projections: a Mamba2 layer's in and out, an attention's q|k|v and out, a MoE's shared up and down.
    Mx8 in, out;
    const float *conv_w = nullptr, *conv_b = nullptr, *a_log = nullptr, *d = nullptr, *dt_bias = nullptr, *ssm_norm = nullptr;
    Bf16 router;
    const float* router_bias = nullptr;
    const unsigned long long* experts = nullptr;   ///< device table [n_expert]: each routed expert's blob address
};

class NemotronhModel final : public model::LoadedModel {
public:
    NemotronhModel();
    ~NemotronhModel() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Geometry& geo() const { return pack_.geo; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    const uint16_t* embedding() const { return embd_; }   ///< BF16 [n_vocab][n_embd]
    const Mx8& head() const { return head_; }
    const float* output_norm() const { return output_norm_; }
    int device() const { return device_; }
    const std::string& diag_dump() const { return diag_dump_; }   ///< LoadRequest::diag_dump: empty, or the dumps' directory

private:
    void* device_buf(uint64_t bytes);
    float* small(const std::string& name, uint64_t floats, core::LoadPlan& reads, int file, std::string& err);
    bool mx8(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, Mx8& m, std::string& err);
    const uint16_t* bf16(const std::string& name, int64_t rows, int64_t K, core::LoadPlan& reads, int file, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    std::vector<LayerWeights> layers_;
    std::vector<void*> dev_;   ///< every device allocation, freed with the model
    const uint16_t* embd_ = nullptr;
    Mx8 head_;
    const float* output_norm_ = nullptr;
    uint64_t weight_bytes_ = 0, expert_bytes_ = 0;
    std::string diag_dump_;
    int device_ = 0, fd_ = -1;
    int64_t ctx_ = kDefaultContext;
};

/// The device bytes a session takes at the context: its caches, its recurrent state and the window's scratch.
uint64_t session_bytes(const Geometry& g, int64_t context);

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(NemotronhModel& model, std::string& err);

}  // namespace basalt::models::nemotronh
