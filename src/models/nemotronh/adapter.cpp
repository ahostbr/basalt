// Nemotron-H adapter: registers the architecture, validates and describes the file from its `nemotronh.*` metadata, and
// loads the pack into a NemotronhModel.
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/model/flags.hpp"
#include "basalt/models/nemotronh/kernels.hpp"
#include "basalt/program/options.hpp"
#include "basalt/program/qwen_forms.hpp"
#include "models/nemotronh/adapter.hpp"
#include "models/nemotronh/meta.hpp"
#include "models/nemotronh/model.hpp"
#include "pretok_cased.hpp"

namespace basalt::models::nemotronh {
namespace {

// The release's tokenizer.json splits with the cased-letter expression without its contractions and with every digit a
// piece of its own (program/tokenizer/pretok_cased.hpp); it sets ignore_merges (a piece that is a vocabulary entry is
// that one token).
void pretok_nemotronh(const char* text, size_t size, std::vector<size_t>& ends) {
    program::tokenizer::pretok_cased(text, size, ends, {false, false, true});
}

class Adapter final : public model::ModelAdapter {
public:
    const char* arch() const override { return kArch; }
    std::string validate(const GgufFile& g) const override { return validate_meta(g); }
    model::ModelDesc describe(const GgufFile& g) const override { return describe_meta(g); }
    std::unique_ptr<model::LoadedModel> make_model() const override { return std::make_unique<NemotronhModel>(); }
    model::TokenizerSpec tokenizer_spec() const override { return {"tokenizer.ggml.tokens", "nemotronh"}; }
    // The template asks for the Qwen call: <tool_call>\n<function=NAME>\n<parameter=P>\nVALUE\n</parameter>\n</function>\n
    // </tool_call>\n. The newline after the close is the call's own: left to the grammar's space between calls, it
    // would open another call.
    program::grammar::ToolForm tool_form() const override {
        program::grammar::ToolForm form = program::qwen_tool_form();
        form.call_close += "\n";
        return form;
    }
    PreTokenizer pretokenizer() const override { return {"nemotronh", pretok_nemotronh, true}; }
    // one card: no peer, no split
    program::GpuModes gpu_modes() const override { return {0, 0, 0, false}; }
    int max_slots() const override { return 1; }
    bool reads_beside(const program::CommonOptions&) const override { return false; }
    // --kv: the attention layers' caches
    model::KvFormats kv_formats() const override { return {{"fp16"}}; }
    // the pack's DFlash 2 drafter runs in windows of its block unless --spec says otherwise (0 or 1: plain decode)
    int planned_spec(const program::CommonOptions& o) const override {
        if (o.spec_given) return o.spec >= 2 && draft_block(o.model) ? o.spec : 0;
        return draft_block(o.model);
    }
    std::optional<int> finish_flags(program::CommonOptions& o) const override {
        if (const auto code = model::check_kv(kv_formats(), o.kv, "basalt nemotronh")) return code;
        const int block = draft_block(o.model);
        if (o.spec_given && (o.spec < 0 || o.spec > kRows)) {
            basalt::log::error("basalt nemotronh", "--spec %d: 0 (off) to %d", o.spec, kRows);
            return 2;
        }
        if (!o.spec_given) o.spec = block;
        if (o.spec >= 2 && block == 0) {
            basalt::log::warn("basalt nemotronh", "--spec %d off: the pack has no drafter", o.spec);
            o.spec = 0;
        }
        return std::nullopt;
    }
    // <|im_end|> ends a turn and </s> the text; <|im_start|> opens a message, the role word after it.
    model::TokenNames token_names() const override { return {{"<|im_end|>", "</s>"}, "<|im_start|>", "", "", "assistant", "system"}; }

private:
    // the drafter's block (its widest window) when the pack holds one, else 0
    static int draft_block(const std::string& path) {
        core::ModelFile file;
        std::string err;
        const core::Json* kv = !path.empty() && file.open(path, err) && file.load_meta(err) ? file.meta().get("gguf_kv") : nullptr;
        const core::Json* n = kv ? kv->get("nemotronh.dflash.block_size") : nullptr;
        return n ? std::min(kRows, (int) n->num()) : 0;
    }
};

}  // namespace

std::unique_ptr<model::ModelAdapter> make_adapter() { return std::make_unique<Adapter>(); }

}  // namespace basalt::models::nemotronh
