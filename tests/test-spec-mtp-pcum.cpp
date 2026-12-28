// MTP draft stopping and concurrent adaptive width tests (CPU only).
#include "speculative.h"
#include "common.h"
#include "llama-cpp.h"

#include <cstdio>

static int fails = 0;
static void check(bool got, bool want, const char * what) {
    if (got != want) { fprintf(stderr, "FAIL %s: got %d want %d\n", what, got, want); fails++; }
}
using L = std::array<size_t, 4>;
static llama_model_ptr make_model(const std::string & arch, std::initializer_list<std::pair<const char *, uint32_t>> u32s) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> ctx(gguf_init_empty(), gguf_free);
    for (const auto & kv : std::initializer_list<std::pair<const char *, const char *>>{{"general.architecture", arch.c_str()}, {"tokenizer.ggml.model", "test"}}) { gguf_set_val_str(ctx.get(), kv.first, kv.second); }
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", std::array<const char *, 8>{ "0", "1", "2", "3", "4", "5", "6", "7" }.data(), 8);
    gguf_set_val_f32(ctx.get(), (arch + ".attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
    gguf_set_arr_data(ctx.get(), (arch + ".rope.dimension_sections").c_str(), GGUF_TYPE_UINT32, std::array<uint32_t, 4>{ 4, 4, 0, 0 }.data(), 4);
    for (const auto & kv : u32s) { gguf_set_val_u32(ctx.get(), (arch + "." + kv.first).c_str(), kv.second); }
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mtp = true;
    return llama_model_ptr(llama_model_init_from_user(ctx.get(), [](ggml_tensor * t, void *) {
        uint32_t h = 42u ^ 2166136261u;
        for (const char * p = t->name; *p; ++p) { h = (h ^ (uint8_t) *p) * 16777619u; }
        std::vector<float> buf(ggml_nelements(t));
        for (float & v : buf) { v = std::string(t->name).find("norm") != std::string::npos ? 1.0f : 1.2f * ((float) ((h = h * 1664525u + 1013904223u) >> 16) / 32768.0f - 1.0f); }
        ggml_backend_tensor_set(t, buf.data(), 0, ggml_nbytes(t));
    }, nullptr, mp));
}
struct mtp_harness {
    llama_context_ptr ct, cd;
    common_speculative_ptr spec;
    std::vector<llama_tokens> prompts;
    L last_q{};
    mtp_harness(llama_model * m, uint32_t n_rs, int32_t n_min = 1, float p_min = 0.0f, llama_token t1 = 3, uint32_t n_batch = 512, int32_t ng = 0, uint32_t ns = 4, int32_t n_max = 12) : prompts(ns) {
        auto cp = llama_context_default_params();
        cp.n_seq_max = ns;
        cp.n_rs_seq = n_rs;
        cp.n_batch = n_batch;
        ct.reset(llama_init_from_model(m, cp));
        cp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cp.ctx_other = ct.get();
        cd.reset(llama_init_from_model(m, cp));
        common_params_speculative sp;
        sp.types = ng > 0 ? std::vector<common_speculative_type>{ COMMON_SPECULATIVE_TYPE_NGRAM_MOD, COMMON_SPECULATIVE_TYPE_DRAFT_MTP } : std::vector<common_speculative_type>{ COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        sp.ngram_mod = { 1, ng, 1 };
        sp.draft.ctx_tgt = ct.get();
        sp.draft.ctx_dft = cd.get();
        sp.draft.n_max = n_max;
        sp.draft.n_min = n_min;
        sp.draft.p_min = p_min;
        sp.draft.adaptive = true;
        sp.draft.probabilistic = p_min > 0.0f && n_min > 1;
        sp.draft.backend_sampling = false;
        spec.reset(common_speculative_init(sp, ns));
        for (llama_seq_id s = 0; s < (llama_seq_id) ns; ++s) { prefill(s, s > 0 ? t1 : 3); }
    }
    void prefill(llama_seq_id s, llama_token tok) {
        prompts[s] = { tok };
        for (auto * c : { ct.get(), cd.get() }) { llama_memory_seq_rm(llama_get_memory(c), s, -1, -1); }
        common_batch b(ct.get());
        b.add(tok, 0, s, true);
        GGML_ASSERT(llama_process(ct.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0);
        GGML_ASSERT(common_speculative_process(spec.get(), b));
    }
    L draft(int mask, llama_seq_id acc_s = -1, int acc_n = -1) {
        llama_tokens out[4];
        std::vector<std::vector<llama_token_data>> out_q[4];
        for (llama_seq_id s = 0; s < (llama_seq_id) prompts.size(); ++s) { common_speculative_get_draft_params(spec.get(), s) = { (bool) ((mask >> s) & 1), -1, 1, prompts[s][0], &prompts[s], &out[s], &out_q[s], 1.0f, 7 }; }
        common_speculative_draft(spec.get());
        for (llama_seq_id s = 0; s < (llama_seq_id) prompts.size(); ++s) { llama_memory_seq_rm(llama_get_memory(cd.get()), s, 1, -1); }
        last_q = { out_q[0].size(), out_q[1].size(), out_q[2].size(), out_q[3].size() };
        if (acc_s >= 0) { common_speculative_accept(spec.get(), acc_s, acc_n < 0 ? (uint16_t) out[acc_s].size() : (uint16_t) acc_n); }
        return { out[0].size(), out[1].size(), out[2].size(), out[3].size() };
    }
    void drive(llama_seq_id s, int n, bool a) { for (int i = 0; i < n; ++i) { draft(1 << s, s, a ? -1 : 0); } }
};

int main() {
    // off
    check(common_speculative_mtp_pcum_keep(0.0f, 3, 0.01f, 0.01f), true,  "off keeps everything");
    // the first draft is always kept, however unlikely
    check(common_speculative_mtp_pcum_keep(0.6f, 1, 1.0f, 0.05f), true,  "first draft kept at p 0.05");
    // the product rule
    check(common_speculative_mtp_pcum_keep(0.6f, 2, 0.9f, 0.7f),  true,  "0.9 * 0.7 = 0.63 >= 0.6 kept");
    check(common_speculative_mtp_pcum_keep(0.6f, 2, 0.9f, 0.6f),  false, "0.9 * 0.6 = 0.54 < 0.6 cut");
    check(common_speculative_mtp_pcum_keep(0.6f, 3, 0.63f, 0.95f), false, "0.63 * 0.95 = 0.5985 < 0.6 cut");
    check(common_speculative_mtp_pcum_keep(0.3f, 3, 0.63f, 0.95f), true,  "the same chain at 0.3 kept");
    // the boundary is inclusive
    check(common_speculative_mtp_pcum_keep(0.5f, 2, 0.5f, 1.0f),  true,  "0.5 * 1.0 = 0.5 >= 0.5 kept");
    // a chain of confident drafts runs to its length
    float acc = 1.0f; int kept = 0;
    for (int k = 1; k <= 8; ++k) { if (!common_speculative_mtp_pcum_keep(0.6f, k, acc, 0.98f)) break; acc *= 0.98f; kept++; }
    check(kept == 8, true, "0.98^8 = 0.85 >= 0.6: all 8 kept");
    acc = 1.0f; kept = 0;
    for (int k = 1; k <= 8; ++k) { if (!common_speculative_mtp_pcum_keep(0.6f, k, acc, 0.8f)) break; acc *= 0.8f; kept++; }
    check(kept == 2, true, "0.8: kept 1 (always), 2 (0.64), cut at 3 (0.512)");
    llama_backend_init();
    struct backend_guard { ~backend_guard() { llama_backend_free(); } } bg;
    auto mq = make_model("qwen35", {{"context_length", 256}, {"embedding_length", 32}, {"block_count", 3}, {"feed_forward_length", 64}, {"attention.head_count", 2}, {"nextn_predict_layers", 1}, {"full_attention_interval", 2}, {"ssm.conv_kernel", 4}, {"ssm.inner_size", 32}, {"ssm.state_size", 16}, {"ssm.time_step_rank", 2}, {"ssm.group_count", 1}});
    mtp_harness h(mq.get(), 12);
    h.drive(0, 1, true);
    check(h.draft(3, 1, 2) == L{ 3, 3, 0, 0 }, true, "mean tie (3,2) -> 3");
    check(h.draft(2)[1] == 3, true, "own-want probe on wider batch");
    for (llama_seq_id s = 0; s < 4; ++s) { h.drive(s, 5, s < 2); }
    check(h.draft(1)[0] == 8 && h.draft(2)[1] == 8 && h.draft(4)[2] == 1 && h.draft(8)[3] == 1, true, "4-slot setup 8/8/1/1");
    check(h.draft(15, 0, 5) == L{ 5, 5, 5, 5 }, true, "4-slot mean 5");
    check(h.draft(1)[0] == 8, true, "shortened full accept holds 8");
    check(h.draft(15, 1, 1) == L{ 5, 5, 5, 5 }, true, "shortened width before partial reject");
    check(h.draft(2)[1] == 6, true, "shortened partial reject decays 6");
    auto pair = [&](llama_model * m, uint32_t rs, int32_t mn, uint32_t nb, L want, const char * msg) {
        mtp_harness x(m, rs, mn, 0.0f, 3, nb);
        x.drive(0, 2, true);
        check(x.draft(3) == want, true, msg);
    };
    pair(mq.get(), 2, 1, 512, { 2, 2, 0, 0 }, "rollback cap <= n_rs");
    pair(mq.get(), 2, 3, 512, { 4, 3, 0, 0 }, "0 < n_rs < n_min skips sharing");
    pair(mq.get(), 0, 1, 512, { 4, 2, 0, 0 }, "recurrent n_rs=0 skips sharing");
    auto mg = make_model("glm4moe", {{"context_length", 256}, {"embedding_length", 32}, {"block_count", 3}, {"feed_forward_length", 64}, {"attention.head_count", 2}, {"nextn_predict_layers", 1}, {"leading_dense_block_count", 2}, {"expert_feed_forward_length", 32}, {"expert_shared_count", 1}, {"expert_count", 1}, {"expert_used_count", 1}});
    for (int ng : { 8, 0 }) {
        mtp_harness x(mg.get(), 0, 1, 0.0f, 2, 16, ng, 3, 4);
        common_speculative_begin(x.spec.get(), 0, { 3, 3 });
        x.drive(1, 1, true);
        check(x.draft(ng ? 7 : 6) == (ng ? L{ 8, 3, 2, 0 } : L{ 0, 3, 3, 0 }), true, ng ? "mixed ngram-8+mtp-4 at b=16 fits 8/3/2" : "kv n_rs=0 mtp-only at b=16 shares tie 3/3");
    }
    mtp_harness hp(mq.get(), 8, 1, 0.55f, 2);
    for (int i = 0; i < 3; ++i) { check(hp.draft(3, 1, 1) == L{ 2, 1, 0, 0 }, true, "unequal p_min per slot"); }
    hp.prefill(1, 3);
    check(hp.draft(2)[1] == 1, true, "own p_min stop decays EMA");
    mtp_harness hq(mq.get(), 8, 2, 0.55f, 2);
    check(hq.draft(2)[1] == 0 && hq.last_q[1] == 1, true, "solo min discard keeps q like base");
    check(hq.draft(3)[1] == 0 && hq.last_q[1] == 0, true, "shared min discard clears q");
    printf("%s: %d failure(s)\n", fails ? "FAILED" : "OK", fails);
    return fails ? 1 : 0;
}
