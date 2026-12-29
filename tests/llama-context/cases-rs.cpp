// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_arch_from_string
#include "../../src/llama-memory.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

// roll back multiple sequences, then replay them in a single batch whose per-seq token count exceeds n_ubatch: each
// seq's replay spans several ubatches while its rollback restore is still pending. Compared against a reference context
// that never advanced past the rollback point and decodes the identical replay batch. Only the first replayed token of
// each seq is compared.
struct case_multi_seq_split_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "replay"; }

    const char * description() const override {
        return "replay rolled-back sequences in a batch wider than n_ubatch, against a reference context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_seqs     = 2;
        constexpr uint32_t  n_ubatch   = 16;
        constexpr uint32_t  n_prompt   = 20;
        constexpr uint32_t  n_rollback = 3;
        constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
        constexpr llama_pos p0         = n_prompt - n_rollback;

        // both contexts have the same layout, only what they decode differs
        const auto make_ctx_multi = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 512;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seqs;
            opts.n_rs_seq   = 8;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_roll = make_ctx_multi();
        llama_context_ptr ctx_ref  = make_ctx_multi();
        if (!ctx_roll || !ctx_ref) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx_roll.get()) < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        const auto tok = [&](uint32_t seq, llama_pos pos) {
            return gen_token(n_vocab, (llama_seq_id) seq, pos);
        };

        bool ok = true;

        // keep the anchor at p0 - 1 when rolling back the tail
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);

            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) n_prompt);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);

            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0, -1);

            // a second partial removal while one is pending must be refused
            ok = ok && !llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0 - 1, -1);
        }
        CTX_REQUIRE(ok, "the multi-seq prefill / rollback failed");

        // all seqs replay in a single batch
        const auto decode_replay = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (uint32_t s = 0; s < n_seqs; ++s) {
                for (uint32_t i = 0; i < n_replay; ++i) {
                    const llama_pos pos = p0 + (llama_pos) i;
                    batch.add(tok(s, pos), pos, (llama_seq_id) s, true);
                }
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        ok = decode_replay(ctx_roll.get()) && decode_replay(ctx_ref.get());
        CTX_REQUIRE(ok, "the multi-seq replay decode failed");

        // the first replayed token of each seq reads the state right after the rollback, so its
        //   logits should match; the later tokens are not compared because small state
        //   differences at the start grow with each replayed token
        // random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4
        constexpr float nmse_eps = 1e-4f;

        logits_diff diff;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t i = s*n_replay; // first replayed token of this seq

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), i);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  i);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing multi-seq logits at index %u\n", __func__, i);
                return case_result::fail();
            }

            diff.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                "multi-seq split replay logits mismatch (max diff " + std::to_string(diff.diff_max) +
                ", nmse " + std::to_string(diff.nmse()) + ", first difference at index " + std::to_string(diff.i_first) + ")");

        TLOG_INF("%s: multi-seq split replay matched (max diff %g, nmse %g)\n", __func__, (double) diff.diff_max, diff.nmse());

        // the replay above can leave the 2 contexts in slightly different states, and the tail
        //   below assumes they start from the same state - so copy the roll state into ref
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            std::vector<uint8_t> state;

            ok = ok && get_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, state);
            ok = ok && set_seq_state(ctx_ref.get(),  (llama_seq_id) s, 0, state);

            // do a second round of state save/load to negate any SWA-positioning effects
            if (ok) {
                std::vector<uint8_t> restored;
                ok = ok && get_seq_state(ctx_ref.get(), (llama_seq_id) s, 0, restored);

                // what was loaded into ref must come back out bit-identical
                CTX_REQUIRE(ok && state == restored,
                        "the seq " + std::to_string(s) + " state did not round-trip bit-exact (sizes " +
                        std::to_string(state.size()) + "/" + std::to_string(restored.size()) + ")");

                ok = ok && set_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, restored);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq state copy failed");

        // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
        //   in ctx_ref only, then compare identical seq-1-only continuations
        constexpr uint32_t n_tail = 4;

        {
            common_batch batch_tail(ctx_ref.get());
            for (uint32_t i = 0; i < n_tail; ++i) {
                const llama_pos pos = p0 + (llama_pos) (n_replay + i);
                batch_tail.add(tok(0, pos + 7), pos, 0, false);
            }
            ok = llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_tail.get()) == 0;
        }

        logits_diff diff_tail;
        for (uint32_t i = 0; i < n_tail && ok; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            ok = decode_one(ctx_roll.get(), tok(1, pos), pos, 1) &&
                 decode_one(ctx_ref.get(),  tok(1, pos), pos, 1);
            if (!ok) {
                break;
            }

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing tail logits at step %u\n", __func__, i);
                return case_result::fail();
            }

            diff_tail.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(ok && diff_tail.nmse() <= 0.0f,
                "a seq-1-only decode leaked the state of seq 0 (nmse " + std::to_string(diff_tail.nmse()) + ")");

        TLOG_INF("%s: seq-1-only decode is independent of seq 0 (max diff %g, nmse %g)\n",
                __func__, (double) diff_tail.diff_max, diff_tail.nmse());

        return case_result::pass();
    }
};

// save a rolled-back single-seq state, restore it into a fresh and into a dirty context, and
// verify exact logit matches on replay
struct case_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback"; }

    const char * description() const override {
        return "a rolled-back recurrent state restores into fresh and dirty contexts with identical replay";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx_src || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        constexpr uint32_t n_rollback = 3;
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        // Decode the full prompt on the source, then roll back three positions.
        // Replaying them crosses DSV4's ratio-4 compressor boundary.
        // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
        if (!decode_tokens(ctx_src.get(), tokens)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback failed\n", __func__);
            return case_result::fail();
        }

        // Save the rolled-back state and restore it into a fresh context.
        common_prompt_checkpoint ckpt;
        ckpt.update_tgt(ctx_src.get(), 0, 0);
        ckpt.load_tgt(ctx_dst.get(), 0, 0);

        // exact match - the same context configuration replaying the same tokens
        constexpr float nmse_eps = 0.0;

        std::vector<std::vector<float>> logits_src_replay(n_rollback);
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src.get(), tokens[pos], pos) ||
                !decode_one(ctx_dst.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_src = llama_get_logits_ith(ctx_src.get(), 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);

            const logits_diff diff = compare_logits(logits_src, logits_dst, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        // the replay ran in single-token ubatches, which hold no snapshot that deep
        CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1) &&
                    !llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, rollback_pos, -1),
                "a rollback past the snapshots of single-token ubatches was accepted");

        // Repeat the load into a context that already has its own rollback state:
        // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
        // non-zero at load time. The restore must wipe that state and still match.
        llama_context_ptr ctx_dirty = make_rs_ctx();
        if (!ctx_dirty) {
            return case_result::fail();
        }

        llama_tokens noise = tokens;
        for (auto & tok : noise) {
            tok = (tok + 1) % n_vocab;
            if (tok < 0) {
                tok = 0;
            }
        }
        if (!decode_tokens(ctx_dirty.get(), noise)) {
            TLOG_ERR("%s: failed to decode the dirty prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: dirty rollback failed\n", __func__);
            return case_result::fail();
        }

        ckpt.load_tgt(ctx_dirty.get(), 0, 0);

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dirty.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: dirty replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dirty = llama_get_logits_ith(ctx_dirty.get(), 0);
            if (logits_dirty == nullptr) {
                TLOG_ERR("%s: missing dirty logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_dirty, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "dirty-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

#if !defined(_WIN32)
        // The same checkpoint written to an unlinked file (--ctx-checkpoints-dir) and read back from it.
        {
            const size_t n_tgt = ckpt.size_tgt();
            const std::string dir = std::filesystem::temp_directory_path().string();
            CTX_REQUIRE(ckpt.spill(dir), "writing the checkpoint to " + dir + " failed");
            CTX_REQUIRE(ckpt.data_tgt.empty() && ckpt.size_tgt() == n_tgt && ckpt.size_mem() == ckpt.data_spec.size(),
                    "a written checkpoint still holds its state in memory");

            llama_context_ptr ctx_file = make_rs_ctx();
            if (!ctx_file) {
                return case_result::fail();
            }
            CTX_REQUIRE(ckpt.load_tgt(ctx_file.get(), 0, 0), "loading the checkpoint from its file failed");

            for (uint32_t i = 0; i < n_rollback; ++i) {
                const llama_pos pos = rollback_pos + i;
                if (!decode_one(ctx_file.get(), tokens[pos], pos)) {
                    TLOG_ERR("%s: file replay failed at position %d\n", __func__, pos);
                    return case_result::fail();
                }

                const float * logits_file = llama_get_logits_ith(ctx_file.get(), 0);
                if (logits_file == nullptr) {
                    TLOG_ERR("%s: missing file logits at position %d\n", __func__, pos);
                    return case_result::fail();
                }

                const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_file, n_vocab);
                CTX_REQUIRE(diff.nmse() <= nmse_eps,
                        "file-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
            }

            // A draft state written after a target state is still read from its place in the file after clear_tgt().
            common_prompt_checkpoint both;
            const std::vector<uint8_t> tgt(4096, 1);
            const std::vector<uint8_t> dft = { 7, 8, 9 };
            both.data_tgt.assign(tgt.begin(), tgt.end());
            both.data_dft.assign(dft.begin(), dft.end());
            CTX_REQUIRE(both.spill(dir), "writing a target and a draft state to " + dir + " failed");
            both.clear_tgt();
            std::vector<uint8_t> dft_read(both.size_dft());
            CTX_REQUIRE(both.size_tgt() == 0 && both.copy_dft(dft_read.data()) && dft_read == dft,
                    "the draft state read from the file after clear_tgt() differs");
        }
#endif

        TLOG_INF("%s: recurrent rollback checkpoint restored successfully\n", __func__);

        return case_result::pass();
    }
};

// after a ubatch of n tokens, probe rollbacks from deepest to shallowest: every rollback past the
// snapshots that ubatch guarantees is refused and the deepest guaranteed one is accepted
struct case_rollback_bound : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_bound"; }

    const char * description() const override {
        return "seq_rm accepts exactly the rollbacks whose snapshots the last ubatch wrote";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);

        // the DSV4 cache rebuilds snapshot d from the state before the ubatch, so d <= n is exact;
        // the recurrent memory gets snapshots 0..n-1 from ggml_gated_delta_net, only for n <= n_rs_seq + 1
        const bool from_ubatch_start = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41;

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        for (const uint32_t n : { 1u, 2u, n_rs_seq + 1, n_rs_seq + 2 }) {
            const uint32_t r_max = from_ubatch_start ? std::min(n, n_rs_seq) : (n <= n_rs_seq + 1 ? n - 1 : 0);

            ctx = make_ctx();
            if (!ctx) {
                return case_result::fail();
            }

            const llama_pos pos_end = n_prefix + (llama_pos) n;

            CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix) &&
                        decode_gen(ctx.get(), n_vocab, 0, n_prefix, pos_end),
                    "the prefix / ubatch decode failed");

            for (uint32_t r = n_rs_seq + 1; r > r_max; --r) {
                CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r, -1),
                        "rollback " + std::to_string(r) + " after a " + std::to_string(n) + "-token ubatch was accepted");
            }

            if (r_max > 0) {
                CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r_max, -1),
                        "rollback " + std::to_string(r_max) + " after a " + std::to_string(n) + "-token ubatch was refused");
            }
        }

        TLOG_INF("%s: rollback bounds hold for ubatches of 1, 2, %u and %u tokens\n", __func__, n_rs_seq + 1, n_rs_seq + 2);

        return case_result::pass();
    }
};

// three sequences, then one batch in which a 5-token draft verify of one sequence is split from a later ubatch
// of 1-token steps of the two others, as in the server with several slots. Only the verified sequence is rolled
// back: the rollback must not be refused (the server aborts) and must read the snapshot of that sequence,
// compared against a reference context that verified the same draft alone
struct case_rollback_cell_move : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_cell_move"; }

    const char * description() const override {
        return "a later ubatch of the same batch does not lose or swap the rollback snapshots of a sequence";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the verify batch is a multi-seq graph";
        }

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41) {
            return "the DSV4 cache keeps its snapshots per sequence, not per cell";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix   = 16;
        constexpr uint32_t  n_verify   = 5;
        constexpr uint32_t  n_rollback = 3;

        // The unified layout gathers 0 and 2 across cell 1. The non-unified layouts are controls.
        struct layout {
            int          kv_unified;
            llama_seq_id seq_verify;
            llama_seq_id order[3];
            llama_pos    n_last;
        };

        for (const layout & lt : {
                layout { 0, 0, { 1, 0, 2 }, (llama_pos) n_verify - 1 },
                layout { 0, 0, { 1, 0, 2 }, n_prefix - 4 },
                layout { 1, 1, { 0, 1, 2 }, (llama_pos) n_verify - 1 } }) {
            const auto make_ctx = [&]() {
                ctx_opts opts;
                opts.n_ctx      = 256;
                opts.n_batch    = 64;
                opts.n_ubatch   = 64;
                opts.n_seq_max  = 3;
                opts.n_rs_seq   = n_verify - 1;
                opts.kv_unified = lt.kv_unified;
                return mr.ctx(opts);
            };

            llama_context_ptr ctx_roll = make_ctx();
            llama_context_ptr ctx_ref  = make_ctx();
            if (!ctx_roll || !ctx_ref) {
                return case_result::fail();
            }

            if (llama_n_rs_seq(ctx_roll.get()) < n_verify - 1) {
                return case_result::skip("n_rs_seq is too small");
            }

            const std::string tag = std::string(lt.kv_unified ? "unified" : "non-unified") + ", n_last " + std::to_string(lt.n_last);

            bool ok = true;

            for (const llama_seq_id s : lt.order) {
                ok = ok && decode_gen(ctx_roll.get(), n_vocab, s, 0, n_prefix - lt.n_last);
                ok = ok && decode_gen(ctx_roll.get(), n_vocab, s, n_prefix - lt.n_last, n_prefix);
                ok = ok && decode_gen(ctx_ref.get(),  n_vocab, s, 0, n_prefix - lt.n_last);
                ok = ok && decode_gen(ctx_ref.get(),  n_vocab, s, n_prefix - lt.n_last, n_prefix);
            }
            CTX_REQUIRE(ok, tag + ": the prefix decode failed");

            // the reference verifies each sequence individually after the same three-slot prefill
            const auto decode_verify = [&](llama_context * ctx, bool others) {
                common_batch batch(ctx);
                for (uint32_t i = 0; i < n_verify; ++i) {
                    const llama_pos pos = n_prefix + (llama_pos) i;
                    batch.add(gen_token(n_vocab, lt.seq_verify, pos), pos, lt.seq_verify, true);
                }
                for (llama_seq_id s = 0; s < 3 && others; ++s) {
                    if (s != lt.seq_verify) {
                        batch.add(gen_token(n_vocab, s, n_prefix), n_prefix, s, true);
                    }
                }
                return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            };
            CTX_REQUIRE(decode_verify(ctx_roll.get(), true) && decode_verify(ctx_ref.get(), false),
                    tag + ": the verify batch decode failed");
            for (llama_seq_id s = 0; s < 3; ++s) {
                if (s != lt.seq_verify) {
                    CTX_REQUIRE(decode_one(ctx_ref.get(), gen_token(n_vocab, s, n_prefix), n_prefix, s),
                            tag + ": ref other");
                }
            }

            const llama_pos p0 = n_prefix + (llama_pos) (n_verify - n_rollback);

            CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx_ref.get()), lt.seq_verify, p0, -1),
                    tag + ": the rollback of the reference was refused");
            CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), lt.seq_verify, p0, -1),
                    tag + ": the rollback of the verified sequence was refused");

            const llama_token tok = gen_token(n_vocab, lt.seq_verify, p0);
            CTX_REQUIRE(decode_one(ctx_roll.get(), tok, p0, lt.seq_verify) && decode_one(ctx_ref.get(), tok, p0, lt.seq_verify),
                    tag + ": the decode after the rollback failed");

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: %s: missing logits after the rollback\n", __func__, tag.c_str());
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(l_roll, l_ref, n_vocab);
            CTX_REQUIRE(diff.nmse() <= 1e-6,
                    tag + ": the rollback restored another state (nmse " + std::to_string(diff.nmse()) + ")");

            TLOG_INF("%s: %s: the rolled-back sequence matched (nmse %g)\n", __func__, tag.c_str(), diff.nmse());
        }

        // idle seq refuses second partial rollback after unrelated {0,3} materializes its snapshot (with/without seq_cp fork)
        for (int unified : { 1, 0 }) for (bool fork : { false, true }) {
            ctx_opts o; o.n_ctx = 512; o.n_batch = 64; o.n_ubatch = 64; o.n_seq_max = 4; o.n_rs_seq = 4; o.kv_unified = unified;
            auto ctx = mr.ctx(o), clean_b = mr.ctx(o), clean_a = mr.ctx(o);
            if (!ctx || !clean_b || !clean_a) { return case_result::fail(); }
            if (llama_n_rs_seq(ctx.get()) < 3) { return case_result::skip("n_rs_seq < 3"); }
            for (llama_seq_id s = 0; s < 4; ++s) { CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, s, 0, 10), "idle prefill"); }
            CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 2, 10, 14) && llama_memory_seq_rm(llama_get_memory(ctx.get()), 2, 12, -1), "idle verify/rm");
            std::vector<uint8_t> st_b, st_a, st_r; CTX_REQUIRE(get_seq_state(ctx.get(), 2, 0, st_b), "idle state before");
            if (fork) { CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 3, -1, -1), "rm3"); llama_memory_seq_cp(llama_get_memory(ctx.get()), 2, 3, -1, -1); }
            common_batch b(ctx.get()); b.add(gen_token(n_vocab, 0, 10), 10, 0, true); b.add(gen_token(n_vocab, fork ? 2 : 3, fork ? 12 : 10), fork ? 12 : 10, 3, true);
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0 && !llama_memory_seq_rm(llama_get_memory(ctx.get()), 2, 11, -1), "idle stale rm");
            const float * lc_ptr = llama_get_logits_ith(ctx.get(), 1); CTX_REQUIRE(lc_ptr != nullptr, "idle child logits");
            std::vector<float> l_child(lc_ptr, lc_ptr + n_vocab); const llama_token t12 = gen_token(n_vocab, 2, 12);
            CTX_REQUIRE(get_seq_state(ctx.get(), 2, 0, st_a) && llama_memory_seq_rm(llama_get_memory(ctx.get()), 2, -1, -1) && set_seq_state(ctx.get(), 2, 0, st_a) &&
                        get_seq_state(ctx.get(), 2, 0, st_r) && st_b == st_a && st_a == st_r && set_seq_state(clean_b.get(), 2, 0, st_b) && set_seq_state(clean_a.get(), 2, 0, st_a), "idle state");
            if (fork && !unified) {
                llama_memory_seq_cp(llama_get_memory(clean_b.get()), 2, 3, -1, -1);
                CTX_REQUIRE(decode_one(clean_b.get(), t12, 12, 3) && compare_logits(l_child.data(), llama_get_logits_ith(clean_b.get(), 0), n_vocab).nmse() <= 1e-6 && llama_memory_seq_rm(llama_get_memory(clean_b.get()), 3, -1, -1), "idle child");
            }
            CTX_REQUIRE(decode_one(clean_b.get(), t12, 12, 2) && decode_one(clean_a.get(), t12, 12, 2) &&
                        compare_logits(llama_get_logits_ith(clean_a.get(), 0), llama_get_logits_ith(clean_b.get(), 0), n_vocab).nmse() <= 1e-6, "idle logits");
        }
        // gapped {0,2} moves idle seq 1: cross-call rollback refused; within-call retry protects {1:4,2:1,3:1} and 5-slot {1,4,2,3}
        auto add_rows = [&](common_batch & b, llama_seq_id s, llama_pos p0, int n) { for (int r = 0; r < n; ++r) { b.add(gen_token(n_vocab, s, p0 + r), p0 + r, s, true); } };
        for (const bool five : { false, true }) {
            ctx_opts o; o.n_ctx = 640; o.n_batch = 64; o.n_ubatch = 32; o.n_seq_max = five ? 5 : 4; o.n_rs_seq = 3; o.kv_unified = 0;
            auto ctx = mr.ctx(o), ref = mr.ctx(o); if (!ctx || !ref) { return case_result::fail(); }
            if (llama_n_rs_seq(ctx.get()) < 3) { return case_result::skip("n_rs_seq < 3"); }
            if (!five && !llama_get_memory(ctx.get())->get_can_join_gaps()) { continue; }
            for (llama_seq_id s = 0; s < (llama_seq_id) o.n_seq_max; ++s) { CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, s, 0, 12), "gap-rs prefill"); }
            for (llama_seq_id s = 1; s <= (five ? 3 : 1); ++s) { CTX_REQUIRE(decode_gen(ref.get(), n_vocab, s, 0, 12), "gap-rs ref"); }
            if (!five) { CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 1, 12, 16) && decode_gen(ref.get(), n_vocab, 1, 12, 16), "gap-rs prior4"); }
            { common_batch b(ctx.get()); add_rows(b, 0, 12, 1); add_rows(b, 2, 12, 1); CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "gap-rs {0,2}"); }
            if (!five) { CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, 14, -1), "gap-rs cross-call refuse"); }
            const llama_pos p1 = five ? 12 : 16; const llama_token tn = gen_token(n_vocab, 1, p1 + 2);
            { common_batch b(ctx.get()); add_rows(b, 1, p1, 4); if (five) { add_rows(b, 4, 12, 4); } add_rows(b, 2, 13, five ? 4 : 1); add_rows(b, 3, 12, five ? 4 : 1);
              CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "gap-rs verify"); }
            { common_batch b(ref.get()); for (llama_seq_id s = 1; s <= (five ? 3 : 1); ++s) { add_rows(b, s, p1, 4); }
              CTX_REQUIRE(llama_process(ref.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0 && llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, p1 + 2, -1) &&
                        llama_memory_seq_rm(llama_get_memory(ref.get()), 1, p1 + 2, -1) && decode_one(ctx.get(), tn, p1 + 2, 1) && decode_one(ref.get(), tn, p1 + 2, 1) &&
                        compare_logits(llama_get_logits_ith(ctx.get(), 0), llama_get_logits_ith(ref.get(), 0), n_vocab).nmse() <= 1e-4, "gap-rs rollback"); }
        }
        // 16 slots, ubatch 64, depth 7: odd-tail reservation covers growing 3x5..3x8 snapshot scans without realloc
        { ctx_opts o; o.n_ctx = 1024; o.n_batch = 64; o.n_ubatch = 64; o.n_seq_max = 16; o.n_rs_seq = 7; o.kv_unified = 0; auto ctx = mr.ctx(o); if (!ctx) { return case_result::fail(); }
          if (llama_get_memory(ctx.get())->get_can_join_gaps() && llama_n_rs_seq(ctx.get()) >= 7) {
              llama_pos p = 4; for (llama_seq_id s : { 0, 1, 3 }) { CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, s, 0, 4), "odd16 prefill"); }
              for (int w : { 5, 6, 7, 8 }) { common_batch b(ctx.get()); for (llama_seq_id s : { 0, 1, 3 }) { add_rows(b, s, p, w); } CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, b.get()) == 0, "odd16 grow"); p += w; } } }

        return case_result::pass();
    }
};

// decode a prompt into seq 0, share its cells with a second sequence, then keep decoding both
struct case_shared_seq_reserve : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "shared"; }

    const char * description() const override {
        return "sequences sharing cells keep decoding correctly after a seq_cp";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t n_seqs     = 2;
        constexpr uint32_t n_prompt   = 128;
        constexpr uint32_t n_continue = 32;

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_batch    = 256;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.kv_unified = 1; // only a unified cache shares cells on seq_cp

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
            TLOG_ERR("%s: prompt decode failed\n", __func__);
            return case_result::fail();
        }

        // this is what llama-batched-bench does for -pps
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

        for (uint32_t i = 0; i < n_continue; ++i) {
            const llama_pos pos = (llama_pos) (n_prompt + i);

            common_batch batch(ctx.get());
            for (uint32_t s = 0; s < n_seqs; ++s) {
                batch.add(gen_token(n_vocab, (llama_seq_id) s, pos), pos, (llama_seq_id) s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "shared-seq decode failed at step " + std::to_string(i));

            for (uint32_t s = 0; s < n_seqs; ++s) {
                const float * logits = llama_get_logits_ith(ctx.get(), (int) s);
                if (logits == nullptr) {
                    TLOG_ERR("%s: missing shared-seq logits at index %u\n", __func__, s);
                    return case_result::fail();
                }

                bool finite = true;
                for (int t_ = 0; t_ < n_vocab; ++t_) {
                    finite = finite && std::isfinite(logits[t_]);
                }

                CTX_REQUIRE(finite, "non-finite shared-seq logit at step " + std::to_string(i) + ", seq " + std::to_string(s));
            }
        }

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after seq_cp)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_rollback_bound>());
    cases.push_back(std::make_unique<case_rollback_cell_move>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>());

    return cases;
}
