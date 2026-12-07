// Model-free Release-active unit test for the llama-server completion-first (SRTF)
// prefill scheduler planner (tools/server/server-prefill-plan.h).
//
// Zero GPU / model / HTTP runtime required.  Replays the exact step-by-step prompt
// scheduling for M4b (4 x 2048, -b = -ub = 4096) with model_recurrent false and true,
// starvation guards (including rotating short prompts), prefill_duty completion
// exemption aligned with the production batching rules, actual-fill wait counters,
// the default-retained 4-token checkpoint tail, the opt-in SKIP_TAIL=1 / -ctxcp 0
// tail skip, and the LLAMA_SERVER_PREFILL_SRTF opt-in / off fallback.
//
// Negative falsification modes (each simulates one regression; must exit RC=1 under
// -DNDEBUG):
//   --falsify-ttft-waterfill         : old max-min water-fill budget (no completion-first)
//   --falsify-ttft-no-duty-exempt    : completion step is deferred into a decode-only burst
//   --falsify-ttft-tail-cut          : SKIP_TAIL=1 still cuts the 4-token completion tail
//   --falsify-ttft-no-starvation     : starvation guard disabled (long prompt starves)
//   --falsify-ttft-drip-starvation   : any tiny take resets the wait counter (1-token drip)
//   --falsify-ttft-killswitch-leak   : kill-switch still applies SRTF duty/tail exemptions
//   --falsify-ttft-starve-order      : starved group still ordered by shortest remaining
//   --falsify-ttft-ignored-batch-compat : candidate/duty ignores LoRA / input compatibility
//   --falsify-ttft-ignored-cont-batching: candidate/duty ignores cont_batching gate
//   --falsify-ttft-ignored-kv-room   : candidate/duty ignores n_batch_fill / room cap
//   --falsify-ttft-planned-wait-reset: wait clears from planned budget, not actual fill
//   --falsify-ttft-ignored-tail-duty : duty exemption ignores the near-tail checkpoint cut
//   --falsify-ttft-optimistic-prefix : duty exemption trusts an unverified cached prefix
//   --falsify-ttft-user-msg-ckpt-duty: duty exemption ignores the user-message checkpoint break
//   --falsify-ttft-mtmd-short-tail-duty: planning ignores leading-media has_mtmd (short-tail bug)
//   --falsify-ttft-trailing-media-drop: collect_prefill_reqs resets remaining to the post-media
//                                       text count and drops a slot whose task ends in media

#include "../tools/server/server-prefill-plan.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_fails  = 0;

#define CHECK_TTFT(cond, msg)                                                              \
    do {                                                                                   \
        ++g_checks;                                                                        \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL line %d: %s (%s)\n", __LINE__, #cond, (msg));      \
            ++g_fails;                                                                     \
        }                                                                                  \
    } while (0)

std::string vec_str(const std::vector<int32_t> & v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) {
            s += ",";
        }
        s += std::to_string(v[i]);
    }
    s += "]";
    return s;
}

void check_vec(const char * what, const std::vector<int32_t> & got, const std::vector<int32_t> & want) {
    ++g_checks;
    if (got != want) {
        ++g_fails;
        std::fprintf(stderr, "FAIL %s: got %s want %s\n", what, vec_str(got).c_str(), vec_str(want).c_str());
    }
}

enum falsify_mode {
    FALSIFY_NONE = 0,
    FALSIFY_WATERFILL,
    FALSIFY_NO_DUTY_EXEMPT,
    FALSIFY_TAIL_CUT,
    FALSIFY_NO_STARVATION,
    FALSIFY_DRIP_STARVATION,
    FALSIFY_KILLSWITCH_LEAK,
    FALSIFY_STARVE_ORDER,
    FALSIFY_IGNORED_BATCH_COMPAT,
    FALSIFY_IGNORED_CONT_BATCHING,
    FALSIFY_IGNORED_KV_ROOM,
    FALSIFY_PLANNED_WAIT_RESET,
    FALSIFY_IGNORED_TAIL_DUTY,
    FALSIFY_OPTIMISTIC_PREFIX_DUTY,
    FALSIFY_USER_MSG_CKPT_DUTY,
    FALSIFY_MTMD_SHORT_TAIL_DUTY,
    FALSIFY_TRAILING_MEDIA_DROP,
};

const char * mode_name(falsify_mode m) {
    switch (m) {
        case FALSIFY_WATERFILL:       return "waterfill";
        case FALSIFY_NO_DUTY_EXEMPT:  return "no-duty-exempt";
        case FALSIFY_TAIL_CUT:        return "tail-cut";
        case FALSIFY_NO_STARVATION:   return "no-starvation";
        case FALSIFY_DRIP_STARVATION: return "drip-starvation";
        case FALSIFY_KILLSWITCH_LEAK: return "killswitch-leak";
        case FALSIFY_STARVE_ORDER:    return "starve-order";
        case FALSIFY_IGNORED_BATCH_COMPAT: return "ignored-batch-compat";
        case FALSIFY_IGNORED_CONT_BATCHING: return "ignored-cont-batching";
        case FALSIFY_IGNORED_KV_ROOM: return "ignored-kv-room";
        case FALSIFY_PLANNED_WAIT_RESET: return "planned-wait-reset";
        case FALSIFY_IGNORED_TAIL_DUTY: return "ignored-tail-duty";
        case FALSIFY_OPTIMISTIC_PREFIX_DUTY: return "optimistic-prefix-duty";
        case FALSIFY_USER_MSG_CKPT_DUTY: return "user-msg-ckpt-duty";
        case FALSIFY_MTMD_SHORT_TAIL_DUTY: return "mtmd-short-tail-duty";
        case FALSIFY_TRAILING_MEDIA_DROP: return "trailing-media-drop";
        default:                      return "none";
    }
}

using namespace server_prefill_plan;

// ---------------------------------------------------------------------------
// Deterministic step replay of the scheduler's prompt fill loop
// ---------------------------------------------------------------------------

struct sim_slot {
    int     id              = 0;
    int64_t task_tokens     = 0;
    int64_t prompt_tokens   = 0;
    int64_t order           = 0;
    int     task_type       = 0;     // can_batch_with: task type must match
    int     inp_embd        = 0;     // can_batch_with: input mode / embedding row count
    int     lora            = 0;     // can_batch_with: LoRA class
    bool    no_batching     = false; // can_batch_with: flat-ubatch task
    bool    generating      = false; // contributes one decode row at the start of the next step
    bool    done            = false;
    int     completion_step = -1;    // 1-based step when the prompt finished (first token)
    int64_t cached_prefix   = 0;     // optimistic common-prefix deduction a STARTED slot sees
    int64_t reuse_past      = -1;    // actual n_past after cache qualification (-1: cached_prefix)
    std::vector<int64_t> user_starts; // message_spans user-message start positions
    int64_t last_user_pos   = -1;
    std::vector<int64_t> checkpoint_tokens; // checkpoint n_tokens, chronological (back() consulted)
    std::vector<std::pair<int64_t, int64_t>> media_chunks; // (start index, token length) LLAMA_TOKEN_NULL chunks
    int32_t n_tokens_split  = -1;
    int32_t n_tokens_shared = 0;
    bool    waiting_child   = false; // a WAIT_OTHER child waits for n_tokens_shared
    int32_t alora_invocation_start = -1;
    bool    is_alora        = false; // lora_all_alora()
};

struct sim_config {
    int32_t n_batch           = 4096;
    int32_t n_ubatch          = 4096;
    int32_t prefill_chunk     = -1; // -1 = one ubatch, 0 = no cap, >0 explicit
    int32_t prefill_duty      = 16;
    bool    fair              = true;
    int32_t skew              = 1;
    bool    short_first       = true;
    bool    recurrent         = false;
    bool    srtf              = true; // LLAMA_SERVER_PREFILL_SRTF master switch
    int32_t starve_limit      = k_default_starve_limit;
    bool    cont_batching     = true;
    int32_t kv_free_step      = -1; // >= 0: LLAMA_SERVER_KV_FULL_STOP room left after decode rows
    bool    do_checkpoint     = true;
    int32_t ckpt_short_tail   = 0;
    int64_t checkpoint_min_step = 8192;
    bool    skip_tail_on_completion = false; // opt-in LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL=1
};

struct step_record {
    int                  step                = 0;
    bool                 prefill_now         = true;
    bool                 duty_would_defer    = false;
    bool                 completion_ready    = false;
    int                  decode_rows         = 0;
    int                  prompt_added        = 0;
    std::vector<int32_t> budget;
    std::vector<int32_t> added;
    std::vector<int32_t> completed; // slot ids
    std::vector<int32_t> waits;     // per-slot wait counters after the actual-fill update
};

struct replay_result {
    std::vector<step_record> steps;
    std::vector<sim_slot>    slots;
    std::vector<int32_t>     completion_step; // per slot, 0 if never
    bool                     all_done = false;
};

struct replay_opts {
    sim_config cfg;
    bool force_waterfill   = false; // falsify: skip completion-first allocation
    bool force_no_duty     = false; // falsify: never exempt a completion step from duty
    bool force_tail_cut    = false; // falsify: never exempt the 4-token tail
    bool force_no_starve   = false; // falsify: starvation guard disabled
    bool force_helper_srtf = false; // falsify: apply SRTF duty/tail even when cfg.srtf == false
    bool force_ignore_batch_compat  = false; // falsify: collect incompatible task/LoRA/input candidates
    bool force_ignore_cont_batching = false; // falsify: collect/duty despite !cont_batching && decode rows
    bool force_ignore_kv_room       = false; // falsify: ignore n_batch_fill room in completion/planning
    bool force_planned_wait_update  = false; // falsify: reset wait from planned budget, not actual fill
    bool force_ignore_tail_duty     = false; // falsify: completion eligibility ignores the tail cut
    bool force_ignore_prefix_opt    = false; // falsify: completion eligibility trusts optimistic prefix
    bool force_ignore_user_ckpt     = false; // falsify: completion eligibility ignores user-message break
    bool force_ignore_mtmd          = false; // falsify: planning ignores leading-media has_mtmd (old 3058 bug)
    bool force_trailing_media_drop  = false; // falsify: r reset to post-media text count drops trailing media
};

bool sim_can_batch(const sim_slot & a, const sim_slot & b) {
    return batchable(false, false, a.no_batching, b.no_batching,
            a.task_type, b.task_type, a.inp_embd, b.inp_embd, a.lora == b.lora);
}

bool sim_media_chunk_at(const sim_slot & s, int64_t pos, int64_t & len) {
    for (const auto & m : s.media_chunks) {
        if (m.first == pos) {
            len = m.second;
            return true;
        }
    }
    return false;
}

int64_t sim_process_leading_media(const sim_slot & s, int64_t pos, bool & has_mtmd) {
    has_mtmd = false;
    while (pos < s.task_tokens && pos != (int64_t) s.n_tokens_split) {
        int64_t len = 0;
        if (!sim_media_chunk_at(s, pos, len) || len <= 0) {
            break;
        }
        has_mtmd = true;
        pos += len;
    }
    return pos;
}

bool sim_has_media_from(const sim_slot & s, int64_t pos) {
    for (const auto & m : s.media_chunks) {
        const int64_t end = m.first + m.second;
        if (m.first < s.task_tokens && end > pos) {
            return true;
        }
    }
    return false;
}

bool sim_is_user_start(const sim_slot & s, int64_t pos) {
    for (const int64_t u : s.user_starts) {
        if (u == pos) {
            return true;
        }
    }
    return false;
}

// A STARTED fill erases checkpoints invalidated by the new prompt before filling; with
// resolved n_past == 0 only a zero-token checkpoint survives (aligned slots keep all).
std::vector<int64_t> sim_effective_checkpoints(const sim_slot & s, bool aligned) {
    std::vector<int64_t> out;
    for (const int64_t n : s.checkpoint_tokens) {
        if (aligned || n == 0) {
            out.push_back(n);
        }
    }
    return out;
}

replay_result run_replay(std::vector<sim_slot> slots_in, const replay_opts & opts, int max_steps) {
    replay_result res;
    res.slots = slots_in;
    const sim_config & cfg = opts.cfg;
    const int nslots = (int) res.slots.size();

    std::vector<int32_t> prefill_skipped((size_t) nslots, 0);
    // A slot that starts with tokens already evaluated is a PROCESSING_PROMPT continuation;
    // a slot at 0 is STARTED and gets its cached prefix resolved in its first fill.
    std::vector<char> prefix_aligned((size_t) nslots, 0);
    for (int i = 0; i < nslots; ++i) {
        prefix_aligned[(size_t) i] = res.slots[(size_t) i].prompt_tokens > 0 ? 1 : 0;
    }
    int32_t slot_next = 0;
    int32_t prefill_idle_steps = 0;
    int64_t prefill_idle_us = 0;
    int64_t prefill_step_us = 0;
    bool    prefill_idle_prev = false;
    bool    prefill_step_prev = false;
    int64_t prev_step_us = 0;

    // helper_srtf: SRTF duty/tail exemptions enabled (master switch or a leak falsify).
    const bool helper_srtf = opts.force_helper_srtf || cfg.srtf;

    for (int step = 1; step <= max_steps; ++step) {
        step_record rec;
        rec.step = step;
        rec.budget.assign((size_t) nslots, 0);
        rec.added.assign((size_t) nslots, 0);

        // Decode rows: first generating slot is the batch anchor; later generating slots
        // count only when they can batch with it (same rule as the generating loop).
        bool decode_active = false;
        int anchor_decode = -1;
        int32_t decode_rows = 0;
        for (int i = 0; i < nslots; ++i) {
            if (!res.slots[(size_t) i].generating) {
                continue;
            }
            decode_active = true;
            if (anchor_decode < 0) {
                anchor_decode = i;
                ++decode_rows;
            } else if (sim_can_batch(res.slots[(size_t) anchor_decode], res.slots[(size_t) i])) {
                ++decode_rows;
            }
        }
        rec.decode_rows = (int) decode_rows;

        int32_t n_batch_fill = cfg.n_batch;
        if (cfg.kv_free_step >= 0 && decode_rows > 0) {
            n_batch_fill = std::min(cfg.n_batch, decode_rows + cfg.kv_free_step);
        }
        const bool prompt_fill = prompt_fill_this_step(cfg.cont_batching, decode_rows);
        const int32_t window = prefill_step_prompt_budget(
                cfg.n_batch, cfg.n_ubatch, cfg.prefill_chunk, decode_active, decode_rows);
        const int32_t avail = opts.force_ignore_kv_room
            ? window
            : prompt_step_budget(cfg.n_batch, cfg.n_ubatch, cfg.prefill_chunk,
                    decode_active, decode_rows, n_batch_fill);

        // all prompt slots in slot order, and the production-eligible candidates for this
        // step's shared batch (cont_batching gate + can_batch_with compatibility chain)
        std::vector<slot_req> all_reqs;
        std::vector<int> all_slot;
        std::vector<char> all_drop;
        std::vector<slot_req> cand_reqs;
        std::vector<int> cand_slot;
        std::vector<char> owed((size_t) nslots, 0);
        for (int i = 0; i < nslots; ++i) {
            const auto & s = res.slots[(size_t) i];
            if (s.done || s.generating) {
                continue;
            }
            const bool aligned = prefix_aligned[(size_t) i] != 0;
            int64_t rem = s.task_tokens - s.prompt_tokens;
            bool prefix_optimistic = false;
            if (!aligned && s.cached_prefix > 0) {
                // STARTED slot: the planner only has the optimistic common-prefix deduction;
                // the fill resolves the real prefix and may roll it back earlier.
                rem = std::max<int64_t>(s.task_tokens - s.cached_prefix, 1);
                prefix_optimistic = true;
            }
            const int64_t fill_start = aligned ? s.prompt_tokens : 0;
            bool has_mtmd = false;
            bool mtmd_blocks = false;
            bool fill_break_blocks = false;
            int64_t text_start = fill_start;
            int64_t text_remaining = rem;
            bool drop_trailing_media = false;
            if (!prefix_optimistic) {
                // Mirror the production fill loop's leading mtmd chunks: decoded before the
                // text fill and has_mtmd is passed to the near-tail checkpoint rule.
                text_start = sim_process_leading_media(s, fill_start, has_mtmd);
                mtmd_blocks = has_mtmd || sim_has_media_from(s, text_start);
                // text_remaining is the post-media text tail for the near-tail checkpoint
                // check; rem keeps the whole remaining task length including media
                // placeholders, so a trailing-media slot is still scheduled.
                text_remaining = s.task_tokens - text_start;
                // Old bug falsified here: r reset to the post-media text count (0) drops
                // the slot from the SRTF candidate list.
                drop_trailing_media = opts.force_trailing_media_drop && text_remaining <= 0;
                if (s.n_tokens_shared > 0 && fill_start != (int64_t) s.n_tokens_shared) {
                    if (s.waiting_child &&
                        text_start <= (int64_t) s.n_tokens_shared &&
                        (int64_t) s.n_tokens_shared < s.task_tokens) {
                        fill_break_blocks = true;
                    }
                }
                if (s.n_tokens_split >= 0 &&
                    (int64_t) s.n_tokens_split >= text_start &&
                    (int64_t) s.n_tokens_split < s.task_tokens) {
                    fill_break_blocks = true;
                }
                if (s.is_alora && s.alora_invocation_start > 0) {
                    const int64_t alora_boundary = (int64_t) s.alora_invocation_start - 1;
                    if (alora_boundary > fill_start &&
                        text_start <= alora_boundary &&
                        alora_boundary < s.task_tokens) {
                        fill_break_blocks = true;
                    }
                }
            }
            if (rem <= 0) {
                continue;
            }
            owed[(size_t) i] = 1;
            int64_t plan_rem = rem;
            int64_t tail_rem = text_remaining;
            bool plan_has_mtmd = has_mtmd;
            bool plan_mtmd_blocks = mtmd_blocks;
            if (opts.force_ignore_mtmd) {
                // Old bug: planning used has_mtmd=false and the raw pre-media remaining.
                plan_rem = s.task_tokens - fill_start;
                tail_rem = plan_rem;
                plan_has_mtmd = false;
                plan_mtmd_blocks = false;
            }
            ckpt_tail_input tail;
            tail.srtf_enabled            = helper_srtf;
            tail.skip_tail_on_completion = cfg.skip_tail_on_completion;
            tail.do_checkpoint           = cfg.do_checkpoint;
            tail.has_mtmd                = plan_has_mtmd;
            tail.n_batch                 = cfg.n_batch;
            tail.n_ubatch                = cfg.n_ubatch;
            tail.ckpt_short_tail         = cfg.ckpt_short_tail;
            slot_req r;
            r.remaining = plan_rem;
            r.order     = s.order;
            r.slot_id   = i;
            r.preempted = false;
            r.tail_cut_blocks_completion = opts.force_ignore_tail_duty
                ? false : (plan_mtmd_blocks || checkpoint_tail_blocks_completion(tail, tail_rem));
            user_ckpt_input uc;
            uc.do_checkpoint = cfg.do_checkpoint;
            uc.task_tokens = s.task_tokens;
            uc.prompt_start = text_start;
            uc.user_starts = s.user_starts;
            uc.last_user_pos = s.last_user_pos;
            const std::vector<int64_t> ckpts = sim_effective_checkpoints(s, aligned);
            uc.has_checkpoints = !ckpts.empty();
            uc.last_checkpoint_tokens = ckpts.empty() ? 0 : ckpts.back();
            uc.checkpoint_min_step = cfg.checkpoint_min_step;
            r.user_ckpt_blocks_completion = opts.force_ignore_user_ckpt
                ? false : user_message_ckpt_blocks_completion(uc);
            r.mtmd_blocks_completion = plan_mtmd_blocks;
            r.fill_break_blocks_completion = fill_break_blocks;
            r.prefix_optimistic = opts.force_ignore_prefix_opt
                ? false : prefix_optimistic;
            all_reqs.push_back(r);
            all_slot.push_back(i);
            all_drop.push_back(drop_trailing_media ? 1 : 0);
        }
        const bool collect_ok = opts.force_ignore_cont_batching || prompt_fill;
        if (collect_ok) {
            int anchor = anchor_decode;
            for (size_t j = 0; j < all_reqs.size(); ++j) {
                const int i = all_slot[j];
                if (opts.force_trailing_media_drop && all_drop[j]) {
                    continue; // old bug: slot dropped when remaining was only media
                }
                if (!opts.force_ignore_batch_compat && anchor >= 0 &&
                    !sim_can_batch(res.slots[(size_t) anchor], res.slots[(size_t) i])) {
                    continue;
                }
                if (anchor < 0) {
                    anchor = i;
                }
                cand_reqs.push_back(all_reqs[j]);
                cand_slot.push_back(i);
            }
        }

        // completion readiness for the duty exemption: only eligible candidates, evaluated
        // with the real step window capped by n_batch_fill room
        if (helper_srtf && cfg.prefill_duty > 1 && decode_rows > 0) {
            rec.completion_ready = any_completion_ready(cand_reqs, avail);
            if (rec.completion_ready && cfg.fair && !cand_reqs.empty()) {
                config pcfg;
                pcfg.srtf_enabled = true;
                pcfg.starve_limit = opts.force_no_starve ? 1000000 : cfg.starve_limit;
                pcfg.recurrent    = cfg.recurrent;
                pcfg.n_ubatch     = cfg.n_ubatch;
                pcfg.room         = (int64_t) n_batch_fill - (int64_t) decode_rows;
                pcfg.paused       = false;
                prefill_skipped.resize((size_t) nslots, 0);
                std::vector<int32_t> skipped(cand_reqs.size(), 0);
                for (size_t i = 0; i < cand_reqs.size(); ++i) {
                    skipped[i] = prefill_skipped[(size_t) cand_slot[i]];
                }
                const plan_result plan = plan_prompt_budget(cand_reqs, avail, pcfg, skipped);
                if (plan.applied) {
                    rec.completion_ready = plan.any_completion;
                }
            }
        }
        if (opts.force_no_duty) {
            rec.completion_ready = false;
        }

        duty_state ds;
        ds.srtf_enabled       = helper_srtf && !opts.force_no_duty;
        ds.prefill_duty       = cfg.prefill_duty;
        ds.batch_size         = decode_rows;
        ds.prefill_idle_steps = prefill_idle_steps;
        ds.prefill_idle_us    = prefill_idle_us;
        ds.prefill_step_us    = prefill_step_us;
        ds.completion_ready   = rec.completion_ready;

        duty_state ds_legacy = ds;
        ds_legacy.srtf_enabled = false;
        rec.duty_would_defer = !decide_prefill_now(ds_legacy);

        const bool prefill_now = decide_prefill_now(ds);
        rec.prefill_now = prefill_now;

        // duty counters (mirror server-context.cpp)
        const int64_t step_us = prev_step_us;
        if (prefill_step_prev) {
            prefill_step_us = step_us;
        }
        if (prefill_now) {
            prefill_idle_steps = 0;
            prefill_idle_us = 0;
        } else {
            prefill_idle_steps += 1;
            prefill_idle_us = prefill_idle_prev ? prefill_idle_us + step_us : 0;
        }
        prefill_idle_prev = !prefill_now;

        // prompt budget
        if (prefill_now) {
            const bool use_srtf = cfg.srtf && !opts.force_waterfill;
            if (use_srtf) {
                if (!cand_reqs.empty()) {
                    config pcfg;
                    pcfg.srtf_enabled = true;
                    pcfg.starve_limit = opts.force_no_starve ? 1000000 : cfg.starve_limit;
                    pcfg.recurrent    = cfg.recurrent;
                    pcfg.n_ubatch     = cfg.n_ubatch;
                    pcfg.room         = (int64_t) n_batch_fill - (int64_t) decode_rows;
                    pcfg.paused       = false;

                    prefill_skipped.resize((size_t) nslots, 0);
                    std::vector<int32_t> skipped(cand_reqs.size(), 0);
                    for (size_t i = 0; i < cand_reqs.size(); ++i) {
                        skipped[i] = prefill_skipped[(size_t) cand_slot[i]];
                    }
                    const plan_result plan = plan_prompt_budget(cand_reqs, avail, pcfg, skipped);
                    if (plan.applied) {
                        for (size_t i = 0; i < cand_slot.size(); ++i) {
                            rec.budget[(size_t) cand_slot[i]] = plan.budget[i];
                        }
                    }
                }
            } else if (!all_reqs.empty()) {
                // legacy r735 share_prompt_budget(): active in slot_next rotation, optional
                // short_first ubatch share for recurrent models, then max-min water-fill.
                std::vector<int> active; // slot ids in rotated order
                for (int i = 0; i < nslots; ++i) {
                    const int k = (slot_next + i) % nslots;
                    if (std::find(all_slot.begin(), all_slot.end(), k) != all_slot.end()) {
                        active.push_back(k);
                    }
                }
                std::vector<int64_t> remaining((size_t) nslots, 0);
                for (size_t i = 0; i < all_reqs.size(); ++i) {
                    remaining[(size_t) all_slot[i]] = all_reqs[i].remaining;
                }

                bool handled = false;
                if (cfg.short_first && cfg.recurrent && !opts.force_waterfill &&
                    cfg.n_ubatch > 0 && window >= cfg.n_ubatch &&
                    (int32_t) active.size() > window / cfg.n_ubatch) {
                    prefill_skipped.resize((size_t) nslots, 0);
                    std::vector<char> is_active((size_t) nslots, 0);
                    for (int k : active) {
                        is_active[(size_t) k] = 1;
                    }
                    for (int k = 0; k < nslots; ++k) {
                        if (!is_active[(size_t) k]) {
                            prefill_skipped[(size_t) k] = 0;
                        }
                    }
                    std::vector<int64_t> left((size_t) nslots, 0);
                    for (int k : active) {
                        left[(size_t) k] = std::max<int64_t>(1, remaining[(size_t) k]);
                    }
                    std::stable_sort(active.begin(), active.end(), [&](int a, int b) {
                        const bool wait_a = prefill_skipped[(size_t) a] >= 4;
                        const bool wait_b = prefill_skipped[(size_t) b] >= 4;
                        return wait_a != wait_b ? wait_a : left[(size_t) a] < left[(size_t) b];
                    });
                    int32_t budget = window;
                    for (int k : active) {
                        const int64_t need = left[(size_t) k];
                        const int32_t take = need <= (int64_t) budget ? (int32_t) need
                            : (budget / cfg.n_ubatch) * cfg.n_ubatch;
                        rec.budget[(size_t) k] = take;
                        budget -= take;
                        prefill_skipped[(size_t) k] = take > 0 ? 0 : prefill_skipped[(size_t) k] + 1;
                    }
                    handled = true;
                }
                if (!handled) {
                    prefill_skipped.clear();
                    int32_t budget = std::max(window, (int32_t) active.size());
                    std::vector<int> next_active;
                    for (int k : active) {
                        rec.budget[(size_t) k] += 1;
                        remaining[(size_t) k] -= 1;
                        budget -= 1;
                        if (remaining[(size_t) k] > 0) {
                            next_active.push_back(k);
                        }
                    }
                    active.swap(next_active);
                    while (!active.empty() && budget > 0) {
                        int64_t wsum = 0;
                        for (size_t i = 0; i < active.size(); ++i) {
                            wsum += cfg.skew > 1 && i == 0 ? cfg.skew : 1;
                        }
                        if (wsum <= 0) {
                            break;
                        }
                        int32_t budget_before = budget;
                        std::vector<int> next2;
                        for (size_t i = 0; i < active.size(); ++i) {
                            const int k = active[i];
                            const int64_t w = cfg.skew > 1 && i == 0 ? cfg.skew : 1;
                            const int64_t share_i = (int64_t) budget_before * w / wsum;
                            const int64_t take = std::min<int64_t>(remaining[(size_t) k], share_i);
                            rec.budget[(size_t) k] += (int32_t) take;
                            remaining[(size_t) k] -= take;
                            budget -= (int32_t) take;
                            if (remaining[(size_t) k] > 0) {
                                next2.push_back(k);
                            }
                        }
                        active.swap(next2);
                        if (budget == budget_before) {
                            break;
                        }
                    }
                    slot_next = (slot_next + 1) % nslots;
                }
            }
        }

        // fill loop (prompt tokens only)
        int32_t batch_used = decode_rows;
        const bool tail_srtf = helper_srtf && !opts.force_tail_cut;
        int added_total = 0;

        if (prompt_fill) {
            int anchor_fill = anchor_decode;
            for (int i = 0; i < nslots; ++i) {
                sim_slot & s = res.slots[(size_t) i];
                if (s.done || s.generating) {
                    continue;
                }
                if (s.prompt_tokens >= s.task_tokens) {
                    continue;
                }
                if (batch_used >= n_batch_fill) {
                    continue; // batch full: remaining slots skipped this step
                }
                if (anchor_fill >= 0 && !sim_can_batch(res.slots[(size_t) anchor_fill], s)) {
                    continue; // cannot batch with the rows already in this batch
                }
                int32_t n_prompt_budget = rec.budget[(size_t) i];
                if (n_prompt_budget <= 0) {
                    continue; // prompt-budget gate
                }
                const bool was_aligned = prefix_aligned[(size_t) i] != 0;
                if (!was_aligned) {
                    // First fill of a STARTED slot: production resolves the real prefix inside
                    // the fill (get_reuse can roll it back to an earlier checkpoint or to 0).
                    const int64_t past = s.reuse_past >= 0 ? s.reuse_past : s.cached_prefix;
                    const int64_t max_past = s.task_tokens > 0 ? s.task_tokens - 1 : 0;
                    s.prompt_tokens = std::min<int64_t>(std::max<int64_t>(past, 0), max_past);
                    prefix_aligned[(size_t) i] = 1;
                }
                const int64_t fill_start = s.prompt_tokens;
                const bool wait_shared = s.n_tokens_shared > 0 &&
                    fill_start != (int64_t) s.n_tokens_shared && s.waiting_child;
                const bool alora_scale = s.is_alora && s.alora_invocation_start > 0 &&
                    (int64_t) s.alora_invocation_start - 1 > fill_start;
                const std::vector<int64_t> eff_ckpts = sim_effective_checkpoints(s, was_aligned);
                const int64_t n_prompt_tokens_before = s.prompt_tokens;
                bool has_mtmd = false;
                s.prompt_tokens = sim_process_leading_media(s, fill_start, has_mtmd);
                const int64_t n_prompt_start = s.prompt_tokens;
                const int64_t room = (int64_t) (n_batch_fill - batch_used);

                if (cfg.recurrent && cfg.n_ubatch > 0 && n_prompt_budget > 0) {
                    const int64_t remaining = s.task_tokens - s.prompt_tokens;
                    if (remaining <= n_prompt_budget && remaining <= room) {
                        n_prompt_budget = std::min<int32_t>(n_prompt_budget, (int32_t) room);
                    } else {
                        const int32_t want = n_prompt_budget < cfg.n_ubatch
                            ? cfg.n_ubatch
                            : (n_prompt_budget / cfg.n_ubatch) * cfg.n_ubatch;
                        const int32_t whole_room = ((int32_t) room / cfg.n_ubatch) * cfg.n_ubatch;
                        n_prompt_budget = whole_room > 0
                            ? std::min(want, whole_room)
                            : std::min<int32_t>(n_prompt_budget, (int32_t) room);
                    }
                }

                const int64_t remaining = s.task_tokens - s.prompt_tokens;
                const bool completes_this_step = tail_srtf &&
                    prompt_completes_in_step(remaining, n_prompt_budget, (int64_t) n_batch_fill - batch_used);

                while (s.prompt_tokens < s.task_tokens && batch_used < n_batch_fill &&
                       (int32_t) (s.prompt_tokens - n_prompt_start) < n_prompt_budget) {
                    const int64_t cur_idx = s.prompt_tokens;
                    int64_t media_len = 0;
                    if (sim_media_chunk_at(s, cur_idx, media_len)) {
                        break; // a media chunk after the leading run breaks at LLAMA_TOKEN_NULL
                    }
                    if (wait_shared && cur_idx == (int64_t) s.n_tokens_shared) {
                        break;
                    }
                    if (cur_idx == (int64_t) s.n_tokens_split) {
                        break;
                    }
                    if (alora_scale &&
                        cur_idx == (int64_t) s.alora_invocation_start - 1) {
                        break;
                    }
                    s.prompt_tokens += 1;
                    batch_used += 1;
                    rec.added[(size_t) i] += 1;
                    added_total += 1;

                    if (cfg.do_checkpoint && sim_is_user_start(s, s.prompt_tokens)) {
                        const int64_t pos = s.prompt_tokens;
                        const bool ckpt_empty = eff_ckpts.empty();
                        const int64_t last_ckpt = ckpt_empty ? 0 : eff_ckpts.back();
                        if (pos == s.last_user_pos || ckpt_empty ||
                            pos > last_ckpt + cfg.checkpoint_min_step) {
                            break;
                        }
                    }

                    ckpt_tail_input tail;
                    tail.srtf_enabled        = helper_srtf;
                    tail.skip_tail_on_completion = cfg.skip_tail_on_completion;
                    tail.completes_this_step = completes_this_step;
                    tail.do_checkpoint       = cfg.do_checkpoint;
                    tail.has_mtmd            = has_mtmd;
                    tail.task_tokens         = s.task_tokens;
                    tail.prompt_tokens       = s.prompt_tokens;
                    tail.n_prompt_start      = n_prompt_start;
                    tail.n_batch             = cfg.n_batch;
                    tail.n_ubatch            = cfg.n_ubatch;
                    tail.ckpt_short_tail     = cfg.ckpt_short_tail;
                    if (should_break_checkpoint_tail(tail)) {
                        break;
                    }
                }

                // Mirror production srtf_added: the actual prompt progress includes the
                // media placeholders decoded this fill, even when the pure-media step
                // adds no text row to the batch (n_tokens_cur == 0).
                const int64_t n_past_added = s.prompt_tokens - n_prompt_tokens_before;
                if (n_past_added > rec.added[(size_t) i]) {
                    rec.added[(size_t) i] = (int32_t) n_past_added;
                }

                if (s.prompt_tokens == s.task_tokens && rec.added[(size_t) i] > 0) {
                    s.done = true;
                    s.generating = true; // first token emitted: decode row from next step on
                    s.completion_step = step;
                    rec.completed.push_back(i);
                }
                if (anchor_fill < 0) {
                    anchor_fill = i; // the fill loop sets slot_batched after the first fill
                }
            }
        }

        // wait state: strictly from tokens actually filled this step (never the planned budget)
        if (cfg.srtf) {
            prefill_skipped.resize((size_t) nslots, 0);
            for (int i = 0; i < nslots; ++i) {
                const size_t ki = (size_t) i;
                if (!owed[(size_t) i]) {
                    prefill_skipped[ki] = 0;
                    continue;
                }
                const bool completed = rec.added[(size_t) i] > 0 &&
                    res.slots[(size_t) i].prompt_tokens == res.slots[(size_t) i].task_tokens;
                if (opts.force_planned_wait_update) {
                    const bool planned_progress = rec.budget[(size_t) i] > 0 || completed;
                    prefill_skipped[ki] = planned_progress ? 0 : prefill_skipped[ki] + 1;
                } else {
                    prefill_skipped[ki] = next_wait_steps(prefill_skipped[ki], rec.added[(size_t) i],
                            completed, prefill_now ? avail : 0);
                }
            }
        }
        rec.waits = prefill_skipped;

        rec.prompt_added = added_total;
        prefill_step_prev = prefill_now && added_total > 0;
        prev_step_us = (prefill_now && added_total > 0) ? 1000000 : 1000;

        res.steps.push_back(rec);

        bool all = true;
        for (const auto & s : res.slots) {
            if (s.completion_step < 0) {
                all = false;
                break;
            }
        }
        if (all) {
            res.all_done = true;
            break;
        }
    }

    res.completion_step.assign((size_t) nslots, 0);
    for (int i = 0; i < nslots; ++i) {
        res.completion_step[(size_t) i] = res.slots[(size_t) i].completion_step < 0
            ? 0 : res.slots[(size_t) i].completion_step;
    }
    return res;
}

// ---------------------------------------------------------------------------
// Positive + falsified cases
// ---------------------------------------------------------------------------

void test_planner_unit() {
    // M4b step 1: 4 x 2048, window 4096 -> 2 complete, 2 wait
    {
        std::vector<slot_req> reqs = {
            { 2048, 1, 0, false },
            { 2048, 2, 1, false },
            { 2048, 3, 2, false },
            { 2048, 4, 3, false },
        };
        config cfg;
        std::vector<int32_t> skipped(4, 0);
        const plan_result p = plan_prompt_budget(reqs, 4096, cfg, skipped);
        CHECK_TTFT(p.applied, "srtf plan applied");
        check_vec("m4b step1 budgets", p.budget, { 2048, 2048, 0, 0 });
        CHECK_TTFT(next_wait_steps(0, 2048, true, 4096) == 0, "m4b completed slot wait resets");
        CHECK_TTFT(next_wait_steps(0, 0, false, 4096) == 1, "m4b skipped slot wait increments");
        CHECK_TTFT(p.any_completion, "m4b step1 completion");
        check_vec("m4b step1 completion slots", p.completion_slots, { 0, 1 });
    }

    // M4b step 2: 2 x 2048, window 4094 -> 2048 finishes + 2046 partial
    {
        std::vector<slot_req> reqs = {
            { 2048, 3, 2, false },
            { 2048, 4, 3, false },
        };
        config cfg;
        std::vector<int32_t> skipped = { 1, 1 };
        const plan_result p = plan_prompt_budget(reqs, 4094, cfg, skipped);
        check_vec("m4b step2 budgets", p.budget, { 2048, 2046 });
        check_vec("m4b step2 completion slots", p.completion_slots, { 2 });
    }

    // SRTF order + FIFO deterministic tie-break
    {
        std::vector<slot_req> reqs = {
            { 1000, 1, 0, false },
            { 100,  2, 1, false },
        };
        config cfg;
        std::vector<int32_t> skipped(2, 0);
        const plan_result p = plan_prompt_budget(reqs, 256, cfg, skipped);
        check_vec("shortest first budgets", p.budget, { 156, 100 });
        check_vec("shortest first completion", p.completion_slots, { 1 });

        std::vector<slot_req> ties = {
            { 100, 20, 0, false },
            { 100, 10, 1, false },
        };
        const plan_result pt = plan_prompt_budget(ties, 100, cfg, std::vector<int32_t>(2, 0));
        check_vec("fifo tie budgets", pt.budget, { 0, 100 });
        check_vec("fifo tie completion", pt.completion_slots, { 1 });
    }

    // Legacy one-token floor when the decode window leaves <= active count
    {
        std::vector<slot_req> reqs = {
            { 100, 1, 0, false }, { 100, 2, 1, false },
            { 100, 3, 2, false }, { 100, 4, 3, false },
        };
        config cfg;
        const plan_result p = plan_prompt_budget(reqs, 2, cfg, std::vector<int32_t>(4, 0));
        CHECK_TTFT(p.applied, "one-token floor applied");
        check_vec("one-token floor budgets", p.budget, { 1, 1, 1, 1 });
    }

    // Paused slot: caller falls back to the legacy share path
    {
        std::vector<slot_req> reqs = { { 100, 1, 0, true } };
        config cfg;
        cfg.paused = true;
        const plan_result p = plan_prompt_budget(reqs, 100, cfg, std::vector<int32_t>(1, 0));
        CHECK_TTFT(!p.applied, "paused falls back to legacy");
        check_vec("paused legacy zero budget", p.budget, { 0 });
    }

    // Preempted recompute does not count as a first-token completion
    {
        std::vector<slot_req> reqs = { { 10, 1, 0, true } };
        config cfg;
        const plan_result p = plan_prompt_budget(reqs, 10, cfg, std::vector<int32_t>(1, 0));
        check_vec("preempted budget", p.budget, { 10 });
        CHECK_TTFT(!p.any_completion, "preempted is not a completion");
        CHECK_TTFT(p.completion_slots.empty(), "preempted no completion slots");
    }

    // Recurrent continuing prompt takes whole ubatches when one fits, partial fallback below one
    {
        std::vector<slot_req> reqs = {
            { 2048, 1, 0, false },
            { 2048, 2, 1, false },
        };
        config cfg;
        cfg.recurrent = true;
        cfg.n_ubatch = 512;
        const plan_result p = plan_prompt_budget(reqs, 1024, cfg, std::vector<int32_t>(2, 0));
        check_vec("recurrent whole-ubatch budgets 1024", p.budget, { 1024, 0 });

        cfg.room = -1; // unlimited room: a sub-ubatch remainder cannot be given to a continuing prompt
        const plan_result p2 = plan_prompt_budget(reqs, 700, cfg, std::vector<int32_t>(2, 0));
        check_vec("recurrent whole-ubatch, sub-ubatch leftover unused", p2.budget, { 512, 0 });

        // A completing short prompt must not have the batch room stolen by an earlier-slot
        // continuing prompt whose partial budget the production fill loop would round up.
        cfg.room = 2048;
        cfg.n_ubatch = 2048;
        std::vector<slot_req> reqs2 = {
            { 4096, 1, 0, false },
            { 601,  2, 1, false },
        };
        const plan_result p3 = plan_prompt_budget(reqs2, 2048, cfg, std::vector<int32_t>(2, 0));
        check_vec("recurrent completion-first budget", p3.budget, { 0, 601 });
        CHECK_TTFT(p3.any_completion && p3.completion_slots.size() == 1 && p3.completion_slots[0] == 1,
                   "recurrent completion slot recorded");

        // With less than one ubatch of batch room, the issue #547 partial fallback applies.
        cfg.room = 188;
        cfg.n_ubatch = 512;
        std::vector<slot_req> reqs3 = { { 2048, 1, 0, false } };
        const plan_result p4 = plan_prompt_budget(reqs3, 188, cfg, std::vector<int32_t>(1, 0));
        check_vec("recurrent sub-ubatch room fallback", p4.budget, { 188 });
    }

    // Starvation guard forces the waiting long prompt ahead
    {
        std::vector<slot_req> reqs = {
            { 4096, 1, 0, false },
            { 100,  2, 1, false },
        };
        config cfg;
        std::vector<int32_t> skipped = { 4, 0 };
        const plan_result p = plan_prompt_budget(reqs, 100, cfg, skipped);
        check_vec("starved long prompt first", p.budget, { 100, 0 });
        CHECK_TTFT(any_completion_ready(reqs, 100), "raw window sees short prompt as ready");
        CHECK_TTFT(!p.any_completion, "plan-aware duty: starved long takes window, no completion");
    }

    // Inside the starved group the oldest waiter wins, not the shortest remaining.  A long
    // prompt (wait 5) must beat a freshly-starved short prompt (wait 4) even though the
    // short prompt has fewer tokens left.
    {
        std::vector<slot_req> reqs = {
            { 4096, 1, 0, false }, // long prompt, oldest waiter
            { 1024, 2, 1, false }, // short prompt at the starvation threshold
        };
        config cfg;
        std::vector<int32_t> waits = { 5, 4 };
        const plan_result p = plan_prompt_budget(reqs, 1024, cfg, waits);
        check_vec("starved oldest waiter beats shorter newcomer", p.budget, { 1024, 0 });
        // Equal wait counters fall back to stable slot order.
        const plan_result p_tie = plan_prompt_budget(reqs, 1024, cfg, std::vector<int32_t>{ 4, 4 });
        check_vec("starved equal wait uses stable slot order", p_tie.budget, { 1024, 0 });
    }
}

void test_duty_unit() {
    duty_state st;
    st.srtf_enabled = true;
    st.prefill_duty = 16;
    st.batch_size = 2;
    st.prefill_idle_steps = 0;
    st.prefill_idle_us = 0;
    st.prefill_step_us = 1000000;
    st.completion_ready = false;
    CHECK_TTFT(!decide_prefill_now(st), "duty defers non-completion step");
    st.completion_ready = true;
    CHECK_TTFT(decide_prefill_now(st), "duty exempts completion step");

    st.srtf_enabled = false;
    CHECK_TTFT(!decide_prefill_now(st), "kill-switch duty keeps legacy deferral");
    st.srtf_enabled = true;

    st.prefill_idle_steps = 15;
    CHECK_TTFT(decide_prefill_now(st), "duty burst length reached");
    st.prefill_idle_steps = 0;
    st.prefill_idle_us = 1000000;
    CHECK_TTFT(decide_prefill_now(st), "duty time bound reached");
    st.prefill_idle_us = 0;
    st.prefill_duty = 1;
    CHECK_TTFT(decide_prefill_now(st), "duty disabled");
    st.prefill_duty = 16;
    st.batch_size = 0;
    CHECK_TTFT(decide_prefill_now(st), "no decode work prefills immediately");
    st.batch_size = 2;
    st.prefill_step_us = 0;
    st.completion_ready = false;
    CHECK_TTFT(!decide_prefill_now(st), "step_us 0 still defers");
    st.completion_ready = true;
    CHECK_TTFT(decide_prefill_now(st), "step_us 0 completion exempt");
}

void test_readiness_and_window() {
    std::vector<slot_req> reqs = {
        { 2048, 1, 0, false },
        { 100,  2, 1, true },
    };
    CHECK_TTFT(any_completion_ready(reqs, 2048), "completion ready at exact remaining");
    CHECK_TTFT(!any_completion_ready(reqs, 2047), "completion not ready below remaining");
    CHECK_TTFT(!any_completion_ready(reqs, 0), "completion not ready with zero window");
    std::vector<slot_req> pre = { { 10, 1, 0, true } };
    CHECK_TTFT(!any_completion_ready(pre, 10), "preempted is not completion ready");

    CHECK_TTFT(prefill_step_prompt_budget(4096, 4096, -1, false, 0) == 4096, "window uncontented");
    CHECK_TTFT(prefill_step_prompt_budget(4096, 4096, -1, true, 2) == 4094, "window decode rows");
    CHECK_TTFT(prefill_step_prompt_budget(4096, 4096, 512, true, 100) == 412, "window chunk cap");
    CHECK_TTFT(prefill_step_prompt_budget(4096, 4096, 0, true, 100) == 3996, "window chunk off");
    CHECK_TTFT(prefill_step_prompt_budget(4096, 2048, -1, true, 0) == 2048, "window ubatch cap");
    CHECK_TTFT(prefill_step_prompt_budget(100, 100, 0, true, 200) == 0, "window clamps to zero");

    // KV-full stop / actual room cap: remaining > room cannot complete this step
    CHECK_TTFT(cap_prompt_budget_by_room(2047, 1, 101) == 100, "room cap from n_batch_fill");
    CHECK_TTFT(cap_prompt_budget_by_room(2047, 1, 1) == 0, "no room left");
    CHECK_TTFT(prompt_step_budget(4096, 4096, -1, true, 1, 101) == 100, "prompt_step_budget room cap");
    CHECK_TTFT(!any_completion_ready({ { 150, 1, 0, false } },
                prompt_step_budget(2048, 2048, -1, true, 1, 101)),
               "shrunk KV room cannot complete 150-token prompt");
    CHECK_TTFT(prompt_fill_this_step(true, 4), "cont_batching on fills with decode rows");
    CHECK_TTFT(!prompt_fill_this_step(false, 4), "cont_batching off with decode rows skips fill");
    CHECK_TTFT(prompt_fill_this_step(false, 0), "cont_batching off empty batch still fills");

    // Batch compatibility (same rule as server_slot::can_batch_with)
    CHECK_TTFT(batchable(false, false, false, false, 0, 0, 0, 0, true), "identical slots batch");
    CHECK_TTFT(!batchable(false, false, false, false, 0, 0, 0, 0, false), "different LoRA cannot batch");
    CHECK_TTFT(!batchable(false, false, false, false, 0, 1, 0, 0, true), "different task type cannot batch");
    CHECK_TTFT(!batchable(false, false, false, false, 0, 0, 0, 1, true), "different input mode cannot batch");
    CHECK_TTFT(!batchable(true, false, false, false, 0, 0, 0, 0, true), "span cannot batch");
    CHECK_TTFT(!batchable(false, true, false, false, 0, 0, 0, 0, true), "no_batching cannot batch");

    // wait counter: actual filled tokens only, with the window/4 progress quantum
    CHECK_TTFT(next_wait_steps(3, 0, false, 1024) == 4, "0 filled increments wait");
    CHECK_TTFT(next_wait_steps(3, 1, false, 1024) == 4, "1-token drip below quantum increments");
    CHECK_TTFT(next_wait_steps(3, 255, false, 1024) == 4, "below window/4 increments");
    CHECK_TTFT(next_wait_steps(3, 256, false, 1024) == 0, "window/4 actual fill resets wait");
    CHECK_TTFT(next_wait_steps(3, 0, true, 1024) == 0, "completed prompt resets wait");
}

void test_tail_unit() {
    ckpt_tail_input in;
    in.srtf_enabled = true;
    in.completes_this_step = true;
    in.do_checkpoint = true;
    in.has_mtmd = false;
    in.task_tokens = 2048;
    in.prompt_tokens = 2044;
    in.n_prompt_start = 0;
    in.n_batch = 4096;
    in.n_ubatch = 4096;
    in.ckpt_short_tail = 0;
    in.skip_tail_on_completion = false;
    CHECK_TTFT(should_break_checkpoint_tail(in), "default keeps 4-tok near-tail checkpoint");

    in.skip_tail_on_completion = true;
    CHECK_TTFT(!should_break_checkpoint_tail(in), "opt-in SKIP_TAIL=1 skips completion tail");

    in.completes_this_step = false;
    CHECK_TTFT(should_break_checkpoint_tail(in), "non-completion step keeps 4-tok tail");

    in.completes_this_step = true;
    in.srtf_enabled = false;
    CHECK_TTFT(should_break_checkpoint_tail(in), "kill-switch SKIP_TAIL keeps 4-tok tail");

    in.srtf_enabled = true;
    in.skip_tail_on_completion = false;
    in.prompt_tokens = 2045;
    CHECK_TTFT(!should_break_checkpoint_tail(in), "no break away from checkpoint offset");

    in.prompt_tokens = 2044;
    in.do_checkpoint = false;
    CHECK_TTFT(!should_break_checkpoint_tail(in), "no checkpoint requested");
    in.do_checkpoint = true;

    in.completes_this_step = false;
    in.has_mtmd = true;
    CHECK_TTFT(should_break_checkpoint_tail(in), "mtmd tail break preserved");
    in.has_mtmd = false;

    in.n_prompt_start = 2040;
    in.ckpt_short_tail = 16;
    CHECK_TTFT(!should_break_checkpoint_tail(in), "ckpt_short_tail threshold preserved");
    in.n_prompt_start = 0;
    in.ckpt_short_tail = 0;

    // 4 + n_ubatch mid-prompt checkpoint offset (long prompt)
    in.task_tokens = 8192;
    in.prompt_tokens = 4092;
    in.n_batch = 8192;
    in.completes_this_step = false;
    CHECK_TTFT(should_break_checkpoint_tail(in), "4+n_ubatch mid-prompt break preserved");
    in.completes_this_step = true;
    CHECK_TTFT(should_break_checkpoint_tail(in), "default keeps 4+n_ubatch tail on completion step");
    in.skip_tail_on_completion = true;
    CHECK_TTFT(!should_break_checkpoint_tail(in), "SKIP_TAIL=1 skips 4+n_ubatch tail on completion step");
    in.skip_tail_on_completion = false;

    CHECK_TTFT(prompt_completes_in_step(2048, 2048, 4096), "completes at exact budget/room");
    CHECK_TTFT(!prompt_completes_in_step(2048, 2047, 4096), "budget too small");
    CHECK_TTFT(!prompt_completes_in_step(2048, 2048, 2047), "room too small");
    CHECK_TTFT(!prompt_completes_in_step(0, 10, 10), "empty prompt not a completion");
}

replay_opts make_m4b_opts(bool recurrent, falsify_mode mode) {
    replay_opts o;
    o.cfg.n_batch = 4096;
    o.cfg.n_ubatch = 4096;
    o.cfg.prefill_chunk = -1;
    o.cfg.prefill_duty = 16;
    o.cfg.fair = true;
    o.cfg.skew = 1;
    o.cfg.short_first = true;
    o.cfg.recurrent = recurrent;
    o.cfg.srtf = true;
    o.cfg.starve_limit = k_default_starve_limit;
    o.cfg.do_checkpoint = true;
    o.cfg.ckpt_short_tail = 0;
    o.cfg.skip_tail_on_completion = false;
    o.cfg.cont_batching = true;
    o.cfg.kv_free_step = -1;
    o.cfg.prefill_duty = 16;
    if (mode == FALSIFY_WATERFILL) {
        o.force_waterfill = true;
    } else if (mode == FALSIFY_NO_DUTY_EXEMPT) {
        o.force_no_duty = true;
    } else if (mode == FALSIFY_TAIL_CUT) {
        o.cfg.skip_tail_on_completion = true;
        o.force_tail_cut = true;
    } else if (mode == FALSIFY_KILLSWITCH_LEAK) {
        o.cfg.srtf = false;
        o.force_helper_srtf = true;
        o.cfg.skip_tail_on_completion = true;
    }
    return o;
}

std::vector<sim_slot> m4b_slots() {
    std::vector<sim_slot> slots(4);
    for (int i = 0; i < 4; ++i) {
        slots[(size_t) i].id = i;
        slots[(size_t) i].task_tokens = 2048;
        slots[(size_t) i].prompt_tokens = 0;
        slots[(size_t) i].order = i + 1;
    }
    return slots;
}

void test_m4b_replay(bool recurrent, falsify_mode mode) {
    const replay_opts opts = make_m4b_opts(recurrent, mode);
    const replay_result r = run_replay(m4b_slots(), opts, 400);
    const char * tag = recurrent ? "m4b recurrent" : "m4b dense";

    if (mode == FALSIFY_KILLSWITCH_LEAK) {
        // Legacy budget with leaked SRTF exemptions must not match the clean kill-switch schedule.
        // (The clean kill-switch expectations are asserted in test_killswitch_fallback().)
        if (recurrent) {
            CHECK_TTFT(r.steps.size() >= 1 && r.steps[0].added.size() == 4 && r.steps[0].added[0] == 2048,
                       "killswitch leak detected (recurrent tail must cut at 2044)");
            CHECK_TTFT(!(r.completion_step.size() == 4 && r.completion_step[0] == 1 && r.completion_step[1] == 1),
                       "killswitch leak must not complete prompts on step 1");
        } else {
            CHECK_TTFT(r.steps.size() >= 2 && r.steps[1].completed.empty(),
                       "killswitch leak must not complete prompts on legacy step 2");
        }
        return;
    }

    // Default (-ctxcp > 0, SKIP_TAIL unset): the r735 near-tail 4-token checkpoint split is
    // retained even on a prompt's completion step, so prompts complete in 4 steps.
    CHECK_TTFT(r.all_done, "m4b all prompts complete");
    CHECK_TTFT(r.steps.size() == 4, "m4b default checkpoint-retained finishes in 4 steps");
    if (r.steps.size() != 4) {
        std::fprintf(stderr, "%s: got %zu steps\n", tag, r.steps.size());
        return;
    }

    // Step 1: budgets give 2048 to slots 0/1, but the 4-token tail cuts both at 2044
    CHECK_TTFT(r.steps[0].prefill_now, "m4b step1 prefill_now");
    CHECK_TTFT(r.steps[0].decode_rows == 0, "m4b step1 no decode rows");
    check_vec("m4b step1 budgets", r.steps[0].budget, { 2048, 2048, 0, 0 });
    check_vec("m4b step1 added", r.steps[0].added, { 2044, 2044, 0, 0 });
    CHECK_TTFT(r.steps[0].completed.empty(), "m4b step1 tail checkpoint retained");

    // Step 2: 4 tokens complete slots 0/1; dense keeps the partial 2040 for slot 3,
    // while the recurrent whole-ubatch rule gives slot 2 the whole 2048 ubatch (tail cuts
    // at 2044) and leaves slot 3's sub-ubatch leftover at 0
    CHECK_TTFT(r.steps[1].prefill_now, "m4b step2 prefill_now");
    check_vec("m4b step2 budgets", r.steps[1].budget,
              recurrent ? std::vector<int32_t>{ 4, 4, 2048, 0 } : std::vector<int32_t>{ 4, 4, 2048, 2040 });
    check_vec("m4b step2 added", r.steps[1].added,
              recurrent ? std::vector<int32_t>{ 4, 4, 2044, 0 } : std::vector<int32_t>{ 4, 4, 2044, 2040 });
    check_vec("m4b step2 completed", r.steps[1].completed, { 0, 1 });

    // Step 3: duty would defer, completion exemption forces prefill; slot 2 completes,
    // slot 3 gets the remaining dense 8 tokens or a full recurrent ubatch (tail cuts at 2044)
    CHECK_TTFT(r.steps[2].prefill_now, "m4b step3 completion exempts duty");
    CHECK_TTFT(r.steps[2].duty_would_defer, "m4b step3 legacy duty would defer");
    CHECK_TTFT(r.steps[2].completion_ready, "m4b step3 completion_ready");
    CHECK_TTFT(r.steps[2].decode_rows == 2, "m4b step3 2 decode rows");
    check_vec("m4b step3 budgets", r.steps[2].budget,
              recurrent ? std::vector<int32_t>{ 0, 0, 4, 2048 } : std::vector<int32_t>{ 0, 0, 4, 8 });
    check_vec("m4b step3 added", r.steps[2].added,
              recurrent ? std::vector<int32_t>{ 0, 0, 4, 2044 } : std::vector<int32_t>{ 0, 0, 4, 4 });
    check_vec("m4b step3 completed", r.steps[2].completed, { 2 });

    // Step 4: final 4 tokens complete slot 3 with duty exemption
    CHECK_TTFT(r.steps[3].prefill_now, "m4b step4 completion exempts duty");
    CHECK_TTFT(r.steps[3].duty_would_defer, "m4b step4 legacy duty would defer");
    CHECK_TTFT(r.steps[3].completion_ready, "m4b step4 completion_ready");
    CHECK_TTFT(r.steps[3].decode_rows == 3, "m4b step4 3 decode rows");
    check_vec("m4b step4 budgets", r.steps[3].budget, { 0, 0, 0, 4 });
    check_vec("m4b step4 added", r.steps[3].added, { 0, 0, 0, 4 });
    check_vec("m4b step4 completed", r.steps[3].completed, { 3 });

    check_vec("m4b completion steps", r.completion_step, { 2, 2, 3, 4 });
}

void test_m4b_skip_tail(bool recurrent, bool ctxcp0, falsify_mode mode) {
    replay_opts opts = make_m4b_opts(recurrent, mode);
    if (ctxcp0) {
        opts.cfg.do_checkpoint = false; // -ctxcp 0: no checkpoint tail exists
    } else {
        opts.cfg.skip_tail_on_completion = true; // opt-in SKIP_TAIL=1
    }
    const replay_result r = run_replay(m4b_slots(), opts, 400);
    const char * tag = ctxcp0 ? "m4b skip-tail (-ctxcp 0)" : "m4b skip-tail (SKIP_TAIL=1)";

    CHECK_TTFT(r.all_done, "m4b skip-tail all complete");
    CHECK_TTFT(r.steps.size() == 3, "m4b skip-tail finishes in 3 steps");
    if (r.steps.size() != 3) {
        std::fprintf(stderr, "%s: got %zu steps\n", tag, r.steps.size());
        return;
    }

    CHECK_TTFT(r.steps[0].prefill_now, "m4b skip-tail step1 prefill_now");
    check_vec("m4b skip-tail step1 budgets", r.steps[0].budget, { 2048, 2048, 0, 0 });
    check_vec("m4b skip-tail step1 added", r.steps[0].added, { 2048, 2048, 0, 0 });
    check_vec("m4b skip-tail step1 completed", r.steps[0].completed, { 0, 1 });

    CHECK_TTFT(r.steps[1].prefill_now, "m4b skip-tail step2 completion exempts duty");
    check_vec("m4b skip-tail step2 budgets", r.steps[1].budget, { 0, 0, 2048, 2046 });
    if (ctxcp0) {
        check_vec("m4b skip-tail (-ctxcp 0) step2 added", r.steps[1].added, { 0, 0, 2048, 2046 });
    } else {
        check_vec("m4b skip-tail (SKIP_TAIL=1) step2 added", r.steps[1].added, { 0, 0, 2048, 2044 });
    }
    check_vec("m4b skip-tail step2 completed", r.steps[1].completed, { 2 });

    CHECK_TTFT(r.steps[2].prefill_now, "m4b skip-tail step3 completion exempts duty");
    if (ctxcp0) {
        check_vec("m4b skip-tail (-ctxcp 0) step3 budgets", r.steps[2].budget, { 0, 0, 0, 2 });
        check_vec("m4b skip-tail (-ctxcp 0) step3 added", r.steps[2].added, { 0, 0, 0, 2 });
    } else {
        check_vec("m4b skip-tail (SKIP_TAIL=1) step3 budgets", r.steps[2].budget, { 0, 0, 0, 4 });
        check_vec("m4b skip-tail (SKIP_TAIL=1) step3 added", r.steps[2].added, { 0, 0, 0, 4 });
    }
    check_vec("m4b skip-tail step3 completed", r.steps[2].completed, { 3 });

    check_vec("m4b skip-tail completion steps", r.completion_step, { 1, 1, 2, 3 });
}

void test_killswitch_fallback() {
    // plan_prompt_budget with srtf disabled -> applied=false (legacy path untouched)
    {
        std::vector<slot_req> reqs = { { 2048, 1, 0, false }, { 2048, 2, 1, false } };
        config cfg;
        cfg.srtf_enabled = false;
        const plan_result p = plan_prompt_budget(reqs, 2048, cfg, std::vector<int32_t>(2, 0));
        CHECK_TTFT(!p.applied, "kill-switch returns applied=false");
        check_vec("kill-switch zero budgets", p.budget, { 0, 0 });
    }

    // Non-recurrent r735 baseline: water-fill [1024 x4], tail cuts [1020 x4], tail [4 x4]
    {
        replay_opts o = make_m4b_opts(false, FALSIFY_NONE);
        o.cfg.srtf = false;
        const replay_result r = run_replay(m4b_slots(), o, 100);
        CHECK_TTFT(r.all_done, "legacy dense all complete");
        CHECK_TTFT(r.steps.size() == 3, "legacy dense 3 steps");
        if (r.steps.size() == 3) {
            check_vec("legacy dense step1 budgets", r.steps[0].budget, { 1024, 1024, 1024, 1024 });
            check_vec("legacy dense step1 added", r.steps[0].added, { 1024, 1024, 1024, 1024 });
            CHECK_TTFT(r.steps[0].completed.empty(), "legacy dense no completion step1");
            check_vec("legacy dense step2 added", r.steps[1].added, { 1020, 1020, 1020, 1020 });
            CHECK_TTFT(r.steps[1].completed.empty(), "legacy dense no completion step2");
            check_vec("legacy dense step3 added", r.steps[2].added, { 4, 4, 4, 4 });
            check_vec("legacy dense step3 completed", r.steps[2].completed, { 0, 1, 2, 3 });
        }
        check_vec("legacy dense completion steps", r.completion_step, { 3, 3, 3, 3 });
    }

    // SRTF=0 kill-switch wins over LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL=1: the legacy
    // 4-token tail break stays exactly as r735.
    {
        replay_opts o = make_m4b_opts(false, FALSIFY_NONE);
        o.cfg.srtf = false;
        o.cfg.skip_tail_on_completion = true;
        const replay_result r = run_replay(m4b_slots(), o, 100);
        CHECK_TTFT(r.steps.size() == 3, "kill-switch + SKIP_TAIL legacy dense 3 steps");
        if (r.steps.size() == 3) {
            check_vec("kill-switch + SKIP_TAIL step2 tail", r.steps[1].added, { 1020, 1020, 1020, 1020 });
            CHECK_TTFT(r.steps[1].completed.empty(), "kill-switch + SKIP_TAIL tail still cuts step2");
        }
    }

    // Recurrent r735 baseline: short_first gives [2048,2048,0,0] but the 4-token tail cuts
    // both prompts at 2044, and the duty burst defers the remaining prompts.
    {
        replay_opts o = make_m4b_opts(true, FALSIFY_NONE);
        o.cfg.srtf = false;
        const replay_result r = run_replay(m4b_slots(), o, 400);
        CHECK_TTFT(r.all_done, "legacy recurrent all complete");
        CHECK_TTFT(!r.steps.empty() && r.steps.size() > 3, "legacy recurrent > 3 steps");
        if (!r.steps.empty()) {
            check_vec("legacy recurrent step1 budgets", r.steps[0].budget, { 2048, 2048, 0, 0 });
            check_vec("legacy recurrent step1 added", r.steps[0].added, { 2044, 2044, 0, 0 });
            CHECK_TTFT(r.steps[0].completed.empty(), "legacy recurrent tail cuts step1 completion");
        }
        CHECK_TTFT(r.completion_step.size() == 4 && r.completion_step[0] == 2 && r.completion_step[1] == 2,
                   "legacy recurrent slots 0/1 complete step2");
        CHECK_TTFT(r.completion_step.size() == 4 && r.completion_step[2] > r.completion_step[1],
                   "legacy recurrent slot2 delayed by duty burst");
        CHECK_TTFT(r.completion_step.size() == 4 && r.completion_step[3] > r.completion_step[2],
                   "legacy recurrent slot3 delayed by duty burst");
    }
}

void test_starvation(falsify_mode mode) {
    // Zero-take starvation: a fresh 1024-token short prompt eats the whole 1024 window
    // every step; the 4096-token long prompt must be forced ahead after starve_limit steps.
    {
        int64_t long_rem = 4096;
        int32_t long_skipped = 0;
        int first_full_step = -1;
        config cfg;
        cfg.srtf_enabled = true;
        cfg.starve_limit = mode == FALSIFY_NO_STARVATION ? 1000000 : k_default_starve_limit;
        const int32_t starve_limit = cfg.starve_limit;
        for (int step = 1; step <= 24; ++step) {
            std::vector<slot_req> reqs = {
                { long_rem, 1, 0, false },
                { 1024,     2, 1, false },
            };
            const plan_result p = plan_prompt_budget(reqs, 1024, cfg, { long_skipped, 0 });
            const int32_t take_long = p.budget[0];
            if (take_long >= 1024 && first_full_step < 0) {
                first_full_step = step;
            }
            long_rem -= take_long;
            long_skipped = next_wait_steps(long_skipped, take_long, long_rem <= 0, 1024);
            if (long_rem <= 0) {
                break;
            }
        }
        CHECK_TTFT(first_full_step > 0 && first_full_step <= (int) starve_limit + 1,
                   "zero-take starvation: long prompt forced within starve_limit+1 steps");
    }

    // 1-token drip: a fresh 1023-token short prompt leaves 1 token to the long prompt.
    // Without the progress quantum that tiny take would reset the wait counter forever.
    {
        int64_t long_rem = 4096;
        int32_t long_skipped = 0;
        int first_full_step = -1;
        config cfg;
        cfg.srtf_enabled = true;
        cfg.starve_limit = k_default_starve_limit;
        for (int step = 1; step <= 24; ++step) {
            std::vector<slot_req> reqs = {
                { long_rem, 1, 0, false },
                { 1023,     2, 1, false },
            };
            const plan_result p = plan_prompt_budget(reqs, 1024, cfg, { long_skipped, 0 });
            const int32_t take_long = p.budget[0];
            if (take_long >= 1024 && first_full_step < 0) {
                first_full_step = step;
            }
            long_rem -= take_long;
            if (mode == FALSIFY_DRIP_STARVATION && take_long > 0) {
                long_skipped = 0; // buggy old rule: any take resets the wait counter
            } else {
                long_skipped = next_wait_steps(long_skipped, take_long, long_rem <= 0, 1024);
            }
            if (long_rem <= 0) {
                break;
            }
        }
        CHECK_TTFT(first_full_step > 0 && first_full_step <= k_default_starve_limit + 1,
                   "drip starvation: long prompt gets a full window within starve_limit+1 steps");
    }
}

// Old buggy planner ordering used only by the --falsify-ttft-starve-order negative
// control: the starved group is still ordered by shortest remaining (the P1 regression).
plan_result plan_old_starve_order(const std::vector<slot_req> & reqs, int32_t budget,
        const config & cfg, const std::vector<int32_t> & wait_steps) {
    plan_result out;
    const size_t n = reqs.size();
    out.budget.assign(n, 0);
    std::vector<int32_t> waits(n, 0);
    for (size_t i = 0; i < n; ++i) {
        waits[i] = i < wait_steps.size() ? wait_steps[i] : 0;
    }
    if (!cfg.srtf_enabled || cfg.paused) {
        return out;
    }
    out.applied = true;
    if (n == 0) {
        return out;
    }
    int32_t window = budget;
    if (window < (int32_t) n) {
        window = (int32_t) n;
    }
    if (window == (int32_t) n) {
        for (size_t i = 0; i < n; ++i) {
            out.budget[i] = reqs[i].remaining > 0 ? 1 : 0;
        }
        return out;
    }
    std::vector<size_t> order_idx(n);
    for (size_t i = 0; i < n; ++i) {
        order_idx[i] = i;
    }
    const int32_t starve_limit = cfg.starve_limit > 0 ? cfg.starve_limit : k_default_starve_limit;
    auto is_starved = [&](size_t i) {
        return waits[i] >= starve_limit;
    };
    std::stable_sort(order_idx.begin(), order_idx.end(), [&](size_t a, size_t b) {
        const bool wait_a = is_starved(a);
        const bool wait_b = is_starved(b);
        if (wait_a != wait_b) {
            return wait_a;
        }
        if (reqs[a].remaining != reqs[b].remaining) {
            return reqs[a].remaining < reqs[b].remaining;
        }
        if (reqs[a].order != reqs[b].order) {
            return reqs[a].order < reqs[b].order;
        }
        return a < b;
    });
    int32_t budget_left = window;
    for (const size_t i : order_idx) {
        int32_t take = 0;
        const int64_t rem = reqs[i].remaining;
        if (rem > 0 && budget_left > 0) {
            if (rem <= (int64_t) budget_left) {
                take = (int32_t) rem;
            } else {
                take = budget_left;
                if (cfg.recurrent && cfg.n_ubatch > 0 && budget_left >= cfg.n_ubatch) {
                    take = (budget_left / cfg.n_ubatch) * cfg.n_ubatch;
                    if (take <= 0) {
                        take = budget_left;
                    }
                }
            }
        }
        out.budget[i] = take;
        budget_left -= take;
        if (rem > 0 && (int64_t) take >= rem && !reqs[i].preempted) {
            out.completion_slots.push_back(reqs[i].slot_id);
            out.any_completion = true;
        }
    }
    return out;
}

void test_rotating_starvation(falsify_mode mode) {
    // P1 regression replay: 1 long prompt + starve_limit+1 = 5 rotating short prompts,
    // window W = 1024, no decode, -ctxcp 0.  Each completed short is replaced by a fresh
    // same-length task.  Actual fill per step is recorded (not just the plan).
    const int32_t W = 1024;
    const int32_t starve_limit = k_default_starve_limit;
    const int n_shorts = starve_limit + 1;
    const int nslots = 1 + n_shorts;

    struct rslot {
        int64_t task   = 0;
        int64_t prompt = 0;
        int64_t order  = 0;
    };
    std::vector<rslot> slots((size_t) nslots);
    slots[0] = { 8192, 0, 1 };
    int64_t next_order = 2;
    for (int i = 1; i < nslots; ++i) {
        slots[(size_t) i] = { W, 0, next_order++ };
    }

    std::vector<int32_t> waits((size_t) nslots, 0);
    std::vector<int32_t> long_added_per_step;
    int first_long_progress_step = -1;
    int64_t total_long_added = 0;
    bool long_done = false;

    config cfg;
    cfg.srtf_enabled = true;
    cfg.starve_limit = starve_limit;

    for (int step = 1; step <= 240; ++step) {
        std::vector<slot_req> reqs;
        std::vector<int> map;
        std::vector<int32_t> req_waits;
        for (int i = 0; i < nslots; ++i) {
            const int64_t rem = slots[(size_t) i].task - slots[(size_t) i].prompt;
            if (rem <= 0) {
                continue;
            }
            slot_req r;
            r.remaining = rem;
            r.order     = slots[(size_t) i].order;
            r.slot_id   = i;
            r.preempted = false;
            reqs.push_back(r);
            map.push_back(i);
            req_waits.push_back(waits[(size_t) i]);
        }
        const plan_result plan = (mode == FALSIFY_STARVE_ORDER)
            ? plan_old_starve_order(reqs, W, cfg, req_waits)
            : plan_prompt_budget(reqs, W, cfg, req_waits);

        // actual fill: dense, no checkpoint, one shared window; record actual tokens
        int32_t room = W;
        std::vector<int32_t> added(reqs.size(), 0);
        for (size_t j = 0; j < reqs.size(); ++j) {
            const int32_t take = std::min(plan.budget[j], room);
            added[j] = take;
            room -= take;
        }
        for (size_t j = 0; j < map.size(); ++j) {
            const int i = map[j];
            const int64_t rem_before = slots[(size_t) i].task - slots[(size_t) i].prompt;
            slots[(size_t) i].prompt += added[j];
            const bool completed = slots[(size_t) i].prompt >= slots[(size_t) i].task;
            waits[(size_t) i] = next_wait_steps(waits[(size_t) i], added[j], completed, W);
            if (i == 0) {
                long_added_per_step.push_back(added[j]);
                total_long_added += added[j];
                if (added[j] > 0 && first_long_progress_step < 0) {
                    first_long_progress_step = step;
                }
                if (completed) {
                    long_done = true;
                }
            } else if (completed) {
                slots[(size_t) i].task   = W;
                slots[(size_t) i].prompt = 0;
                slots[(size_t) i].order  = next_order++;
                waits[(size_t) i]        = 0;
            }
            (void) rem_before;
        }
        if (long_done) {
            break;
        }
    }

    CHECK_TTFT(first_long_progress_step > 0 && first_long_progress_step <= starve_limit + 2,
               "rotating short prompts: long prompt progresses within finite steps");
    CHECK_TTFT(long_added_per_step.size() >= 4, "rotating short prompts: multiple steps recorded");
    CHECK_TTFT(long_done, "rotating short prompts: long prompt completes (no starvation)");
    CHECK_TTFT(total_long_added == 8192, "rotating short prompts: long prompt receives its full actual fill");
}

void test_p2_batch_eligibility(falsify_mode mode) {
    // 1) LoRA mismatch: the decoder (LoRA A) anchors the batch; the short prompt (LoRA B)
    //    cannot batch with it, and the compatible long prompt (LoRA A) does not fit this
    //    step, so the step is NOT completion-ready and duty must not exempt it.
    {
        replay_opts o;
        o.cfg.n_batch = 1024;
        o.cfg.n_ubatch = 1024;
        o.cfg.prefill_chunk = -1;
        o.cfg.prefill_duty = 16;
        o.cfg.cont_batching = true;
        o.cfg.kv_free_step = -1;
        o.cfg.do_checkpoint = false;
        if (mode == FALSIFY_IGNORED_BATCH_COMPAT) {
            o.force_ignore_batch_compat = true;
        }
        std::vector<sim_slot> slots(3);
        slots[0].id = 0;
        slots[0].generating = true;
        slots[0].done = true;
        slots[0].completion_step = 1;
        slots[0].lora = 1;
        slots[0].task_type = 1;
        slots[0].order = 1;

        slots[1].id = 1;
        slots[1].task_tokens = 1023; // fits the 1023-token window after the decode row
        slots[1].prompt_tokens = 0;
        slots[1].order = 2;
        slots[1].lora = 2;          // incompatible LoRA B
        slots[1].task_type = 1;

        slots[2].id = 2;
        slots[2].task_tokens = 4096; // compatible LoRA A long prompt, does not fit this step
        slots[2].prompt_tokens = 0;
        slots[2].order = 3;
        slots[2].lora = 1;
        slots[2].task_type = 1;

        const replay_result r = run_replay(slots, o, 18);
        CHECK_TTFT(r.steps.size() >= 16, "lora mismatch: replay length");
        if (!r.steps.empty()) {
            CHECK_TTFT(!r.steps[0].completion_ready, "lora mismatch: incompatible short not completion-ready");
            CHECK_TTFT(!r.steps[0].prefill_now, "lora mismatch: duty not exempted by incompatible prompt");
            CHECK_TTFT(r.steps[0].duty_would_defer, "lora mismatch: legacy duty would defer");
            check_vec("lora mismatch: step1 budgets", r.steps[0].budget, { 0, 0, 0 });
            check_vec("lora mismatch: step1 added", r.steps[0].added, { 0, 0, 0 });
            CHECK_TTFT(r.steps[0].waits.size() == 3 && r.steps[0].waits[1] == 1 && r.steps[0].waits[2] == 1,
                       "lora mismatch: waits increment on 0 actual fill");
        }
        int32_t lora_b_total = 0;
        int32_t lora_a_total = 0;
        for (const auto & st : r.steps) {
            lora_b_total += st.added[1];
            lora_a_total += st.added[2];
        }
        CHECK_TTFT(lora_b_total == 0, "lora mismatch: incompatible prompt never fills");
        CHECK_TTFT(lora_a_total > 0, "lora mismatch: compatible long prompt progresses");
    }

    // 2) cont_batching off with decode rows: the fill loop does not run prompt fills, so no
    //    prompt candidate exists and duty must not exempt the step.
    {
        replay_opts o;
        o.cfg.n_batch = 2048;
        o.cfg.n_ubatch = 2048;
        o.cfg.prefill_chunk = -1;
        o.cfg.prefill_duty = 16;
        o.cfg.cont_batching = false;
        o.cfg.kv_free_step = -1;
        o.cfg.do_checkpoint = false;
        if (mode == FALSIFY_IGNORED_CONT_BATCHING) {
            o.force_ignore_cont_batching = true;
        }
        std::vector<sim_slot> slots(2);
        slots[0].id = 0;
        slots[0].generating = true;
        slots[0].done = true;
        slots[0].completion_step = 1;
        slots[0].order = 1;
        slots[1].id = 1;
        slots[1].task_tokens = 100;
        slots[1].prompt_tokens = 0;
        slots[1].order = 2;

        const replay_result r = run_replay(slots, o, 3);
        CHECK_TTFT(!r.steps.empty(), "cont_batching off: replay step");
        if (!r.steps.empty()) {
            CHECK_TTFT(!r.steps[0].completion_ready, "cont_batching off: no completion-ready prompt");
            CHECK_TTFT(!r.steps[0].prefill_now, "cont_batching off: duty not exempted");
            check_vec("cont_batching off: step1 budgets", r.steps[0].budget, { 0, 0 });
            check_vec("cont_batching off: step1 added", r.steps[0].added, { 0, 0 });
            CHECK_TTFT(r.steps[0].waits.size() == 2 && r.steps[0].waits[1] == 1,
                       "cont_batching off: wait increments on 0 actual fill");
        }
    }

    // 3) KV shrink (LLAMA_SERVER_KV_FULL_STOP): n_batch_fill leaves only 100 tokens of
    //    room; the 150-token prompt fits the old window but not the real room.
    {
        replay_opts o;
        o.cfg.n_batch = 2048;
        o.cfg.n_ubatch = 2048;
        o.cfg.prefill_chunk = -1;
        o.cfg.prefill_duty = 16;
        o.cfg.cont_batching = true;
        o.cfg.kv_free_step = 100;
        o.cfg.do_checkpoint = false;
        if (mode == FALSIFY_IGNORED_KV_ROOM) {
            o.force_ignore_kv_room = true;
        }
        std::vector<sim_slot> slots(2);
        slots[0].id = 0;
        slots[0].generating = true;
        slots[0].done = true;
        slots[0].completion_step = 1;
        slots[0].order = 1;
        slots[1].id = 1;
        slots[1].task_tokens = 150;
        slots[1].prompt_tokens = 0;
        slots[1].order = 2;

        const replay_result r = run_replay(slots, o, 3);
        CHECK_TTFT(!r.steps.empty(), "kv shrink: replay step");
        if (!r.steps.empty()) {
            CHECK_TTFT(!r.steps[0].completion_ready, "kv shrink: 150-token prompt not completion-ready in 100 room");
            CHECK_TTFT(!r.steps[0].prefill_now, "kv shrink: duty not exempted by oversized prompt");
            check_vec("kv shrink: step1 budgets", r.steps[0].budget, { 0, 0 });
            check_vec("kv shrink: step1 added", r.steps[0].added, { 0, 0 });
            CHECK_TTFT(r.steps[0].waits.size() == 2 && r.steps[0].waits[1] == 1,
                       "kv shrink: wait increments on 0 actual fill");
        }
    }
}

void test_p2_actual_fill_wait(falsify_mode mode) {
    // Planned-but-zero actual fill: kv_free_step=0 leaves no room after the decode row, so
    // the SRTF floor still plans 1 token, the fill loop adds 0, and the wait counter must
    // increment (a planned-budget reset would wrongly clear it).
    replay_opts o;
    o.cfg.n_batch = 1024;
    o.cfg.n_ubatch = 1024;
    o.cfg.prefill_chunk = -1;
    o.cfg.prefill_duty = 1; // no duty deferral: prefill_now true
    o.cfg.cont_batching = true;
    o.cfg.kv_free_step = 0;
    o.cfg.do_checkpoint = false;
    if (mode == FALSIFY_PLANNED_WAIT_RESET) {
        o.force_planned_wait_update = true;
    }
    std::vector<sim_slot> slots(2);
    slots[0].id = 0;
    slots[0].generating = true;
    slots[0].done = true;
    slots[0].completion_step = 1;
    slots[0].order = 1;
    slots[1].id = 1;
    slots[1].task_tokens = 100;
    slots[1].prompt_tokens = 0;
    slots[1].order = 2;

    const replay_result r = run_replay(slots, o, 1);
    CHECK_TTFT(!r.steps.empty(), "actual-fill wait: replay step");
    if (!r.steps.empty()) {
        CHECK_TTFT(r.steps[0].prefill_now, "actual-fill wait: prefill step");
        CHECK_TTFT(r.steps[0].budget.size() == 2 && r.steps[0].budget[1] > 0,
                   "actual-fill wait: planner floor gives a planned token");
        CHECK_TTFT(r.steps[0].added.size() == 2 && r.steps[0].added[1] == 0,
                   "actual-fill wait: no room means 0 actual tokens");
        CHECK_TTFT(r.steps[0].waits.size() == 2 && r.steps[0].waits[1] == 1,
                   "actual-fill wait: planned-but-0-actual slot increments wait");
    }
}

void test_p2_tail_duty_exemption(falsify_mode mode) {
    // A decode row is present, duty is active (idle_steps 0, time bound not yet reached),
    // the prompt window fits the whole 8-token prompt (n_batch = n_ubatch = 64, the one
    // decode row leaves 63), and the default near-tail checkpoint break is on (-ctxcp > 0,
    // SKIP_TAIL unset, CKPT_SHORT_TAIL = 0).  A full-budget fill of an 8-token prompt is
    // cut at 4 tokens left, so the step cannot reach DONE_PROMPT and must not receive the
    // completion duty exemption.
    replay_opts base;
    base.cfg.n_batch = 64;
    base.cfg.n_ubatch = 64;
    base.cfg.prefill_chunk = -1;
    base.cfg.prefill_duty = 16;
    base.cfg.fair = true;
    base.cfg.short_first = true;
    base.cfg.srtf = true;
    base.cfg.starve_limit = k_default_starve_limit;
    base.cfg.cont_batching = true;
    base.cfg.kv_free_step = -1;
    base.cfg.do_checkpoint = true;
    base.cfg.ckpt_short_tail = 0;
    base.cfg.skip_tail_on_completion = false;
    if (mode == FALSIFY_IGNORED_TAIL_DUTY) {
        base.force_ignore_tail_duty = true;
    }

    auto make_slots = [](int64_t task_tokens, int64_t prompt_tokens) {
        std::vector<sim_slot> slots(2);
        slots[0].id = 0;
        slots[0].generating = true;
        slots[0].done = true;
        slots[0].completion_step = 1;
        slots[0].order = 1;
        slots[1].id = 1;
        slots[1].task_tokens = task_tokens;
        slots[1].prompt_tokens = prompt_tokens;
        slots[1].order = 2;
        return slots;
    };

    // 1) 8 tokens left, budget 63 fits them, but the default 4-token tail cuts the fill.
    {
        const replay_result r = run_replay(make_slots(8, 0), base, 1);
        CHECK_TTFT(!r.steps.empty(), "tail duty: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "tail duty: legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "tail duty: 8-token prompt cut at 4 is not completion-ready");
            CHECK_TTFT(!st.prefill_now, "tail duty: duty not exempted by tail-cut prompt");
            check_vec("tail duty: step1 budgets", st.budget, { 0, 0 });
            check_vec("tail duty: step1 added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "tail duty: wait increments on 0 actual fill");
        }
    }

    // 2) Already in the final <= 4-token tail step: the break no longer fires, so the
    //    completion exemption is granted and the prompt finishes this step.
    {
        const replay_result r = run_replay(make_slots(8, 4), base, 1);
        CHECK_TTFT(!r.steps.empty(), "tail duty final-4: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "tail duty final-4: legacy duty would defer");
            CHECK_TTFT(st.completion_ready, "tail duty final-4: completion-ready");
            CHECK_TTFT(st.prefill_now, "tail duty final-4: completion exempts duty");
            check_vec("tail duty final-4: budgets", st.budget, { 0, 4 });
            check_vec("tail duty final-4: added", st.added, { 0, 4 });
            check_vec("tail duty final-4: completed", st.completed, { 1 });
        }
    }

    // 3) -ctxcp 0 (do_checkpoint false): no tail break exists, 8 tokens finish this step.
    {
        replay_opts o = base;
        o.cfg.do_checkpoint = false;
        const replay_result r = run_replay(make_slots(8, 0), o, 1);
        CHECK_TTFT(!r.steps.empty(), "tail duty ctxcp0: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.completion_ready, "tail duty ctxcp0: completion-ready");
            CHECK_TTFT(st.prefill_now, "tail duty ctxcp0: completion exempts duty");
            check_vec("tail duty ctxcp0: budgets", st.budget, { 0, 8 });
            check_vec("tail duty ctxcp0: added", st.added, { 0, 8 });
            check_vec("tail duty ctxcp0: completed", st.completed, { 1 });
        }
    }

    // 4) SKIP_TAIL=1 (opt-in): the completion step skips the tail break, finishes this step.
    {
        replay_opts o = base;
        o.cfg.skip_tail_on_completion = true;
        const replay_result r = run_replay(make_slots(8, 0), o, 1);
        CHECK_TTFT(!r.steps.empty(), "tail duty skip-tail: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.completion_ready, "tail duty skip-tail: completion-ready");
            CHECK_TTFT(st.prefill_now, "tail duty skip-tail: completion exempts duty");
            check_vec("tail duty skip-tail: budgets", st.budget, { 0, 8 });
            check_vec("tail duty skip-tail: added", st.added, { 0, 8 });
            check_vec("tail duty skip-tail: completed", st.completed, { 1 });
        }
    }

    // 5) CKPT_SHORT_TAIL >= remaining: the short tail is exempt from the break.
    {
        replay_opts o = base;
        o.cfg.ckpt_short_tail = 8;
        const replay_result r = run_replay(make_slots(8, 0), o, 1);
        CHECK_TTFT(!r.steps.empty(), "tail duty short-tail: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.completion_ready, "tail duty short-tail: completion-ready");
            CHECK_TTFT(st.prefill_now, "tail duty short-tail: completion exempts duty");
            check_vec("tail duty short-tail: budgets", st.budget, { 0, 8 });
            check_vec("tail duty short-tail: added", st.added, { 0, 8 });
            check_vec("tail duty short-tail: completed", st.completed, { 1 });
        }
    }
}

void test_p2_prefix_optimism_duty(falsify_mode mode) {
    // Same duty setup, without checkpoints to isolate the cached-prefix path: a decode row
    // is present and the 63-token prompt window fits the optimistic remainder.  A STARTED
    // slot subtracts its common prefix optimistically, but the fill resolves the real
    // prefix (and may roll it back to an earlier checkpoint or to 0), so the step must not
    // be trusted to finish the prompt.
    replay_opts base;
    base.cfg.n_batch = 64;
    base.cfg.n_ubatch = 64;
    base.cfg.prefill_chunk = -1;
    base.cfg.prefill_duty = 16;
    base.cfg.fair = true;
    base.cfg.short_first = true;
    base.cfg.srtf = true;
    base.cfg.starve_limit = k_default_starve_limit;
    base.cfg.cont_batching = true;
    base.cfg.kv_free_step = -1;
    base.cfg.do_checkpoint = false;
    base.cfg.ckpt_short_tail = 0;
    base.cfg.skip_tail_on_completion = false;
    if (mode == FALSIFY_OPTIMISTIC_PREFIX_DUTY) {
        base.force_ignore_prefix_opt = true;
    }

    auto make_prefix_slots = [](int64_t task_tokens, int64_t prompt_tokens,
                                int64_t cached_prefix, int64_t reuse_past) {
        std::vector<sim_slot> slots(2);
        slots[0].id = 0;
        slots[0].generating = true;
        slots[0].done = true;
        slots[0].completion_step = 1;
        slots[0].order = 1;
        slots[1].id = 1;
        slots[1].task_tokens = task_tokens;
        slots[1].prompt_tokens = prompt_tokens;
        slots[1].cached_prefix = cached_prefix;
        slots[1].reuse_past = reuse_past;
        slots[1].order = 2;
        return slots;
    };

    // 1a) Optimistic prefix 8 of 16, but the fill rolls back to 0: the plan allocates only
    //     the optimistic 8 tokens, so the 16-token prompt cannot finish this step.
    {
        const replay_result r = run_replay(make_prefix_slots(16, 0, 8, 0), base, 1);
        CHECK_TTFT(!r.steps.empty(), "prefix rollback-0: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "prefix rollback-0: legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "prefix rollback-0: optimistic prefix not completion-ready");
            CHECK_TTFT(!st.prefill_now, "prefix rollback-0: duty not exempted by optimistic prefix");
            check_vec("prefix rollback-0: budgets", st.budget, { 0, 0 });
            check_vec("prefix rollback-0: added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "prefix rollback-0: wait increments on 0 actual fill");
        }
    }

    // 1b) Optimistic prefix 16 of 32, rolled back to an earlier checkpoint at 8: the
    //     optimistic 16-token allocation still leaves 8 tokens unprocessed.
    {
        const replay_result r = run_replay(make_prefix_slots(32, 0, 16, 8), base, 1);
        CHECK_TTFT(!r.steps.empty(), "prefix rollback-ckpt: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "prefix rollback-ckpt: legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "prefix rollback-ckpt: optimistic prefix not completion-ready");
            CHECK_TTFT(!st.prefill_now, "prefix rollback-ckpt: duty not exempted by optimistic prefix");
            check_vec("prefix rollback-ckpt: budgets", st.budget, { 0, 0 });
            check_vec("prefix rollback-ckpt: added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "prefix rollback-ckpt: wait increments on 0 actual fill");
        }
    }

    // 2) Fresh prompt with no optimistic prefix deduction (cached_prefix 0): the remaining
    //    count is exact, so the 8-token prompt gets the completion exemption.
    {
        const replay_result r = run_replay(make_prefix_slots(8, 0, 0, -1), base, 1);
        CHECK_TTFT(!r.steps.empty(), "prefix fresh: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "prefix fresh: legacy duty would defer");
            CHECK_TTFT(st.completion_ready, "prefix fresh: completion-ready");
            CHECK_TTFT(st.prefill_now, "prefix fresh: completion exempts duty");
            check_vec("prefix fresh: budgets", st.budget, { 0, 8 });
            check_vec("prefix fresh: added", st.added, { 0, 8 });
            check_vec("prefix fresh: completed", st.completed, { 1 });
        }
    }

    // 3) Continued prompt already past cache alignment (n_past = 8 > 0): the remaining
    //    count is exact, so the 8-token tail gets the completion exemption.
    {
        const replay_result r = run_replay(make_prefix_slots(16, 8, 0, -1), base, 1);
        CHECK_TTFT(!r.steps.empty(), "prefix continued: replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "prefix continued: legacy duty would defer");
            CHECK_TTFT(st.completion_ready, "prefix continued: completion-ready");
            CHECK_TTFT(st.prefill_now, "prefix continued: completion exempts duty");
            check_vec("prefix continued: budgets", st.budget, { 0, 8 });
            check_vec("prefix continued: added", st.added, { 0, 8 });
            check_vec("prefix continued: completed", st.completed, { 1 });
        }
    }
}

void test_p3_user_ckpt_unit() {
    user_ckpt_input in;
    in.do_checkpoint = true;
    in.task_tokens = 8;
    in.prompt_start = 4;
    in.user_starts = { 5 };
    in.last_user_pos = 5;
    CHECK_TTFT(user_message_ckpt_blocks_completion(in), "user ckpt: last user start blocks");

    in.last_user_pos = 2;
    in.has_checkpoints = false;
    CHECK_TTFT(user_message_ckpt_blocks_completion(in), "user ckpt: empty checkpoints block");

    in.has_checkpoints = true;
    in.last_checkpoint_tokens = 0;
    in.checkpoint_min_step = 8192;
    CHECK_TTFT(!user_message_ckpt_blocks_completion(in),
               "user ckpt: close non-last user start does not block");

    in.checkpoint_min_step = 2; // 5 > 0 + 2
    CHECK_TTFT(user_message_ckpt_blocks_completion(in),
               "user ckpt: spaced user start blocks");

    in.checkpoint_min_step = 8192;
    in.last_user_pos = 5;
    CHECK_TTFT(user_message_ckpt_blocks_completion(in),
               "user ckpt: last user pos blocks even close to checkpoint");

    in.last_user_pos = -1;
    in.has_checkpoints = false;
    in.user_starts = { 4 };
    CHECK_TTFT(!user_message_ckpt_blocks_completion(in),
               "user ckpt: start at prompt start not rechecked");
    in.user_starts = { 8 };
    CHECK_TTFT(!user_message_ckpt_blocks_completion(in),
               "user ckpt: start at task end breaks after completion");
    in.user_starts = { 9 };
    CHECK_TTFT(!user_message_ckpt_blocks_completion(in),
               "user ckpt: start past task end ignored");
    in.user_starts = { 5 };
    in.do_checkpoint = false;
    CHECK_TTFT(!user_message_ckpt_blocks_completion(in), "user ckpt: -ctxcp 0 disables break");
}

void test_p3_user_msg_ckpt_duty(falsify_mode mode) {
    // A decode row is present, duty is active, and the 63-token prompt window fits the
    // remaining tokens.  With checkpoints active, a user-message start inside the
    // remaining text breaks the fill at line 6532 before the prompt end, so the step
    // cannot complete even when remaining <= 4 or SKIP_TAIL=1; duty must not be exempted.
    replay_opts base;
    base.cfg.n_batch = 64;
    base.cfg.n_ubatch = 64;
    base.cfg.prefill_chunk = -1;
    base.cfg.prefill_duty = 16;
    base.cfg.fair = true;
    base.cfg.short_first = true;
    base.cfg.srtf = true;
    base.cfg.starve_limit = k_default_starve_limit;
    base.cfg.cont_batching = true;
    base.cfg.kv_free_step = -1;
    base.cfg.do_checkpoint = true;
    base.cfg.ckpt_short_tail = 0;
    base.cfg.skip_tail_on_completion = false;
    if (mode == FALSIFY_USER_MSG_CKPT_DUTY) {
        base.force_ignore_user_ckpt = true;
    }

    auto make_slots = [](int64_t task_tokens, int64_t prompt_tokens,
                         std::vector<int64_t> user_starts, int64_t last_user_pos,
                         std::vector<int64_t> checkpoints = {}) {
        std::vector<sim_slot> slots(2);
        slots[0].id = 0;
        slots[0].generating = true;
        slots[0].done = true;
        slots[0].completion_step = 1;
        slots[0].order = 1;
        slots[1].id = 1;
        slots[1].task_tokens = task_tokens;
        slots[1].prompt_tokens = prompt_tokens;
        slots[1].order = 2;
        slots[1].user_starts = std::move(user_starts);
        slots[1].last_user_pos = last_user_pos;
        slots[1].checkpoint_tokens = std::move(checkpoints);
        return slots;
    };

    // 1) remaining <= 4 but a last-user start inside it breaks the fill after 1 token.
    {
        const replay_result r = run_replay(make_slots(8, 4, { 5 }, 5), base, 1);
        CHECK_TTFT(!r.steps.empty(), "user ckpt: remaining4 replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "user ckpt: remaining4 legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "user ckpt: remaining4 user break not completion-ready");
            CHECK_TTFT(!st.prefill_now, "user ckpt: remaining4 duty not exempted by user break");
            check_vec("user ckpt: remaining4 budgets", st.budget, { 0, 0 });
            check_vec("user ckpt: remaining4 added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "user ckpt: remaining4 wait increments on 0 actual fill");
        }
    }

    // 2) SKIP_TAIL=1 only skips the near-tail break; the user break still blocks.
    {
        replay_opts o = base;
        o.cfg.skip_tail_on_completion = true;
        const replay_result r = run_replay(make_slots(8, 4, { 5 }, 5), o, 1);
        CHECK_TTFT(!r.steps.empty(), "user ckpt: skip-tail replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "user ckpt: skip-tail legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "user ckpt: skip-tail still blocked by user break");
            CHECK_TTFT(!st.prefill_now, "user ckpt: skip-tail duty not exempted");
            check_vec("user ckpt: skip-tail budgets", st.budget, { 0, 0 });
            check_vec("user ckpt: skip-tail added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "user ckpt: skip-tail wait increments on 0 actual fill");
        }
    }

    // 3) -ctxcp 0 disables the user break: the 4-token tail completes and exempts duty.
    {
        replay_opts o = base;
        o.cfg.do_checkpoint = false;
        const replay_result r = run_replay(make_slots(8, 4, { 5 }, 5), o, 1);
        CHECK_TTFT(!r.steps.empty(), "user ckpt: ctxcp0 replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "user ckpt: ctxcp0 legacy duty would defer");
            CHECK_TTFT(st.completion_ready, "user ckpt: ctxcp0 completion-ready");
            CHECK_TTFT(st.prefill_now, "user ckpt: ctxcp0 completion exempts duty");
            check_vec("user ckpt: ctxcp0 budgets", st.budget, { 0, 4 });
            check_vec("user ckpt: ctxcp0 added", st.added, { 0, 4 });
            check_vec("user ckpt: ctxcp0 completed", st.completed, { 1 });
        }
    }

    // 4) Non-last user start within checkpoint_min_step of the last checkpoint: no break.
    {
        const replay_result r = run_replay(make_slots(12, 8, { 9 }, 2, { 8 }), base, 1);
        CHECK_TTFT(!r.steps.empty(), "user ckpt: close user start replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.completion_ready, "user ckpt: close user start completion-ready");
            CHECK_TTFT(st.prefill_now, "user ckpt: close user start exempts duty");
            check_vec("user ckpt: close user start budgets", st.budget, { 0, 4 });
            check_vec("user ckpt: close user start added", st.added, { 0, 4 });
            check_vec("user ckpt: close user start completed", st.completed, { 1 });
        }
    }

    // 5) last_user_pos breaks even when an existing checkpoint is within min_step.
    {
        const replay_result r = run_replay(make_slots(12, 8, { 9 }, 9, { 8 }), base, 1);
        CHECK_TTFT(!r.steps.empty(), "user ckpt: last-user close replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "user ckpt: last-user close legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "user ckpt: last-user close not completion-ready");
            CHECK_TTFT(!st.prefill_now, "user ckpt: last-user close duty not exempted");
            check_vec("user ckpt: last-user close budgets", st.budget, { 0, 0 });
            check_vec("user ckpt: last-user close added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "user ckpt: last-user close wait increments on 0 actual fill");
        }
    }

    // 6) A user start at task_tokens breaks after the final push; prompt still completes.
    {
        const replay_result r = run_replay(make_slots(8, 4, { 8 }, 8), base, 1);
        CHECK_TTFT(!r.steps.empty(), "user ckpt: end user start replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.completion_ready, "user ckpt: end user start completion-ready");
            CHECK_TTFT(st.prefill_now, "user ckpt: end user start exempts duty");
            check_vec("user ckpt: end user start budgets", st.budget, { 0, 4 });
            check_vec("user ckpt: end user start added", st.added, { 0, 4 });
            check_vec("user ckpt: end user start completed", st.completed, { 1 });
        }
    }

    // 7) A user start at prompt_start was already passed and is not rechecked.
    {
        const replay_result r = run_replay(make_slots(12, 8, { 8 }, 8), base, 1);
        CHECK_TTFT(!r.steps.empty(), "user ckpt: start user start replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.completion_ready, "user ckpt: start user start completion-ready");
            CHECK_TTFT(st.prefill_now, "user ckpt: start user start exempts duty");
            check_vec("user ckpt: start user start budgets", st.budget, { 0, 4 });
            check_vec("user ckpt: start user start added", st.added, { 0, 4 });
            check_vec("user ckpt: start user start completed", st.completed, { 1 });
        }
    }
}

void test_p3_mtmd_short_tail_duty(falsify_mode mode) {
    // CKPT_SHORT_TAIL=K>0 and a leading media chunk: planning must mirror the fill
    // loop's has_mtmd=true and the post-media remaining text count.  Raw remaining <= K
    // with >4 text tokens after the media still hits the 4-token tail break.
    replay_opts base;
    base.cfg.n_batch = 64;
    base.cfg.n_ubatch = 64;
    base.cfg.prefill_chunk = -1;
    base.cfg.prefill_duty = 16;
    base.cfg.fair = true;
    base.cfg.short_first = true;
    base.cfg.srtf = true;
    base.cfg.starve_limit = k_default_starve_limit;
    base.cfg.cont_batching = true;
    base.cfg.kv_free_step = -1;
    base.cfg.do_checkpoint = true;
    base.cfg.ckpt_short_tail = 12;
    base.cfg.skip_tail_on_completion = false;
    if (mode == FALSIFY_MTMD_SHORT_TAIL_DUTY) {
        base.force_ignore_mtmd = true;
    }

    auto make_slots = [](int64_t task_tokens, int64_t prompt_tokens,
                         std::vector<std::pair<int64_t, int64_t>> media_chunks) {
        std::vector<sim_slot> slots(2);
        slots[0].id = 0;
        slots[0].generating = true;
        slots[0].done = true;
        slots[0].completion_step = 1;
        slots[0].order = 1;
        slots[1].id = 1;
        slots[1].task_tokens = task_tokens;
        slots[1].prompt_tokens = prompt_tokens;
        slots[1].order = 2;
        slots[1].media_chunks = std::move(media_chunks);
        return slots;
    };

    // 1) leading 4-token media + 6 text tokens: raw remaining 10 <= K=12, but
    //    has_mtmd disables ckpt_short_tail and 6 > 4 still hits the tail break.
    {
        const replay_result r = run_replay(make_slots(10, 0, { { 0, 4 } }), base, 1);
        CHECK_TTFT(!r.steps.empty(), "mtmd short-tail: blocked replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "mtmd short-tail: blocked legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "mtmd short-tail: blocked not completion-ready");
            CHECK_TTFT(!st.prefill_now, "mtmd short-tail: blocked duty not exempted");
            check_vec("mtmd short-tail: blocked budgets", st.budget, { 0, 0 });
            check_vec("mtmd short-tail: blocked added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "mtmd short-tail: blocked wait increments on 0 actual fill");
        }
    }

    // 2) leading media is conservatively not completable even with a <=4 text tail.
    {
        const replay_result r = run_replay(make_slots(8, 0, { { 0, 4 } }), base, 1);
        CHECK_TTFT(!r.steps.empty(), "mtmd short-tail: media+4 replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "mtmd short-tail: media+4 legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "mtmd short-tail: media+4 not completion-ready");
            CHECK_TTFT(!st.prefill_now, "mtmd short-tail: media+4 duty not exempted");
            check_vec("mtmd short-tail: media+4 budgets", st.budget, { 0, 0 });
            check_vec("mtmd short-tail: media+4 added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "mtmd short-tail: media+4 wait increments on 0 actual fill");
        }
    }

    // 3) no media, 6-token prompt <= K=12: short-tail exemption still holds.
    {
        const replay_result r = run_replay(make_slots(6, 0, {}), base, 1);
        CHECK_TTFT(!r.steps.empty(), "mtmd short-tail: text-only replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "mtmd short-tail: text-only legacy duty would defer");
            CHECK_TTFT(st.completion_ready, "mtmd short-tail: text-only completion-ready");
            CHECK_TTFT(st.prefill_now, "mtmd short-tail: text-only exempts duty");
            check_vec("mtmd short-tail: text-only budgets", st.budget, { 0, 6 });
            check_vec("mtmd short-tail: text-only added", st.added, { 0, 6 });
            check_vec("mtmd short-tail: text-only completed", st.completed, { 1 });
        }
    }

    // 4) Media already processed before the current n_past does not block the text tail.
    {
        const replay_result r = run_replay(make_slots(8, 4, { { 0, 4 } }), base, 1);
        CHECK_TTFT(!r.steps.empty(), "mtmd short-tail: past media replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "mtmd short-tail: past media legacy duty would defer");
            CHECK_TTFT(st.completion_ready, "mtmd short-tail: past media completion-ready");
            CHECK_TTFT(st.prefill_now, "mtmd short-tail: past media exempts duty");
            check_vec("mtmd short-tail: past media budgets", st.budget, { 0, 4 });
            check_vec("mtmd short-tail: past media added", st.added, { 0, 4 });
            check_vec("mtmd short-tail: past media completed", st.completed, { 1 });
        }
    }

    // 5) A media chunk later in the prompt breaks the text fill before the end even
    //    without checkpoint tail breaks: conservative not-completable.
    {
        replay_opts o = base;
        o.cfg.do_checkpoint = false;
        const replay_result r = run_replay(make_slots(12, 0, { { 0, 2 }, { 8, 2 } }), o, 1);
        CHECK_TTFT(!r.steps.empty(), "mtmd short-tail: later media replay step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.duty_would_defer, "mtmd short-tail: later media legacy duty would defer");
            CHECK_TTFT(!st.completion_ready, "mtmd short-tail: later media not completion-ready");
            CHECK_TTFT(!st.prefill_now, "mtmd short-tail: later media duty not exempted");
            check_vec("mtmd short-tail: later media budgets", st.budget, { 0, 0 });
            check_vec("mtmd short-tail: later media added", st.added, { 0, 0 });
            CHECK_TTFT(st.waits.size() == 2 && st.waits[1] == 1,
                       "mtmd short-tail: later media wait increments on 0 actual fill");
        }
    }
}

void test_p3_trailing_media_drop(falsify_mode mode) {
    // A resumed (PROCESSING_PROMPT) slot whose remaining task is only one media chunk:
    // collect_prefill_reqs must keep the slot's whole remaining task length (media
    // placeholders included), grant it budget, let the fill loop consume the media and
    // account that n_past progress -- never dropping the slot to wait forever, and never
    // granting the completion-step duty exemption (media conservatively blocks it).
    replay_opts base;
    base.cfg.n_batch = 64;
    base.cfg.n_ubatch = 64;
    base.cfg.prefill_chunk = -1;
    base.cfg.prefill_duty = 2;
    base.cfg.fair = true;
    base.cfg.short_first = true;
    base.cfg.srtf = true;
    base.cfg.starve_limit = k_default_starve_limit;
    base.cfg.cont_batching = true;
    base.cfg.kv_free_step = -1;
    base.cfg.do_checkpoint = true;
    base.cfg.ckpt_short_tail = 0;
    base.cfg.skip_tail_on_completion = false;
    if (mode == FALSIFY_TRAILING_MEDIA_DROP) {
        base.force_trailing_media_drop = true;
    }

    // 8 task tokens: 4 already processed (resumed), tokens [4, 8) are a single media
    // chunk placeholder and no text follows it.
    auto trailing_media_slot = []() {
        sim_slot s;
        s.id = 1;
        s.task_tokens = 8;
        s.prompt_tokens = 4;
        s.order = 2;
        s.media_chunks = { { 4, 4 } };
        return s;
    };
    auto make_decoder = []() {
        sim_slot s;
        s.id = 0;
        s.generating = true;
        s.done = true;
        s.completion_step = 1;
        s.order = 1;
        return s;
    };

    // 1) default fair+SRTF with a same-batch decoder: step 1 duty defers because the
    //    media slot is not completion-ready; step 2 admits the slot, consumes the media
    //    (n_past advances through placeholders with no text row), completes and resets
    //    the wait counter.
    {
        std::vector<sim_slot> slots = { make_decoder(), trailing_media_slot() };
        const replay_result r = run_replay(slots, base, 4);
        CHECK_TTFT(r.all_done, "trailing media decoder: completes");
        CHECK_TTFT(r.steps.size() == 2, "trailing media decoder: 2 steps (defer + fill)");
        if (r.steps.size() >= 2) {
            const auto & st1 = r.steps[0];
            CHECK_TTFT(st1.duty_would_defer, "trailing media decoder: legacy duty would defer");
            CHECK_TTFT(!st1.completion_ready, "trailing media decoder: media blocks completion-ready");
            CHECK_TTFT(!st1.prefill_now, "trailing media decoder: duty not exempted by media slot");
            check_vec("trailing media decoder: step1 budget", st1.budget, { 0, 0 });
            check_vec("trailing media decoder: step1 added", st1.added, { 0, 0 });
            CHECK_TTFT(st1.waits.size() == 2 && st1.waits[1] == 1,
                       "trailing media decoder: wait increments while deferred");
            const auto & st2 = r.steps[1];
            CHECK_TTFT(st2.prefill_now, "trailing media decoder: step2 prefills");
            check_vec("trailing media decoder: step2 budget", st2.budget, { 0, 4 });
            check_vec("trailing media decoder: step2 added", st2.added, { 0, 4 });
            check_vec("trailing media decoder: step2 completed", st2.completed, { 1 });
            CHECK_TTFT(st2.waits.size() == 2 && st2.waits[1] == 0,
                       "trailing media decoder: wait resets after media progress");
        }
        CHECK_TTFT(r.completion_step.size() == 2 && r.completion_step[1] == 2,
                   "trailing media decoder: completion step");
    }

    // 2) default fair+SRTF, solo slot (empty batch, no decoder): admitted immediately,
    //    gets its media budget, consumes the chunk and completes in one step.
    {
        std::vector<sim_slot> slots = { trailing_media_slot() };
        slots[0].id = 0;
        slots[0].order = 1;
        replay_opts o = base;
        o.cfg.prefill_duty = 16;
        const replay_result r = run_replay(slots, o, 4);
        CHECK_TTFT(r.all_done, "trailing media solo: completes");
        CHECK_TTFT(r.steps.size() == 1, "trailing media solo: 1 step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.prefill_now, "trailing media solo: prefill now on empty batch");
            CHECK_TTFT(!st.completion_ready, "trailing media solo: media never completion-ready");
            check_vec("trailing media solo: budget", st.budget, { 4 });
            check_vec("trailing media solo: added", st.added, { 4 });
            check_vec("trailing media solo: completed", st.completed, { 0 });
            CHECK_TTFT(st.waits.size() == 1 && st.waits[0] == 0,
                       "trailing media solo: wait stays 0");
        }
        CHECK_TTFT(r.completion_step.size() == 1 && r.completion_step[0] == 1,
                   "trailing media solo: completion step 1");
    }

    // 3) SRTF=0 kill-switch, solo slot: the legacy share path keeps media placeholders
    //    in its remaining count and fills the media normally.
    {
        std::vector<sim_slot> slots = { trailing_media_slot() };
        slots[0].id = 0;
        slots[0].order = 1;
        replay_opts o = base;
        o.cfg.srtf = false;
        o.cfg.prefill_duty = 16;
        const replay_result r = run_replay(slots, o, 4);
        CHECK_TTFT(r.all_done, "trailing media kill-switch solo: completes");
        CHECK_TTFT(r.steps.size() == 1, "trailing media kill-switch solo: 1 step");
        if (!r.steps.empty()) {
            const auto & st = r.steps[0];
            CHECK_TTFT(st.prefill_now, "trailing media kill-switch solo: prefill now");
            check_vec("trailing media kill-switch solo: budget", st.budget, { 4 });
            check_vec("trailing media kill-switch solo: added", st.added, { 4 });
            check_vec("trailing media kill-switch solo: completed", st.completed, { 0 });
        }
        CHECK_TTFT(r.completion_step.size() == 1 && r.completion_step[0] == 1,
                   "trailing media kill-switch solo: completion step 1");
    }

    // 4) SRTF=0 kill-switch with a same-batch decoder: the legacy duty burst still
    //    defers step 1 and then fills the media on step 2.
    {
        std::vector<sim_slot> slots = { make_decoder(), trailing_media_slot() };
        replay_opts o = base;
        o.cfg.srtf = false;
        const replay_result r = run_replay(slots, o, 4);
        CHECK_TTFT(r.all_done, "trailing media kill-switch decoder: completes");
        CHECK_TTFT(r.steps.size() == 2, "trailing media kill-switch decoder: 2 steps");
        if (r.steps.size() >= 2) {
            const auto & st1 = r.steps[0];
            CHECK_TTFT(st1.duty_would_defer, "trailing media kill-switch decoder: legacy duty defers");
            CHECK_TTFT(!st1.prefill_now, "trailing media kill-switch decoder: step1 deferred");
            check_vec("trailing media kill-switch decoder: step1 budget", st1.budget, { 0, 0 });
            const auto & st2 = r.steps[1];
            CHECK_TTFT(st2.prefill_now, "trailing media kill-switch decoder: step2 prefills");
            check_vec("trailing media kill-switch decoder: step2 budget", st2.budget, { 0, 4 });
            check_vec("trailing media kill-switch decoder: step2 added", st2.added, { 0, 4 });
            check_vec("trailing media kill-switch decoder: step2 completed", st2.completed, { 1 });
        }
        CHECK_TTFT(r.completion_step.size() == 2 && r.completion_step[1] == 2,
                   "trailing media kill-switch decoder: completion step");
    }
}

} // namespace

int main(int argc, char ** argv) {
    falsify_mode mode = FALSIFY_NONE;
    for (int i = 1; i < argc; ++i) {
        const char * a = argv[i];
        if (std::strcmp(a, "--falsify-ttft-waterfill") == 0) {
            mode = FALSIFY_WATERFILL;
        } else if (std::strcmp(a, "--falsify-ttft-no-duty-exempt") == 0) {
            mode = FALSIFY_NO_DUTY_EXEMPT;
        } else if (std::strcmp(a, "--falsify-ttft-tail-cut") == 0) {
            mode = FALSIFY_TAIL_CUT;
        } else if (std::strcmp(a, "--falsify-ttft-no-starvation") == 0) {
            mode = FALSIFY_NO_STARVATION;
        } else if (std::strcmp(a, "--falsify-ttft-drip-starvation") == 0) {
            mode = FALSIFY_DRIP_STARVATION;
        } else if (std::strcmp(a, "--falsify-ttft-killswitch-leak") == 0) {
            mode = FALSIFY_KILLSWITCH_LEAK;
        } else if (std::strcmp(a, "--falsify-ttft-starve-order") == 0) {
            mode = FALSIFY_STARVE_ORDER;
        } else if (std::strcmp(a, "--falsify-ttft-ignored-batch-compat") == 0) {
            mode = FALSIFY_IGNORED_BATCH_COMPAT;
        } else if (std::strcmp(a, "--falsify-ttft-ignored-cont-batching") == 0) {
            mode = FALSIFY_IGNORED_CONT_BATCHING;
        } else if (std::strcmp(a, "--falsify-ttft-ignored-kv-room") == 0) {
            mode = FALSIFY_IGNORED_KV_ROOM;
        } else if (std::strcmp(a, "--falsify-ttft-planned-wait-reset") == 0) {
            mode = FALSIFY_PLANNED_WAIT_RESET;
        } else if (std::strcmp(a, "--falsify-ttft-ignored-tail-duty") == 0) {
            mode = FALSIFY_IGNORED_TAIL_DUTY;
        } else if (std::strcmp(a, "--falsify-ttft-optimistic-prefix") == 0) {
            mode = FALSIFY_OPTIMISTIC_PREFIX_DUTY;
        } else if (std::strcmp(a, "--falsify-ttft-user-msg-ckpt-duty") == 0) {
            mode = FALSIFY_USER_MSG_CKPT_DUTY;
        } else if (std::strcmp(a, "--falsify-ttft-mtmd-short-tail-duty") == 0) {
            mode = FALSIFY_MTMD_SHORT_TAIL_DUTY;
        } else if (std::strcmp(a, "--falsify-ttft-trailing-media-drop") == 0) {
            mode = FALSIFY_TRAILING_MEDIA_DROP;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a);
            return 2;
        }
    }

    test_planner_unit();
    test_duty_unit();
    test_readiness_and_window();
    test_tail_unit();
    test_m4b_replay(false, mode);
    test_m4b_replay(true, mode);
    test_m4b_skip_tail(false, false, mode);
    test_m4b_skip_tail(true, false, mode);
    test_m4b_skip_tail(false, true, mode);
    test_m4b_skip_tail(true, true, mode);
    test_killswitch_fallback();
    test_starvation(mode);
    test_rotating_starvation(mode);
    test_p2_batch_eligibility(mode);
    test_p2_actual_fill_wait(mode);
    test_p2_tail_duty_exemption(mode);
    test_p2_prefix_optimism_duty(mode);
    test_p3_user_ckpt_unit();
    test_p3_user_msg_ckpt_duty(mode);
    test_p3_mtmd_short_tail_duty(mode);
    test_p3_trailing_media_drop(mode);

    if (mode != FALSIFY_NONE && g_fails == 0) {
        std::fprintf(stderr, "FALSIFY NOT DETECTED: %s\n", mode_name(mode));
        ++g_fails;
    }

    std::printf("SERVER_PREFILL_TTFT checks=%d fails=%d falsify=%s\n",
                g_checks, g_fails, mode_name(mode));
    return g_fails == 0 ? 0 : 1;
}
