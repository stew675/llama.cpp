#pragma once

// Pure, dependency-free (C++17, standard library only) planning helpers for the
// llama-server prefill scheduler.  The scheduling decisions live here so they can be
// replayed deterministically offline without a model, a GPU or a server instance:
//
//   * plan_prompt_budget():           completion-first (SRTF) prompt budget with a
//                                     bounded starvation guard.  LLAMA_SERVER_PREFILL_SRTF
//                                     (opt-in, default 0 = off) selects it over the legacy
//                                     share path (LLAMA_SERVER_PREFILL_FAIR + SHORT_FIRST +
//                                     SKEW); when set it takes precedence over those knobs.
//                                     Prompts with the fewest tokens left are filled to
//                                     completion first, so a step closes whole prompts
//                                     instead of advancing every prompt one equal slice.
//                                     A prompt that receives less than 1/4 of the window
//                                     for starve_limit steps in a row is forced to the
//                                     front, oldest waiter first, so rotating short prompts
//                                     cannot keep a long prompt starved forever.
//   * any_completion_ready():         whether a prompt finishes in one prefill step with
//                                     the given budget (drives the duty exemption).
//   * decide_prefill_now():           LLAMA_SERVER_PREFILL_DUTY decision; a step that can
//                                     finish a prompt is never deferred into a decode-only
//                                     burst.
//   * prefill_step_prompt_budget():   the prompt-token window available to a step.
//   * prompt_step_budget():           the same window capped by the actual room left in
//                                     the batch (n_batch_fill / KV-full stop).
//   * prompt_fill_this_step():        whether the production fill loop runs at all
//                                     (cont_batching or an empty batch).
//   * batchable():                    the production can_batch_with() compatibility test
//                                     (task type, input mode, LoRA, spans/no_batching).
//   * prompt_completes_in_step():     whether a slot's whole remaining prompt fits the
//                                     step's budget and batch room.
//   * next_wait_steps():              updates a slot's wait counter from the tokens
//                                     actually filled this step (not the planned budget).
//   * should_break_checkpoint_tail(): the 4-token / 4+n_ubatch checkpoint tail break;
//                                     kept by default so an enabled checkpoint context
//                                     preserves its near-tail checkpoint; only the opt-in
//                                     LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL=1 skips it on a
//                                     completion step.
//   * checkpoint_tail_blocks_completion(): whether that near-tail break will stop a fill
//                                     that starts this step with `remaining` tokens left
//                                     before it reaches the end of the prompt.
//   * user_message_ckpt_blocks_completion(): whether a user-message checkpoint break
//                                     inside the remaining text stops the fill before the
//                                     prompt end (mirrors the fill loop's is_user_start
//                                     break, which SKIP_TAIL=1 does not bypass).
//
// Scheduling-only: no kernel or token-value change.  A different prompt slice/batch order
// can still change floating-point reduction order on near-ties, so an overlapped greedy
// text is not a pure text oracle across SRTF arms (draft/planner tests are the oracle).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace server_prefill_plan {

// Default number of consecutive steps without a meaningful share before a prompt is
// forced to the front (LLAMA_SERVER_PREFILL_SRTF_STARVE).
static constexpr int32_t k_default_starve_limit = 4;

// A partial allocation below (window / k_progress_divisor) counts as no progress for the
// starvation guard: it prevents a 1-token drip from resetting the wait counter forever.
static constexpr int32_t k_progress_divisor = 4;

struct config {
    bool    srtf_enabled = true;
    int32_t starve_limit = k_default_starve_limit;
    bool    recurrent    = false; // recurrent / hybrid target: continuing prompts take whole ubatches
    int32_t n_ubatch     = 0;
    int64_t room         = -1;    // actual batch room left (n_batch_fill - batch.size()); < 0 = unknown/unlimited
    bool    paused       = false; // a PREEMPTED slot is active: caller must fall back to the legacy share
};

struct slot_req {
    int64_t remaining = 0; // task tokens still to place (after cached-prefix reuse, media placeholders included), > 0
    int64_t order     = 0; // deterministic FIFO tie-break key (task id; lower = earlier)
    int32_t slot_id   = 0; // opaque caller id, echoed back in completion_slots
    bool    preempted = false; // recompute of paused tokens, not a first-token prompt completion
    // The near-tail checkpoint break will stop a full-budget fill short of the prompt end,
    // so this step cannot reach DONE_PROMPT / emit the first token.
    bool    tail_cut_blocks_completion = false;
    // The remaining count relies on an optimistic cached-prefix deduction that the
    // production fill has not verified yet (it may roll back to an earlier checkpoint or
    // to 0), so the step cannot be trusted to finish the prompt.
    bool    prefix_optimistic = false;
    // A user-message checkpoint start inside the remaining text breaks the fill before
    // the prompt end, so this step cannot reach DONE_PROMPT / emit the first token.
    bool    user_ckpt_blocks_completion = false;
    // A media chunk (or the shared-prompt split) inside the fill stops the text fill
    // short of the prompt end; the step cannot complete the prompt synchronously.
    bool    mtmd_blocks_completion = false;
    // Any other early fill break (shared-prefix donation boundary, alora invocation
    // boundary) stops the fill short of the prompt end.
    bool    fill_break_blocks_completion = false;
};

struct plan_result {
    bool                 applied = false; // false: caller keeps the legacy share path verbatim
    std::vector<int32_t> budget;          // per reqs[i], prompt tokens admitted this step
    std::vector<int32_t> completion_slots; // slot_id values whose prompt finishes this step
    bool                 any_completion = false;
};

// A slot counts as a prompt completion only when none of the fill-loop guards stops
// it before the prompt end: real remaining count (not an optimistic cached prefix),
// no near-tail checkpoint cut, no user-message checkpoint break, no media/split break
// and no other early fill break.  Preempted recomputes never emit a first token.
inline bool req_can_complete(const slot_req & r) {
    return !r.preempted &&
           !r.tail_cut_blocks_completion &&
           !r.user_ckpt_blocks_completion &&
           !r.mtmd_blocks_completion &&
           !r.fill_break_blocks_completion &&
           !r.prefix_optimistic;
}

// Completion-first (shortest remaining time first) prompt budget.
//
// The input order is irrelevant for ties: remaining asc, then order (FIFO) asc, then input
// position.  A slot that was skipped starve_limit steps goes ahead of every non-starved
// slot; inside the starved group the oldest waiter (largest wait counter) goes first,
// then stable slot order, so a rotating stream of short prompts cannot keep a long
// prompt starved.  The window is filled greedily: a prompt whose remaining fits is given exactly its
// remaining (so it finishes and emits its first token this step); the first prompt that
// does not fit takes the rest of the window (for a recurrent target, floor to whole
// ubatches when at least one fits, otherwise the partial fallback that issue #547 allows
// when less than one ubatch of room is left).  Later prompts get 0 this step.
//
// When the raw window is at or below the active count, the legacy one-token-per-active
// floor applies unchanged (n_parallel >= n_batch cannot starve prompts forever).
inline plan_result plan_prompt_budget(const std::vector<slot_req> & reqs, int32_t budget,
        const config & cfg, const std::vector<int32_t> & wait_steps) {
    plan_result out;
    const size_t n = reqs.size();
    out.budget.assign(n, 0);
    std::vector<int32_t> waits(n, 0);
    for (size_t i = 0; i < n; ++i) {
        waits[i] = i < wait_steps.size() ? wait_steps[i] : 0;
    }
    if (!cfg.srtf_enabled || cfg.paused) {
        return out; // applied == false: legacy share path
    }
    out.applied = true;
    if (n == 0) {
        return out;
    }

    int32_t window = budget;
    if (window < (int32_t) n) {
        window = (int32_t) n; // legacy floor: at least one token per active prompt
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
            return wait_a; // starved prompts go first
        }
        if (wait_a) {
            // Both starved: the oldest waiter goes first, then stable slot order.  Sorting
            // this group by shortest remaining would let each freshly-starved short prompt
            // overtake the long prompt forever.
            if (waits[a] != waits[b]) {
                return waits[a] > waits[b];
            }
            if (reqs[a].slot_id != reqs[b].slot_id) {
                return reqs[a].slot_id < reqs[b].slot_id;
            }
            return a < b;
        }
        if (reqs[a].remaining != reqs[b].remaining) {
            return reqs[a].remaining < reqs[b].remaining; // SRTF
        }
        if (reqs[a].order != reqs[b].order) {
            return reqs[a].order < reqs[b].order; // deterministic FIFO tie-break
        }
        return a < b;
    });

    int32_t budget_left = window;
    bool any_take = false;
    const int64_t room_ub = cfg.room < 0 || cfg.n_ubatch <= 0
        ? std::numeric_limits<int64_t>::max()
        : (cfg.room / cfg.n_ubatch) * cfg.n_ubatch;
    for (const size_t i : order_idx) {
        int32_t take = 0;
        const int64_t rem = reqs[i].remaining;
        if (rem > 0 && budget_left > 0) {
            if (rem <= (int64_t) budget_left) {
                take = (int32_t) rem; // finishes this step
            } else {
                take = budget_left;
                if (cfg.recurrent && cfg.n_ubatch > 0) {
                    if (cfg.room >= 0 && cfg.room < cfg.n_ubatch) {
                        // issue #547 fallback: less than one whole ubatch of room is left, the
                        // production fill loop allows a partial continuing prompt.
                        take = std::min<int32_t>(budget_left, (int32_t) cfg.room);
                    } else if (budget_left >= cfg.n_ubatch) {
                        // a continuing prompt takes whole ubatches; the leftover moves on
                        take = (budget_left / cfg.n_ubatch) * cfg.n_ubatch;
                        if ((int64_t) take > room_ub) {
                            take = (int32_t) room_ub;
                        }
                    } else if (!any_take) {
                        // prod rounds a sub-ubatch budget up to one ubatch when room allows;
                        // give it to the highest-priority prompt explicitly (all prompts are
                        // continuing here and no completion could use the window).
                        take = (int32_t) std::min<int64_t>(rem,
                                std::min<int64_t>(cfg.n_ubatch, room_ub));
                    } else {
                        // a partial continuing prompt would be rounded up by the fill loop and
                        // steal the batch room a completing prompt was allocated.
                        take = 0;
                    }
                }
            }
        }
        out.budget[i] = take;
        budget_left -= take;
        if (take > 0) {
            any_take = true;
        }

        const bool finished = rem > 0 && (int64_t) take >= rem;
        if (finished && req_can_complete(reqs[i])) {
            out.completion_slots.push_back(reqs[i].slot_id);
            out.any_completion = true;
        }
    }
    return out;
}

// True when some non-preempted prompt finishes within a single prefill step of this budget.
// A candidate whose fill is stopped short by the near-tail checkpoint break, or whose
// remaining count is only an optimistic cached-prefix estimate, does not count.
inline bool any_completion_ready(const std::vector<slot_req> & reqs, int32_t available_budget) {
    if (available_budget <= 0) {
        return false;
    }
    for (const auto & r : reqs) {
        if (req_can_complete(r) &&
                r.remaining > 0 && r.remaining <= (int64_t) available_budget) {
            return true;
        }
    }
    return false;
}

// The prompt-token window of a step: same formula as the scheduler's prefill budget.
// prefill_chunk: >0 explicit cap, <0 = one ubatch, 0 = no cap.
inline int32_t prefill_step_prompt_budget(int32_t n_batch, int32_t n_ubatch,
        int32_t prefill_chunk, bool decode_active, int32_t batch_size) {
    const int32_t want  = prefill_chunk > 0 ? prefill_chunk
                        : prefill_chunk < 0 ? n_ubatch
                        : n_batch;
    const int32_t cap   = decode_active ? std::min(n_batch, want) : n_batch;
    const int32_t avail = cap - batch_size;
    return avail > 0 ? avail : 0;
}

// The step window after the actual room left in the batch is applied: n_batch_fill
// already includes the KV-full stop (LLAMA_SERVER_KV_FULL_STOP) and the decode rows.
inline int32_t cap_prompt_budget_by_room(int32_t step_budget, int32_t batch_size, int32_t n_batch_fill) {
    const int32_t room = n_batch_fill - batch_size;
    if (room <= 0) {
        return 0;
    }
    return std::min(step_budget, room);
}

inline int32_t prompt_step_budget(int32_t n_batch, int32_t n_ubatch, int32_t prefill_chunk,
        bool decode_active, int32_t batch_size, int32_t n_batch_fill) {
    return cap_prompt_budget_by_room(
            prefill_step_prompt_budget(n_batch, n_ubatch, prefill_chunk, decode_active, batch_size),
            batch_size, n_batch_fill);
}

// The production fill loop gate: prompt fills run only when continuous batching is on or
// the batch has no rows yet.
inline bool prompt_fill_this_step(bool cont_batching, int32_t batch_size) {
    return cont_batching || batch_size == 0;
}

// Same compatibility rule as server_slot::can_batch_with(): spans mix, no_batching tasks
// cannot share a batch, and the task type, input mode (embedding row count) and LoRA set
// must match.
inline bool batchable(bool a_has_span, bool b_has_span,
        bool a_no_batching, bool b_no_batching,
        int32_t a_task_type, int32_t b_task_type,
        int32_t a_inp_embd, int32_t b_inp_embd,
        bool lora_equal) {
    if (a_has_span || b_has_span || a_no_batching || b_no_batching) {
        return false;
    }
    return a_task_type == b_task_type &&
           a_inp_embd == b_inp_embd &&
           lora_equal;
}

inline int32_t progress_quantum(int32_t window) {
    return std::max<int32_t>(1, window / k_progress_divisor);
}

// Next wait counter, strictly from the tokens actually filled this step.  A prompt makes
// progress when it completed this step or actually received at least window/4 tokens;
// a planned-but-filtered or 0-filled slot never clears its wait counter.
inline int32_t next_wait_steps(int32_t wait_steps, int32_t actual_added,
        bool completed, int32_t window) {
    if (completed || actual_added >= progress_quantum(window)) {
        return 0;
    }
    return wait_steps + 1;
}

struct duty_state {
    bool    srtf_enabled = true;
    int32_t prefill_duty = 16;
    int32_t batch_size = 0; // rows already in this step's batch (decode tokens)
    int32_t prefill_idle_steps = 0;
    int64_t prefill_idle_us = 0;
    int64_t prefill_step_us = 0;
    bool    completion_ready = false; // any_completion_ready() for this step's window
};

// prefill_duty decision.  With SRTF enabled, a completion step (completion_ready) is never
// deferred into a decode-only burst: the prompt finishes and emits its first token now.
inline bool decide_prefill_now(const duty_state & st) {
    if (st.prefill_duty <= 1 || st.batch_size <= 0) {
        return true;
    }
    const bool steps_left = st.prefill_idle_steps < st.prefill_duty - 1;
    const bool time_left  = st.prefill_step_us <= 0 || st.prefill_idle_us < st.prefill_step_us;
    if (!(steps_left && time_left)) {
        return true;
    }
    return st.srtf_enabled && st.completion_ready;
}

// True when a slot's whole remaining prompt fits this step's budget and batch room.
inline bool prompt_completes_in_step(int64_t remaining_at_start, int32_t n_prompt_budget, int64_t room) {
    return remaining_at_start > 0 &&
           remaining_at_start <= (int64_t) n_prompt_budget &&
           remaining_at_start <= room;
}

struct ckpt_tail_input {
    bool    srtf_enabled = true;
    bool    skip_tail_on_completion = false; // opt-in LLAMA_SERVER_PREFILL_SRTF_SKIP_TAIL=1
    bool    completes_this_step = false;
    bool    do_checkpoint = false;
    bool    has_mtmd = false;
    int64_t task_tokens = 0;
    int64_t prompt_tokens = 0;   // slot.prompt.n_tokens() at the tail check
    int64_t n_prompt_start = 0;  // slot.prompt.n_tokens() at the start of this step's fill
    int32_t n_batch = 0;
    int32_t n_ubatch = 0;
    int32_t ckpt_short_tail = 0;
};

// The 4-token / 4+n_ubatch checkpoint tail break.  Mirrors the baseline rule exactly by
// default: an enabled checkpoint context keeps its near-tail checkpoint (also on the step
// that completes the prompt).  Only the explicit opt-in skip_tail_on_completion (and SRTF
// enabled) drops the break on a completion step.
inline bool should_break_checkpoint_tail(const ckpt_tail_input & in) {
    if (!in.do_checkpoint) {
        return false;
    }
    if (in.srtf_enabled && in.skip_tail_on_completion && in.completes_this_step) {
        return false;
    }
    if (!in.has_mtmd && in.task_tokens - in.n_prompt_start <= (int64_t) in.ckpt_short_tail) {
        return false;
    }
    const int64_t checkpoint_offsets[2] = { 4 + (int64_t) in.n_ubatch, 4 };
    for (int k = 0; k < 2; ++k) {
        const int64_t n_last = std::min<int64_t>(in.n_batch, checkpoint_offsets[k]);
        if (in.task_tokens == in.prompt_tokens + n_last) {
            return true;
        }
    }
    return false;
}

// True when the near-tail checkpoint break will stop a fill that starts this step with
// `remaining` tokens left before it reaches the end of the prompt.  Mirrors the per-token
// rule in should_break_checkpoint_tail(): the fill breaks once the tokens left after a
// push equal min(n_batch, offset), which a fill starting at `remaining` reaches iff
// remaining > min(n_batch, offset).  -ctxcp 0 (do_checkpoint false), remaining at or below
// ckpt_short_tail, or the opt-in SRTF SKIP_TAIL=1 completion exemption (the caller only
// asks about a step that would otherwise complete) all leave the prompt exempt.  A prompt
// already in its final <= 4-token tail step (remaining <= min(n_batch, 4)) is exempt too.
inline bool checkpoint_tail_blocks_completion(const ckpt_tail_input & in, int64_t remaining) {
    if (!in.do_checkpoint || remaining <= 0) {
        return false;
    }
    if (in.srtf_enabled && in.skip_tail_on_completion) {
        return false;
    }
    if (!in.has_mtmd && remaining <= (int64_t) in.ckpt_short_tail) {
        return false;
    }
    const int64_t checkpoint_offsets[2] = { 4 + (int64_t) in.n_ubatch, 4 };
    for (int k = 0; k < 2; ++k) {
        const int64_t n_last = std::min<int64_t>(in.n_batch, checkpoint_offsets[k]);
        if (remaining > n_last) {
            return true;
        }
    }
    return false;
}

struct user_ckpt_input {
    bool    do_checkpoint = false;
    int64_t task_tokens = 0;
    int64_t prompt_start = 0;      // slot.prompt.n_tokens() when the text fill starts
    std::vector<int64_t> user_starts; // message_spans user-message start positions
    int64_t last_user_pos = -1;
    bool    has_checkpoints = false;
    int64_t last_checkpoint_tokens = 0;
    int64_t checkpoint_min_step = 0;
};

// True when the fill loop's user-message checkpoint break (production line 6532) fires
// before the prompt end.  After each pushed token the check is
//   do_checkpoint && spans.is_user_start(prompt.n_tokens())
// and it breaks when pos == last_user_pos || checkpoints.empty() ||
// pos > checkpoints.back()->n_tokens + checkpoint_min_step.  A break at pos ==
// task_tokens happens after the final token is pushed, so the prompt still completes.
// SKIP_TAIL=1 only skips the near-tail break and does not affect this check.
inline bool user_message_ckpt_blocks_completion(const user_ckpt_input & in) {
    if (!in.do_checkpoint || in.task_tokens <= in.prompt_start) {
        return false;
    }
    for (const int64_t pos : in.user_starts) {
        if (pos <= in.prompt_start || pos >= in.task_tokens) {
            continue;
        }
        if (pos == in.last_user_pos || !in.has_checkpoints ||
            pos > in.last_checkpoint_tokens + in.checkpoint_min_step) {
            return true;
        }
    }
    return false;
}

} // namespace server_prefill_plan
