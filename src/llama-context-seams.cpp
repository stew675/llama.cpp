uint32_t llama_context::verify_batch_width() const {
    // TODO #96: see the declaration.  The band is queried live (not cached) on purpose: it is 0 once the
    // slab declines or the arena is released, and the reserve probes below run after the first compute
    // buffer (i.e. after that decision), so the answer here is the one the run will really issue.
    // the rollback bound: one state plane plus the pending columns of the last ubatch, i.e. n_rs_seq + 1
    // per-seq tokens (the delivery's replay engine, TODO #401; the snapshot engine's separate `n_rs_batch`
    // bound is gone with it)
}
