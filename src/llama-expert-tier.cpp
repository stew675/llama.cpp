size_t host_experts_available_bytes() {
}
void llama_model_loader::plan_host_expert_placement(int n_layer_trunk) {
    // record the tail bound before any early return: `get_tensor`'s `-ncmoe` rule reads it, and a
    // shared-pool device refuses the placement altogether (issue #420)
}
void llama_model_loader::report_host_expert_placement() {
    // wip/apu-expert-gtt P2: the GTT expert store's census, once per load, through the device that owns it (the
    // backend knows the region's realised extent, its registration mode and its huge-page granularity; the
    // loader knows how many slots it placed and how many bytes it read in).
}
