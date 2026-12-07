#include <stdexcept>  // std::runtime_error (MSVC's STL does not pull it in; issue #406)
void llama_model_loader::plan_gtt_expert_store(int n_layer_trunk) {
    // Today's state and today's message, so `MOE_EXPERT_GTT=0` reproduces the log byte for byte.
}
