#pragma once

#include "ggml-backend.h"

#include <cstdint>

// Single-pass exact 0-ULP greedy argmax kernel writing into mapped pinned host memory
// (MTP-CHAIN Phase 1), with explicit WDDM stream flush on launch/poll. Exposed via
// ggml_backend_reg_get_proc_address so no ggml-backend.h ABI changes or new GGML_OP_* enum values are required.

void * ggml_backend_cuda_mtp_greedy_alloc(ggml_backend_t backend, void ** host_slot_out);
void   ggml_backend_cuda_mtp_greedy_free(void * handle);
bool   ggml_backend_cuda_mtp_greedy_launch(
        ggml_backend_t   backend,
        void           * handle,
        const float    * logits_dev,
        int32_t          col_base,
        int32_t          ncols,
        uint32_t         seq);
void   ggml_backend_cuda_mtp_greedy_flush(ggml_backend_t backend, void * handle);
