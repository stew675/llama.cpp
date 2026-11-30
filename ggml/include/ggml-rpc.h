#pragma once

#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#define RPC_PROTO_MAJOR_VERSION    11
#define RPC_PROTO_MINOR_VERSION    0
// The fork's op set diverges from upstream's (block 11 adds 6 ops -- the qwen4exp hyper-connection pair/quad and
// the QSA/indexer family; block 12 adds ALL_GATHER and the seqpar TOKEN_SCATTER; block 14 adds the KV_POOL region
// op), so the patch version stays non-zero: an RPC peer must already refuse a mismatched op table.
// GGML_OP_COUNT below is the MERGED enum's value, never either side's literal one:
// upstream's 100 at this base + 6 (block 11) + 2 (block 12) + 1 (block 14) = 109, plus upstream's
// SIGMOID_BACK (re-base 261130, upstream ad50351f5) = 110.
// 12 (re-base 261130, D101 option A): GGML_MAX_SRC 10 -> 12, so `rpc_tensor.src[]` is two entries wider
// and the wire layout changes even though the op table does not -- a peer must refuse that too.
#define RPC_PROTO_PATCH_VERSION    12

#ifdef  __cplusplus
static_assert(GGML_OP_COUNT == 110, "GGML_OP_COUNT has changed - update RPC_PROTO_PATCH_VERSION");
#endif

#define GGML_RPC_MAX_SERVERS       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_rpc_init(const char * endpoint, uint32_t device);

GGML_BACKEND_API bool ggml_backend_is_rpc(ggml_backend_t backend);

GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_rpc_buffer_type(const char * endpoint, uint32_t device);

GGML_BACKEND_API void ggml_backend_rpc_get_device_memory(const char * endpoint, uint32_t device, size_t * free, size_t * total);

GGML_BACKEND_API void ggml_backend_rpc_start_server(
        const char * endpoint,
        const char * cache_dir,
        size_t n_threads,
        size_t n_devices,
        ggml_backend_dev_t * devices);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_reg(void);
GGML_BACKEND_API ggml_backend_reg_t ggml_backend_rpc_add_server(const char * endpoint);

#ifdef  __cplusplus
}
#endif
