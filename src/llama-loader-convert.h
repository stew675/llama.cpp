#pragma once

// In-memory requantization of a 2-D model tensor while it is loaded (LLAMA_NC_DRAFT_HEAD).
//
// The tensor's GGUF metadata tensor is retyped before create_tensor() so the buffer is allocated
// in the new type; load_all_data() sees the type difference against the GGUF tensor table and
// requantizes the rows from the file type as it reads them.  The file on disk is not changed.
// Only the caller's named tensor is affected; a context that owns a converted tensor cannot be
// backed by the read-only file mapping (load_tensors() disables the host-pointer mapping there).

#include "ggml.h"

#include <string>

struct ggml_context;
struct llama_model_loader;

// Requantize the 2-D tensor `name` to `type` while it is loaded.  Call before create_tensor().
// Returns false and leaves the tensor unchanged when the tensor is missing, not 2-D, already in
// `type`, or `type` cannot be quantized without an importance matrix.
bool llama_model_tensor_convert_on_load(llama_model_loader & ml, const std::string & name, ggml_type type);

// True when `ctx` owns a tensor whose type differs from the GGUF tensor table (a converted tensor).
bool llama_model_tensor_has_converted(const llama_model_loader & ml, const ggml_context * ctx);
