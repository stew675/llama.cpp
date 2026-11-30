void * ggml_cuda_slab_arena_alloc_transient(int device, size_t size);
// Per-buffer capacity of the slab's transport region (0 when there is none).  A pipeline buffer is allocated at
// full capacity so it gets a stable VA and never reallocs.
