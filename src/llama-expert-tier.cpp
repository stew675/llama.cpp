





void llama_host_experts_mode_apply(llama_host_experts_mode host_experts_mode, const char * func) {
    if (host_experts_mode == LLAMA_HOST_EXPERTS_MODE_MMAP) {
        LLAMA_LOG_WARN("%s: host_experts_mode=MMAP is unsupported (a pageable host master cannot be read "
                       "by a no-XNACK GPU, issue #116); using pinned instead\n", func);
    }
    if (host_experts_mode == LLAMA_HOST_EXPERTS_MODE_POOL) {
        // issue #130: route through the device API (the pool is global in ggml-cuda, so any device serves;
        // a backend without the callback is a no-op).
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_moe_cache_set_host_pool(ggml_backend_dev_get(i), true);
        }
        LLAMA_LOG_INFO("%s: host_experts_mode=POOL: NO pinned master; the host experts stay in the model "
                       "mapping and every GPU read is served through a bounded pinned pool "
                       "(MOE_HOST_POOL_MIB, default MOE_HOST_POOL_FRAC=80%% of the host expert bytes capped "
                       "by MOE_HOST_POOL_RAM_PCT of MemAvailable, O_DIRECT fills unless MOE_HOST_POOL_DIO=0)\n",
                       func);
    }
}

// wip/host-expert-master-drop (TODO #55): POOL mode drops the FULL PINNED host expert master.  The
// tensors are placed in the read-only model mapping (page cache / GGUF on disk) instead, and every GPU
// read of them goes through the bounded pinned pool, so the non-swappable part of the host expert set
// becomes the pool budget rather than the whole set -- which is what lets a model whose expert set does
// not fit in RAM run at all (the page cache is reclaimable; the pool is the only pinned tier).
ggml_backend_buffer_type_t llama_model_loader::host_expert_buft(ggml_backend_dev_t dev, const std::string & name) const {
    }
        }
    }
}


size_t host_experts_available_bytes() {
        }
    }
        }
    }
}

int host_expert_layer_of(const std::string & name) {
    }
}

void llama_model_loader::set_host_experts_umem(bool on) {
    }
        }
    }
}

bool llama_model_loader::host_expert_selected(const std::string & name, int layer, int n_layer_trunk) const {
    }
    }
    }
    }
        }
        }
    }
}

void llama_model_loader::plan_host_expert_placement(int n_layer_trunk) {
    // record the tail bound before any early return: `get_tensor`'s `-ncmoe` rule reads it, and a
    // shared-pool device refuses the placement altogether (issue #420)
    n_layer_trunk_tail = n_layer_trunk;

    }

    }

        }
        }
        }
    }
    }

        }
    }
        }
        }
        }
    }
    }

        }
        }
    }

        }
    }
        }
    }
    }

        }
    }

        }
    }

}

void llama_model_loader::report_host_expert_placement() {
        }
    }
    }
        }
    }

}
