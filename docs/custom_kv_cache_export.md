# Custom KV Cache in ExecuTorch Export

## Overview

When exporting a causal LM with `use_custom_kv_cache=True`, the standard HuggingFace `StaticCache` is replaced with ExecuTorch's `ETCustomStaticCache` before `torch.export` traces the model. This ensures the exported graph contains ExecuTorch-compatible cache update ops.

## The Problem with Standard StaticCache

`TorchExportableModuleWithStaticCache` (from `transformers`) creates a plain `StaticCache` in `__init__`:

```python
self.static_cache = StaticCache(max_cache_len=max_cache_len, config=config)
```

The standard cache uses plain tensor indexing for updates (e.g. `cache[..., pos] = new_val`). These in-place mutations can be problematic in an exported graph and don't lower efficiently to ExecuTorch runtime kernels.

## The Replacement

`replace_with_et_custom_kv_cache` (in `optimum/executorch/attentions/custom_kv_cache.py`) swaps the cache in-place before tracing:

```python
replace_with_et_custom_kv_cache(
    exportable_module.model,
    self.model.config,
    self.model.generation_config,
    self.model.dtype,
)
```

Internally (`_replace_with_et_custom_kv_cache`), it:

1. Detects `hasattr(module, "static_cache")`
2. Asserts it is a `StaticCache`
3. Replaces it: `module.static_cache = ETCustomStaticCache(...)`
4. Re-wires per-layer buffer references so `key_cache_{i}` / `value_cache_{i}` point to the `CustomKVCache` tensors inside `ETCustomStaticCache`

## Why Timing Matters

`forward()` reads the cache as a captured constant — not a graph input:

```python
def forward(self, input_ids, inputs_embeds, cache_position):
    past_key_values = self.static_cache   # captured from module state
    outs = self.model(..., past_key_values=past_key_values, ...)
    return outs.logits
```

Because `self.static_cache` is never passed as an argument to `forward()`, it is baked in at trace time. The swap **must** happen before `torch.export` traces the forward pass.

## Full Export Sequence

```
1. __init__:
   self.static_cache = StaticCache(...)           # plain HF cache

2. replace_with_et_custom_kv_cache(module, ...):
   self.static_cache = ETCustomStaticCache(...)   # swapped in-place

3. torch.export traces forward():
   past_key_values = self.static_cache            # now ETCustomStaticCache
   self.model(..., past_key_values=...)           # traced with CustomKVCache.update() ops
```

By the time tracing happens, all cache `.update()` calls inside the attention layers are traced as `CustomKVCache.update()` ops, which lower correctly to ExecuTorch kernels.

## ETCustomStaticCache

`ETCustomStaticCache` inherits from `StaticCache` but wraps each layer's tensors with `CustomKVCache` (or `CustomRingKVCache` for ring/sliding-window attention):

```python
for layer in self.layers:
    layer_cache = CustomKVCache(
        max_batch_size=..., max_context_length=...,
        n_heads=..., head_dim=..., dtype=dtype,
    )
    self.kv_cache.append(layer_cache)
```

When combined with `use_custom_sdpa=True`, the registered `custom_sdpa_ring_kv_cache` attention implementation interacts directly with this ring cache.
