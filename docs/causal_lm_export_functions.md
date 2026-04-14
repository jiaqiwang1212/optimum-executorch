# Detailed Function Reference: `CausalLMExportableModule.export()`

This document explains every function called inside `CausalLMExportableModule.export()`
in `optimum/exporters/executorch/integrations.py`.

---

## Code Under Analysis

```python
input_ids, cache_position, dynamic_shapes, strict = self._prepare_export_inputs()

exportable_module = TorchExportableModuleForDecoderOnlyLM(self.model)
self._register_custom_attention(exportable_module)

if self.use_custom_kv_cache:
    replace_with_et_custom_kv_cache(
        exportable_module.model,
        self.model.config,
        self.model.generation_config,
        self.model.dtype,
    )

with torch.no_grad():
    exported_program = exportable_module.export(
        input_ids=input_ids,
        cache_position=cache_position,
        dynamic_shapes=dynamic_shapes,
        strict=strict,
    )

    mutated_gm = RemoveRedundantTransposes()(exported_program.module())[0]
    exported_program = torch.export.export(
        mutated_gm,
        args=(),
        kwargs={"input_ids": input_ids, "cache_position": cache_position},
        dynamic_shapes=dynamic_shapes,
        strict=strict,
    )

return {"model": exported_program}
```

---

## 1. `self._prepare_export_inputs()`

**File:** `optimum/exporters/executorch/integrations.py:CausalLMExportableModule`

Prepares the concrete example tensors and dynamic shape specifications that
`torch.export` needs to trace the model.

```python
input_ids      = torch.zeros((1, 3), dtype=torch.long)   # shape [batch=1, seq=3]
cache_position = torch.arange(3, dtype=torch.long)        # [0, 1, 2]
dynamic_shapes = {
    "input_ids":      {1: Dim("seq_length_dim", max=max_dim)},
    "cache_position": {0: Dim("seq_length_dim", max=max_dim)},
}
strict = True / False
```

**Why seq=3?**  
`torch.export` specializes (permanently fixes) dimensions of size 1, removing
any dynamic shape. Using size 3 forces the tracer to keep the sequence length
dimension symbolic.

**`max_dim` calculation:**
```python
max_dim = min(max_seq_len, sliding_window) - 1
```
- `max_seq_len` — from `metadata["get_max_seq_len"]` (e.g. 2048)
- `sliding_window` — from `config.sliding_window` if present (for models like Gemma
  that use local attention); falls back to `float("inf")` for standard models
- Subtract 1 because `Dim(max=N)` is exclusive — allows positions `0..N-1`

**`strict=False`:**  
Allows tracing through HuggingFace model `forward()` calls that use Python
data structures (dicts, lists) which `strict=True` would reject. Set to `True`
only on PyTorch 2.7.0 due to a known bug (#150994).

---

## 2. `TorchExportableModuleForDecoderOnlyLM(self.model)`

**Source:** `transformers.integrations.executorch`

A Transformers-provided wrapper that normalizes the model's `forward()` to exactly
`(input_ids, cache_position)` — the minimal two-argument signature that
`torch.export` needs for a decoder-only LM.

Internally selects a sub-wrapper based on the model config:

| Condition | Sub-wrapper |
|---|---|
| No `sliding_window` or no `layer_types` in config | `TorchExportableModuleWithStaticCache` |
| Has both `sliding_window` and `layer_types` | `TorchExportableModuleWithHybridCache` |

Both sub-wrappers:
- Attach a KV cache (`static_cache` or `cache` attribute) as a registered
  `nn.Module` submodule so `torch.export` traces it as part of the graph.
- Strip away the dozens of optional kwargs from HF's `forward()` that would
  confuse the tracer.

---

## 3. `self._register_custom_attention(exportable_module)`

**File:** `optimum/exporters/executorch/integrations.py:CausalLMExportableModule`

Swaps the attention implementation inside the model config before tracing:

```python
# When use_custom_kv_cache=True:
exportable_module.model.model.config._attn_implementation = "custom_sdpa_ring_kv_cache"
AttentionInterface.register("custom_sdpa_ring_kv_cache", _custom_sdpa_for_ring_kv_cache)
AttentionMaskInterface.register("custom_sdpa_ring_kv_cache", sdpa_mask_passthrough)

# When use_custom_kv_cache=False:
exportable_module.model.model.config._attn_implementation = "custom_sdpa"
```

**Why:** Standard `torch.nn.functional.scaled_dot_product_attention` is not
fully traceable by `torch.export`. ExecuTorch's `custom_sdpa` is a registered
custom op that:
- Works with `ETCustomStaticCache.update()` return layout
- Avoids data-dependent control flow that breaks tracing
- Is explicitly registered as a `torch.export`-traceable op

`sdpa_mask_passthrough` replaces the attention mask computation with a no-op
passthrough — the static cache already handles causality through `cache_position`,
so no explicit mask is needed.

---

## 4. `replace_with_et_custom_kv_cache(module, config, generation_config, dtype)`

**File:** `optimum/executorch/attentions/custom_kv_cache.py`

Recursively walks the `exportable_module` looking for the KV cache attribute
and replaces it with an ExecuTorch-compatible version:

| Found attribute | Replaced with |
|---|---|
| `module.static_cache` (StaticCache) | `ETCustomStaticCache` |
| `module.cache` (HybridCache) | `ETCustomHybridCache` |

### `ETCustomStaticCache` (standard models: Llama, Qwen, Mistral, …)

Subclasses HF's `StaticCache` but replaces `update()` with ExecuTorch's
`CustomKVCache.update()` from `executorch.examples.models.llama`. Creates
one `CustomKVCache` per layer, each holding pre-allocated `k_cache` / `v_cache`
tensors of shape `[batch, n_heads, max_seq_len, head_dim]`.

After replacement, registers each layer's tensors as named module attributes:
```python
setattr(module, f"key_cache_{i}", module.static_cache.kv_cache[i].k_cache)
setattr(module, f"value_cache_{i}", module.static_cache.kv_cache[i].v_cache)
```
This makes them visible to `torch.export` as mutable state (not constants),
so the traced graph correctly models in-place cache updates.

### `ETCustomHybridCache` (sliding-window models: Gemma, …)

Uses:
- `CustomKVCache` for full-attention layers (same as above)
- `CustomRingKVCache` (circular buffer) for sliding-window layers — writes
  wrap around so only the most recent `window_size` tokens are kept

**Why this replacement is needed:**  
HF's default `StaticCache.update()` uses standard Python tensor indexing
which `torch.export` cannot always trace reliably. `CustomKVCache.update()`
uses `torch.ops.llama.update_cache` — an explicitly registered traceable
custom op that ExecuTorch's runtime knows how to execute.

---

## 5. `exportable_module.export(input_ids, cache_position, dynamic_shapes, strict)`

**Source:** `transformers.integrations.executorch:TorchExportableModuleForDecoderOnlyLM`

Calls `torch.export.export()` under the hood:

```python
return torch.export.export(
    self,
    args=(),
    kwargs={"input_ids": input_ids, "cache_position": cache_position},
    dynamic_shapes=dynamic_shapes,
    strict=strict,
)
```

This is where the actual tracing happens. PyTorch runs the `forward()` pass
symbolically, recording every tensor operation as a node in an FX graph.

**Output — `ExportedProgram` contains:**
- The ATen IR FX graph (all ops as graph nodes, no Python)
- Model weights as constants/buffers
- KV cache buffers (`key_cache_0`, `value_cache_0`, …) as mutable state
- Dynamic shape constraints (`seq_length_dim`)
- Input/output signatures

---

## 6. `RemoveRedundantTransposes()(exported_program.module())[0]`

**Source:** `executorch.extension.llm.export.export_passes`

An FX graph pass that walks all nodes in the exported graph looking for
back-to-back transpose pairs that cancel each other out:

```
transpose(transpose(x, dim0, dim1), dim0, dim1)  →  x
```

**Why this pattern appears:**  
`CustomKVCache.update()` returns keys/values in layout
`[batch, seq, heads, head_dim]`, but `custom_sdpa` expects
`[batch, heads, seq, head_dim]`. Both sides add a transpose, so they appear
consecutively in the graph and can be eliminated.

**Call signature:**
```python
mutated_gm, changed = RemoveRedundantTransposes()(exported_program.module())
mutated_gm = result[0]   # the cleaned GraphModule
```

Returns `(GraphModule, bool)` — `[0]` extracts the cleaned graph, discarding
the `changed` flag.

---

## 7. `torch.export.export(mutated_gm, args=(), kwargs={...}, dynamic_shapes=..., strict=...)`

**Source:** `torch.export` (standard PyTorch)

Re-traces the cleaned graph module after the pass. This step is necessary
because FX graph passes mutate the graph in-place, but the `ExportedProgram`
wrapper's metadata (shape constraints, input/output specs, guards) may be
out of sync after mutation. Re-exporting produces a fresh, consistent
`ExportedProgram` from the now-cleaned graph.

Note: `args=()` — after the pass the module is a bare `GraphModule` with no
positional args; all inputs are passed as kwargs.

---

## Summary

```
_prepare_export_inputs()
    → example tensors (shape [1,3]) + Dim specs for seq_length_dim
    → max_dim = min(max_seq_len, sliding_window) - 1

TorchExportableModuleForDecoderOnlyLM(model)
    → normalizes forward() to (input_ids, cache_position)
    → attaches StaticCache or HybridCache as nn.Module

_register_custom_attention()
    → _attn_implementation = "custom_sdpa_ring_kv_cache"
    → registers custom_sdpa fn + mask passthrough

replace_with_et_custom_kv_cache()
    → StaticCache  → ETCustomStaticCache  (CustomKVCache per layer)
    → HybridCache  → ETCustomHybridCache  (CustomKVCache + CustomRingKVCache)
    → registers k/v tensors as named module attributes

exportable_module.export()          ← torch.export.export() internally
    → traces full forward → ExportedProgram (ATen IR FX graph)
    → KV cache buffers captured as mutable state

RemoveRedundantTransposes()
    → removes transpose(transpose(x)) pairs from graph

torch.export.export(mutated_gm)
    → re-freezes cleaned graph → final ExportedProgram

return {"model": ExportedProgram}
```
