# From `AutoModelForCausalLM` to `ExportedProgram`

This document traces every step between loading a HuggingFace causal LM and
producing the `ExportedProgram` (ATen IR FX graph) that the ExecuTorch lowering
pipeline consumes.

---

## Step 1 — Load Eager Model

**File:** `optimum/exporters/executorch/tasks/causal_lm.py`  
**Function:** `load_causal_lm_model()`

```python
eager_model = AutoModelForCausalLM.from_pretrained(
    model_name_or_path,
    attn_implementation="custom_sdpa",   # ExecuTorch-compatible attention
    generation_config=GenerationConfig(
        use_cache=True,
        cache_implementation="static",   # static (not dynamic) KV cache
        max_length=2048,
        cache_config={"batch_size": 1, "max_cache_len": 2048},
    ),
)
```

**Result:** A normal PyTorch model with weights loaded, running in Python.

---

## Step 2 — Quantize (optional)

**File:** `optimum/exporters/executorch/tasks/causal_lm.py`  
**Function:** `quantize_model_()`

```python
quantize_model_(
    eager_model,
    qlinear_config="8da4w",      # 8-bit dynamic activation, 4-bit weight
    qembedding_config="8w",      # 8-bit weight-only embeddings
)
```

**Result:** `nn.Linear` and embedding weight tensors replaced with TorchAO
quantized tensor subclasses. Model structure is otherwise unchanged.

---

## Step 3 — Wrap in `CausalLMExportableModule`

**File:** `optimum/exporters/executorch/tasks/causal_lm.py`  
**Class:** `optimum/exporters/executorch/integrations.py`

```python
return CausalLMExportableModule(
    eager_model,
    max_seq_len=2048,
    use_custom_kv_cache=True,
    use_custom_sdpa=True,
)
```

`__init__` calls `save_config_to_constant_methods()` which captures
`bos_id`, `eos_id`, `vocab_size`, `max_seq_len`, `dtype` as a metadata dict.
This will be baked into the `.pte` binary later so the runtime can read it
without a separate config file.

**Result:** `CausalLMExportableModule` — a `torch.nn.Module` wrapping the eager
model, carrying metadata.

---

## Step 4 — Recipe Calls `.export()`

**File:** `optimum/exporters/executorch/recipes/xnnpack.py`

```python
exported_progs = model.export()   # model is CausalLMExportableModule
```

This triggers `CausalLMExportableModule.export()` in `integrations.py`, which
performs the following sub-steps:

---

### Step 4a — Normalize `forward()` Signature

```python
exportable_module = TorchExportableModuleForDecoderOnlyLM(self.model)
```

`TorchExportableModuleForDecoderOnlyLM` (from `transformers`) wraps the model
so its `forward()` accepts exactly `(input_ids, cache_position)` — the minimal
two-argument signature that `torch.export` requires for a decoder-only LM.

---

### Step 4b — Register Custom Attention

```python
self._register_custom_attention(exportable_module)
# sets: model.config._attn_implementation = "custom_sdpa_ring_kv_cache"
```

Registers ExecuTorch's `custom_sdpa` kernel into Transformers'
`AttentionInterface` registry and sets the model config to use it. Replaces
standard `torch.nn.functional.scaled_dot_product_attention`, which is not
`torch.export`-compatible.

Also registers `sdpa_mask_passthrough` into `AttentionMaskInterface` so
attention masking is handled without dynamic control flow.

---

### Step 4c — Replace KV Cache

```python
replace_with_et_custom_kv_cache(
    exportable_module.model,
    self.model.config,
    self.model.generation_config,
    self.model.dtype,
)
```

Swaps HuggingFace's `StaticCache` with `ETCustomStaticCache` — a
pre-allocated fixed-size buffer with no Python-level dynamism.
`torch.export` cannot trace through dynamic cache resizing, so this
replacement is required.

---

### Step 4d — Prepare Example Inputs and Dynamic Shapes

```python
input_ids      = torch.zeros((1, 3), dtype=torch.long)
cache_position = torch.arange(3, dtype=torch.long)
dynamic_shapes = {
    "input_ids":      {1: Dim("seq_length_dim", max=2047)},
    "cache_position": {0: Dim("seq_length_dim", max=2047)},
}
```

`torch.export` needs concrete example inputs to trace the model. The
`dynamic_shapes` dict tells it which dimensions are variable (sequence
length, dimension index 1 of `input_ids`) vs. fixed (batch size = 1).
This allows the exported program to accept variable-length inputs at
inference time (parallel prefill).

---

### Step 4e — `torch.export.export()`

```python
with torch.no_grad():
    exported_program = exportable_module.export(
        input_ids=input_ids,
        cache_position=cache_position,
        dynamic_shapes=dynamic_shapes,
        strict=False,
    )
```

Traces the entire forward pass — model weights, custom SDPA, static KV cache
updates — into a pure **ATen IR FX graph** (`ExportedProgram`). All Python
control flow is eliminated; what remains is a flat graph of tensor operations
as nodes.

---

### Step 4f — `RemoveRedundantTransposes` Pass + Re-export

```python
from executorch.extension.llm.export.export_passes import RemoveRedundantTransposes

mutated_gm = RemoveRedundantTransposes()(exported_program.module())[0]
exported_program = torch.export.export(
    mutated_gm,
    args=(),
    kwargs={"input_ids": input_ids, "cache_position": cache_position},
    dynamic_shapes=dynamic_shapes,
    strict=False,
)
```

The KV cache update path introduces back-to-back transpose operations that
cancel each other out. This pass removes them from the FX graph, then
re-traces to produce a clean, frozen `ExportedProgram`.

---

## Result

```python
exported_progs = {"model": ExportedProgram}
```

Back in `xnnpack.py`, `exported_programs` is this dict. The `ExportedProgram`
is a pure ATen graph with:
- No Python runtime dependency
- No dynamic control flow
- Static KV cache as pre-allocated buffers
- `custom_sdpa` as the attention kernel
- Variable sequence length encoded as a symbolic dimension

It is now ready for ExecuTorch lowering via `to_edge_transform_and_lower()`.

---

## Full Chain

```
AutoModelForCausalLM.from_pretrained()
        │  tasks/causal_lm.py
        │  weights loaded, Python model
        ▼
quantize_model_()                          [optional]
        │  weights → TorchAO quantized tensors
        ▼
CausalLMExportableModule(model)
        │  integrations.py
        │  metadata captured (bos/eos/vocab/max_seq_len)
        ▼
TorchExportableModuleForDecoderOnlyLM      [inside .export()]
        │  forward() normalized to (input_ids, cache_position)
        ▼
_register_custom_attention()
        │  custom_sdpa kernel registered
        │  _attn_implementation = "custom_sdpa_ring_kv_cache"
        ▼
replace_with_et_custom_kv_cache()
        │  StaticCache → ETCustomStaticCache
        ▼
torch.export.export()
        │  full forward traced → ATen FX graph
        ▼
RemoveRedundantTransposes pass
        │  back-to-back transposes removed
        ▼
re-export (freeze cleaned graph)
        │
        ▼
exported_programs = {"model": ExportedProgram}
```
