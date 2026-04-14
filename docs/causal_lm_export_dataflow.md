# Causal LM Export Dataflow: `AutoModelForCausalLM` → `.pte`

## Overview

This document traces the complete dataflow for exporting a causal language model
from a HuggingFace `AutoModelForCausalLM` instance to a runnable ExecuTorch `.pte` binary.

---

## Phase 1: Model Loading

**Code:** `optimum/exporters/executorch/tasks/causal_lm.py` — `load_causal_lm_model()`

```python
from transformers import AutoModelForCausalLM, GenerationConfig

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    attn_implementation="custom_sdpa",   # registers ExecuTorch-compatible attention
    generation_config=GenerationConfig(
        use_cache=True,
        cache_implementation="static",   # static (not dynamic) KV cache
        max_length=2048,
        cache_config={"batch_size": 1, "max_cache_len": 2048},
    ),
)
```

Optionally, apply quantization before wrapping:

```python
from optimum.exporters.executorch.quantization import quantize_model_

quantize_model_(model, qlinear_config="8da4w", qembedding_config="8w")
# weights replaced with quantized TorchAO tensors
```

---

## Phase 2: Wrap for Export

**Code:** `optimum/exporters/executorch/integrations.py` — `CausalLMExportableModule`

```python
from optimum.exporters.executorch.integrations import CausalLMExportableModule

exportable = CausalLMExportableModule(
    model,
    max_seq_len=2048,
    use_custom_kv_cache=True,
    use_custom_sdpa=True,
)
```

`CausalLMExportableModule.__init__` does:

1. **`save_config_to_constant_methods()`** — captures `bos_id`, `eos_id`, `vocab_size`,
   `max_seq_len`, `dtype` as a metadata dict to be baked into the `.pte` binary later.

When `.export()` is called by the recipe, it:

2. **Wraps in `TorchExportableModuleForDecoderOnlyLM`** (from `transformers`) — normalizes
   the `forward()` signature to `(input_ids, cache_position)`.

3. **`_register_custom_attention()`** — sets
   `model.config._attn_implementation = "custom_sdpa_ring_kv_cache"` and registers
   the custom SDPA function and mask passthrough into Transformers'
   `AttentionInterface` / `AttentionMaskInterface` registries.

4. **`replace_with_et_custom_kv_cache()`** *(if `use_custom_kv_cache=True`)* — swaps
   HuggingFace's `DynamicCache`/`StaticCache` with `ETCustomStaticCache`, a
   pre-allocated fixed-size buffer compatible with `torch.export` constraints.

5. **`_prepare_export_inputs()`** — constructs example inputs and dynamic shape specs:
   ```python
   example_input_ids      = torch.zeros((1, 3), dtype=torch.long)
   example_cache_position = torch.arange(3, dtype=torch.long)
   dynamic_shapes = {
       "input_ids":      {1: Dim("seq_length_dim", max=2047)},
       "cache_position": {0: Dim("seq_length_dim", max=2047)},
   }
   ```

6. **`torch.export.export()`** — traces the full model into a pure ATen FX graph
   (`ExportedProgram`). No Python, no control flow — a static computation graph.

7. **`RemoveRedundantTransposes` pass** — cleans up back-to-back transpose ops
   introduced by the KV cache update path.

8. **Re-export** — freezes the cleaned graph into a final `ExportedProgram`.

**Output:** `Dict{"model": ExportedProgram}`

---

## Phase 3: Lower to ExecuTorch

**Code:** `optimum/exporters/executorch/recipes/xnnpack.py` — `_lower_to_executorch()`

```python
from executorch.exir import to_edge_transform_and_lower, EdgeCompileConfig, ExecutorchBackendConfig
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.exir.passes import MemoryPlanningPass

et_prog = to_edge_transform_and_lower(
    exported_programs,
    partitioner=[XnnpackPartitioner()],
    compile_config=EdgeCompileConfig(
        _check_ir_validity=False,
        _skip_dim_order=True,
    ),
    constant_methods=metadata,           # bakes bos_id, eos_id, etc. into binary
    transform_passes=[
        RemovePaddingIdxEmbeddingPass()  # strips unsupported padding_idx from embedding ops
    ],
)
```

This step:

- Converts **ATen IR → Edge IR** (ExecuTorch's restricted op dialect).
- **`XnnpackPartitioner`** scans the graph, marks ops that can run on XNNPACK
  (matmuls, convolutions, etc.), and wraps them in a `LoweredBackendModule` delegate
  blob. Remaining ops stay as portable CPU fallback.
- **`constant_methods`** encodes model config values as static methods readable at
  runtime without a separate config file.
- **`RemovePaddingIdxEmbeddingPass`** removes the `padding_idx` argument from
  `aten.embedding` nodes, which ExecuTorch's Edge dialect does not support.

Then finalize the binary:

```python
et_prog = et_prog.to_executorch(
    config=ExecutorchBackendConfig(
        extract_delegate_segments=True,       # separates delegate blobs from graph
        memory_planning_pass=MemoryPlanningPass(alloc_graph_input=False),
        do_quant_fusion_and_const_prop=True,  # folds quantization constants
    )
)
```

**Output:** `ExecutorchProgram` (flatbuffer binary in memory)

---

## Phase 4: Serialize to Disk

**Code:** `optimum/exporters/executorch/convert.py` — `export_to_executorch()`

```python
with open("output/model.pte", "wb") as f:
    prog.write_to_file(f)

prog.write_tensor_data_to_file("output/")  # external weight files if any
```

**Output:** `output/model.pte` ✓

---

## Phase 5: Runtime Loading & Inference

**Code:** `optimum/executorch/modeling.py` — `ExecuTorchModelForCausalLM`

```python
from optimum.executorch import ExecuTorchModelForCausalLM
from transformers import AutoTokenizer

model = ExecuTorchModelForCausalLM.from_pretrained("output/")
tokenizer = AutoTokenizer.from_pretrained(model_id)

output = model.text_generation(tokenizer=tokenizer, prompt="Once upon a time")
```

Internally:

1. **`_load_for_executorch("model.pte")`** — ExecuTorch pybindings load the binary
   into a C++ `ExecuTorchModule`.
2. **`__init__`** — queries metadata baked in Phase 3 via `model.run_method(...)`:
   `max_cache_size`, `bos_token_id`, `eos_token_ids`, `vocab_size`, `dtype`, etc.
3. **`forward(input_ids, cache_position)`** — calls
   `self.model.forward((input_ids, cache_position))[0]`, dispatching into the C++
   runtime. KV cache state lives inside the runtime and is mutated in-place.
4. **`generate(prompt_tokens)`** — Python autoregressive loop:
   - **Prefill:** feeds entire prompt at once (parallel) if model was exported with
     dynamic shapes; otherwise feeds one token at a time (sequential, legacy).
   - **Decode:** calls `forward()` one token at a time until `eos_token_ids` or
     `max_seq_len` is reached. Uses greedy decoding (`argmax`).

---

## State Transitions Summary

| Stage | Representation | Location |
|---|---|---|
| After `from_pretrained` | Eager `torch.nn.Module`, Python | CPU memory |
| After `quantize_model_` | Same module, TorchAO quantized weights | CPU memory |
| After `torch.export` | `ExportedProgram` — pure ATen FX graph | CPU memory |
| After `to_edge_transform_and_lower` | Edge IR + XNNPACK delegate blobs | CPU memory |
| After `to_executorch` | `ExecutorchProgram` — flatbuffer in memory | CPU memory |
| After `write_to_file` | `model.pte` binary | Disk |
| After `_load_for_executorch` | `ExecuTorchModule` — C++ runtime object | CPU memory |

---

## Full Pipeline Diagram

```
AutoModelForCausalLM.from_pretrained()
        │  tasks/causal_lm.py
        ▼
quantize_model_()  [optional]
        │
        ▼
CausalLMExportableModule(model)
        │  integrations.py
        ├── save_config_to_constant_methods()   → metadata dict
        ├── register custom_sdpa attention
        ├── replace_with_et_custom_kv_cache()
        └── _prepare_export_inputs()
        │
        ▼
torch.export.export()
        │  ATen FX graph (ExportedProgram)
        ▼
RemoveRedundantTransposes pass
        │
        ▼
to_edge_transform_and_lower()          executorch.exir
        │  + XnnpackPartitioner
        │  + RemovePaddingIdxEmbeddingPass
        │  + constant_methods (metadata)
        ▼
EdgeProgramManager
        │
        ▼
.to_executorch()
        │  + MemoryPlanningPass
        │  + quant fusion & const prop
        ▼
ExecutorchProgram
        │
        ▼
prog.write_to_file()
        │
        ▼
model.pte  ← on disk

        │
        ▼  [inference time]
_load_for_executorch("model.pte")      executorch pybindings
        │
        ▼
ExecuTorchModule (C++)
        │
        ▼
ExecuTorchModelForCausalLM
        │  modeling.py
        ├── __init__: reads metadata from .pte via run_method()
        ├── forward(input_ids, cache_position)  → logits
        └── generate(prompt_tokens)  → token list
```
