"""
Compare two export approaches for a decoder-only LM:
  A) Direct torch.export on the raw PreTrainedModel
  B) torch.export via TorchExportableModuleForDecoderOnlyLM wrapper

Run with: uv run python compare_export.py
"""
import torch
from transformers import AutoModelForCausalLM
from transformers.integrations.executorch import TorchExportableModuleForDecoderOnlyLM

MODEL_ID = "Qwen/Qwen3-0.6B"
BATCH = 1
MAX_LEN = 128

print(f"Loading {MODEL_ID} ...")
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, device_map="cpu")
model.eval()

# ─────────────────────────────────────────────────────────────────────────────
# Approach A: Direct export of the raw PreTrainedModel
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Approach A: Direct torch.export on raw PreTrainedModel")
print("=" * 60)

input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
attention_mask = torch.ones_like(input_ids)

try:
    with torch.no_grad():
        ep_direct = torch.export.export(
            model,
            args=(),
            kwargs={"input_ids": input_ids, "attention_mask": attention_mask},
            strict=True,
        )
    print("Export succeeded (unexpected)")
except Exception as e:
    print(f"Export FAILED (expected):\n  {type(e).__name__}: {e}")

print("""
Why it fails:
  - PreTrainedModel.forward has many optional/dynamic args (past_key_values,
    attention_mask shape changes, etc.) that torch.export cannot trace.
  - The KV cache (past_key_values) grows each step — dynamic allocation
    is not traceable as a static graph.
  - Data-dependent control flow (e.g. cache None checks) breaks the tracer.
""")

# ─────────────────────────────────────────────────────────────────────────────
# Approach B: Export via TorchExportableModuleForDecoderOnlyLM
# ─────────────────────────────────────────────────────────────────────────────
print("=" * 60)
print("Approach B: Export via TorchExportableModuleForDecoderOnlyLM")
print("=" * 60)

model.generation_config.cache_implementation = "static"
exportable = TorchExportableModuleForDecoderOnlyLM(model, batch_size=BATCH, max_cache_len=MAX_LEN)
print(f"Inner wrapper chosen: {type(exportable.model).__name__}")

seq_dim = torch.export.Dim("seq_len", min=1, max=MAX_LEN)
dynamic_shapes = {
    "input_ids":      {1: seq_dim},
    "cache_position": {0: seq_dim},
}

with torch.no_grad():
    ep = exportable.export(
        input_ids=input_ids,
        cache_position=torch.arange(3, dtype=torch.long),
        dynamic_shapes=dynamic_shapes,
        strict=True,
    )
print(f"Export succeeded: {type(ep).__name__}")

# ─────────────────────────────────────────────────────────────────────────────
# Side-by-side comparison
# ─────────────────────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Side-by-side comparison")
print("=" * 60)

user_inputs = [n.name for n in ep.graph.nodes
               if n.op == "placeholder" and n.name in ("input_ids", "cache_position")]
cache_keys = [k for k in ep.constants if "key_cache" in k or "value_cache" in k]
outputs = [n for n in ep.graph.nodes if n.op == "output"]
total_nodes = sum(1 for n in ep.graph.nodes if n.op == "call_function")

print(f"""
┌─────────────────────────┬──────────────────────────┬──────────────────────────────────┐
│                         │ Direct export            │ Via wrapper                      │
├─────────────────────────┼──────────────────────────┼──────────────────────────────────┤
│ Succeeds                │ No                       │ Yes                              │
│ User-facing inputs      │ input_ids, attn_mask,    │ {str(user_inputs):<32s} │
│                         │ past_key_values, …       │                                  │
│ KV cache handling       │ Dynamic list, grows      │ Pre-allocated static buffer      │
│                         │ each step                │ (baked into constants)           │
│ Cache buffers           │ None (not traceable)     │ {len(cache_keys)} tensors in ep.constants   │
│ Output nodes            │ —                        │ {len(outputs)} (logits only)                │
│ ATen ops in graph       │ —                        │ {total_nodes} nodes                       │
│ Dynamic seq_len         │ —                        │ Yes (via dynamic_shapes)         │
│ ExecuTorch compatible   │ No                       │ Yes                              │
└─────────────────────────┴──────────────────────────┴──────────────────────────────────┘
""")

# ─────────────────────────────────────────────────────────────────────────────
# Verify inference works with the wrapped export
# ─────────────────────────────────────────────────────────────────────────────
print("Verifying inference on exported program ...")
runner = ep.module()

# prefill
prefill_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
prefill_pos = torch.arange(3, dtype=torch.long)
logits_prefill = runner(input_ids=prefill_ids, cache_position=prefill_pos)
print(f"  prefill logits shape : {tuple(logits_prefill.shape)}")

# decode step
decode_id = torch.tensor([[logits_prefill[:, -1].argmax(-1).item()]], dtype=torch.long)
decode_pos = torch.tensor([3], dtype=torch.long)
logits_decode = runner(input_ids=decode_id, cache_position=decode_pos)
print(f"  decode  logits shape : {tuple(logits_decode.shape)}")

print("\nDone.")
