"""
Verify the structure of a TorchExportableModuleForDecoderOnlyLM export.
Checks: wrapper type, graph inputs/outputs, cache buffers, and inference shape.
"""
import torch
from transformers import AutoModelForCausalLM
from transformers.integrations.executorch import (
    TorchExportableModuleForDecoderOnlyLM,
    TorchExportableModuleWithStaticCache,
    TorchExportableModuleWithHybridCache,
)

MODEL_ID = "Qwen/Qwen3-0.6B"
BATCH = 1
MAX_LEN = 128

# 1. Load & wrap
model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float32, device_map="cpu")
model.eval()
model.generation_config.cache_implementation = "static"
exportable = TorchExportableModuleForDecoderOnlyLM(model, batch_size=BATCH, max_cache_len=MAX_LEN)

# ── Check 1: Which inner wrapper was chosen? ─────────────────────────────────
inner = exportable.model
inner_type = type(inner).__name__
print(f"[1] Inner wrapper: {inner_type}")
assert isinstance(inner, (TorchExportableModuleWithStaticCache, TorchExportableModuleWithHybridCache))

# 2. Export with dynamic seq_len so the runner can handle any seq length (prefill or decode)
input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
cache_pos = torch.arange(3, dtype=torch.long)
seq_dim = torch.export.Dim("seq_len", min=1, max=MAX_LEN)
dynamic_shapes = {
    "input_ids": {1: seq_dim},
    "cache_position": {0: seq_dim},
}
with torch.no_grad():
    ep = exportable.export(
        input_ids=input_ids,
        cache_position=cache_pos,
        dynamic_shapes=dynamic_shapes,
        strict=True,
    )
print(f"[2] Export succeeded: {type(ep).__name__}")

# ── Check 2: Graph inputs match expected forward signature ────────────────────
placeholders = [n for n in ep.graph.nodes if n.op == "placeholder"]
input_names = [n.name for n in placeholders]
print(f"[3] Graph inputs ({len(input_names)}): {input_names}")
assert any("input_ids" in n for n in input_names), "input_ids missing from graph"
assert any("cache_position" in n for n in input_names), "cache_position missing"

# ── Check 3: Verify cache buffers are baked into the exported constants ───────
# KV cache tensors live in ep.constants (not ep.state_dict) after torch.export
constants_keys = list(ep.constants.keys())
cache_keys = [k for k in constants_keys if "key_cache" in k or "value_cache" in k]
print(f"[4] Cache buffers in constants: {len(cache_keys)} (first 3: {cache_keys[:3]})")
assert len(cache_keys) > 0, "No KV cache buffers found — static cache not baked in"

# Verify a cache buffer has the expected shape [batch, heads, max_len, head_dim]
sample = ep.constants[cache_keys[0]]
assert isinstance(sample, torch.Tensor), f"expected Tensor, got {type(sample)}"
print(f"    sample shape: {tuple(sample.shape)}  (expect batch={BATCH}, seq<={MAX_LEN})")
assert sample.shape[0] == BATCH, f"batch dim mismatch: {sample.shape[0]} != {BATCH}"
assert sample.shape[2] == MAX_LEN, f"max_cache_len mismatch: {sample.shape[2]} != {MAX_LEN}"

# ── Check 4: Single output (logits) ──────────────────────────────────────────
outputs = [n for n in ep.graph.nodes if n.op == "output"]
print(f"[5] Output nodes: {len(outputs)}")

# ── Check 5: Run inference and verify output shape ────────────────────────────
runner = ep.module()
token = torch.tensor([[42]], dtype=torch.long)
pos   = torch.tensor([0], dtype=torch.long)
logits = runner(input_ids=token, cache_position=pos)
vocab_size = model.config.vocab_size
print(f"[6] Inference output shape: {tuple(logits.shape)}  (expect [1, 1, {vocab_size}])")
assert logits.shape == (BATCH, 1, vocab_size), f"unexpected logits shape: {logits.shape}"

print("\nAll checks passed.")
