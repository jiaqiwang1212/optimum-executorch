"""
Export a decoder-only LM and dump the full ATen IR to stdout.

Usage:
    uv run dump_aten_ir.py
    uv run dump_aten_ir.py 2>/dev/null          # suppress transformers warnings
    uv run dump_aten_ir.py | tee aten_ir.txt    # save to file
    uv run dump_aten_ir.py 2>/dev/null | tee aten_ir.txt
"""

import torch
from transformers import AutoModelForCausalLM
from transformers.integrations.executorch import TorchExportableModuleForDecoderOnlyLM

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_CACHE_LEN = 512
BATCH_SIZE = 1

# ── 1. Load model ────────────────────────────────────────────────────────────
print(f"Loading {MODEL_ID} ...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    device_map="cpu",
)
model.eval()
model.generation_config.cache_implementation = "static"

# ── 2. Export ────────────────────────────────────────────────────────────────
exportable = TorchExportableModuleForDecoderOnlyLM(
    model, batch_size=BATCH_SIZE, max_cache_len=MAX_CACHE_LEN
)

input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
cache_position = torch.arange(input_ids.shape[-1], dtype=torch.long)
seq_dim = torch.export.Dim("seq_len", min=1, max=MAX_CACHE_LEN)
dynamic_shapes = {
    "input_ids": {1: seq_dim},
    "cache_position": {0: seq_dim},
}

print("Exporting ...", flush=True)
with torch.no_grad():
    ep: torch.export.ExportedProgram = exportable.export(
        input_ids=input_ids,
        cache_position=cache_position,
        dynamic_shapes=dynamic_shapes,
        strict=True,
    )
print("Export done.\n", flush=True)

# ── 3. Dump full ATen IR ─────────────────────────────────────────────────────
graph = ep.graph
nodes = list(graph.nodes)

print("=" * 70)
print(f"FULL ATen IR  —  {len(nodes)} nodes  ({MODEL_ID})")
print("=" * 70)

for i, node in enumerate(nodes):
    op = node.op
    if op == "placeholder":
        meta = node.meta.get("val", None)
        shape = tuple(meta.shape) if hasattr(meta, "shape") else "?"
        dtype = meta.dtype if hasattr(meta, "dtype") else "?"
        print(f"[{i:4d}] INPUT     {node.name:40s}  shape={shape}  dtype={dtype}")
    elif op == "get_attr":
        print(f"[{i:4d}] PARAM     {node.name}")
    elif op == "call_function":
        # args summary: just shapes of tensor args
        arg_shapes = []
        for a in node.args:
            if isinstance(a, torch.fx.Node):
                v = a.meta.get("val", None)
                if hasattr(v, "shape"):
                    arg_shapes.append(str(tuple(v.shape)))
                else:
                    arg_shapes.append(a.name)
        out_meta = node.meta.get("val", None)
        if hasattr(out_meta, "shape"):
            out_shape = f"→ {tuple(out_meta.shape)}"
        elif isinstance(out_meta, (list, tuple)):
            out_shape = f"→ [{len(out_meta)} tensors]"
        else:
            out_shape = ""
        print(f"[{i:4d}] OP        {str(node.target):<55s}  args={arg_shapes}  {out_shape}")
    elif op == "output":
        print(f"[{i:4d}] OUTPUT    {node.name}")
    else:
        print(f"[{i:4d}] {op.upper():<10s} {node.name}")

# ── 4. Op frequency table ────────────────────────────────────────────────────
print("\n" + "=" * 70)
print("Op frequency (call_function only)")
print("=" * 70)
op_counts: dict[str, int] = {}
for node in nodes:
    if node.op == "call_function":
        k = str(node.target)
        op_counts[k] = op_counts.get(k, 0) + 1

for op, count in sorted(op_counts.items(), key=lambda x: -x[1]):
    print(f"  {count:4d}x  {op}")

print("\n" + "=" * 70)
print(f"Total nodes        : {len(nodes)}")
print(f"call_function nodes: {sum(op_counts.values())}")
print(f"Unique ops         : {len(op_counts)}")
print("=" * 70)
print(ep.graph)