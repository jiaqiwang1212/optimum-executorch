import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.integrations.executorch import TorchExportableModuleForDecoderOnlyLM

# ── 1. Load a small decoder-only model ──────────────────────────────────────
model_id = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float32,
    device_map="cpu",
)
model.eval()
model.generation_config.cache_implementation = "static"
print(f"Loaded model: {model_id}")

# ── 2. Wrap in the exportable module ────────────────────────────────────────
exportable = TorchExportableModuleForDecoderOnlyLM(model, batch_size=1, max_cache_len=512)
print(f"Wrapped in exportable module: {type(exportable.model).__name__}")

# ── 3. Export to a torch.export.ExportedProgram ──────────────────────────────
input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
cache_position = torch.arange(input_ids.shape[-1], dtype=torch.long)

dynamic_shapes = {
    "input_ids": {1: torch.export.Dim("seq_len", min=1, max=512)},
    "cache_position": {0: torch.export.Dim("seq_len", min=1, max=512)},
}

print("Exporting with torch.export ...")
with torch.no_grad():
    exported = exportable.export(
        input_ids=input_ids,
        cache_position=cache_position,
        dynamic_shapes=dynamic_shapes,
        strict=True,
    )
print("Export successful!")

# ── 4. Dump ATen IR ──────────────────────────────────────────────────────────
def dump_aten_ir(ep: torch.export.ExportedProgram, max_nodes: int = 30) -> None:
    """Print a summary of the ATen IR graph."""
    graph = ep.graph
    nodes = list(graph.nodes)

    # Count ops by category
    op_counts: dict[str, int] = {}
    for node in nodes:
        if node.op == "call_function":
            name = str(node.target)
            op_counts[name] = op_counts.get(name, 0) + 1

    print(f"\n{'─'*60}")
    print(f"ATen IR summary — {len(nodes)} total nodes")
    print(f"{'─'*60}")

    # Print first max_nodes nodes
    print(f"\nFirst {min(max_nodes, len(nodes))} nodes:")
    for node in nodes[:max_nodes]:
        if node.op == "call_function":
            label = f"  call  {node.target}"
        elif node.op == "placeholder":
            label = f"  input  {node.name}: {node.type}"
        elif node.op == "output":
            label = f"  output {node.name}"
        elif node.op == "get_attr":
            label = f"  param  {node.name}"
        else:
            label = f"  {node.op}  {node.name}"
        print(label)

    if len(nodes) > max_nodes:
        print(f"  ... ({len(nodes) - max_nodes} more nodes)")

    # Top-10 most frequent ops
    print(f"\nTop ops (by frequency):")
    for op, count in sorted(op_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {count:3d}x  {op}")
    print(f"{'─'*60}\n")

dump_aten_ir(exported)

# ── 5. Run inference through the exported module ────────────────────────────
runner = exported.module()

token = torch.tensor([[tokenizer.encode("Hello")[0]]], dtype=torch.long)
pos   = torch.tensor([0], dtype=torch.long)
logits = runner(input_ids=token, cache_position=pos)
next_token_id = logits.argmax(dim=-1).item()
print(f"Next token after 'Hello': {tokenizer.decode([next_token_id])!r}")

# ── 5. Generate text using the built-in helper ───────────────────────────────
print("\nGenerating text ...")
text = TorchExportableModuleForDecoderOnlyLM.generate(
    exported_program=exported,
    tokenizer=tokenizer,
    prompt="Hello, my name is",
    max_new_tokens=20,
    do_sample=False,
    device="cpu",
)
print(f"Generated: {text!r}")
