"""
Demonstrates the difference between use_custom_sdpa=False and use_custom_sdpa=True
when exporting a decoder-only LM with CausalLMExportableModule.

use_custom_sdpa=False  →  standard torch SDPA kernel in the exported graph
use_custom_sdpa=True   →  custom ExecuTorch SDPA kernel (custom_sdpa_with_start_pos_forward)
                          that handles the static-cache position offset natively
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from optimum.exporters.executorch.integrations import CausalLMExportableModule
import optimum.exporters.executorch.convert  # registers "custom_sdpa" in AttentionInterface as a side effect

MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_SEQ_LEN = 4096


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
        device_map="cpu",
    )
    model.eval()
    model.generation_config.cache_implementation = "static"
    model.generation_config.cache_config = {"batch_size": 1, "max_cache_len": MAX_SEQ_LEN}
    return model, tokenizer


def dump_aten_ir(ep: torch.export.ExportedProgram, label: str, max_nodes: int = 20) -> None:
    """Print a summary of the ATen IR graph."""
    nodes = list(ep.graph.nodes)
    op_counts: dict[str, int] = {}
    for node in nodes:
        if node.op == "call_function":
            name = str(node.target)
            op_counts[name] = op_counts.get(name, 0) + 1

    print(f"\n{'─'*60}")
    print(f"ATen IR [{label}] — {len(nodes)} total nodes")
    print(f"{'─'*60}")
    print(f"First {min(max_nodes, len(nodes))} nodes:")
    for node in nodes[:max_nodes]:
        if node.op == "call_function":
            print(f"  call   {node.target}")
        elif node.op == "placeholder":
            print(f"  input  {node.name}")
        elif node.op == "output":
            print(f"  output {node.name}")
        else:
            print(f"  {node.op:8s} {node.name}")
    if len(nodes) > max_nodes:
        print(f"  ... ({len(nodes) - max_nodes} more nodes)")
    print(f"\nTop ops:")
    for op, count in sorted(op_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"  {count:3d}x  {op}")
    print(f"{'─'*60}")


def count_sdpa_ops(exported_program: torch.export.ExportedProgram) -> dict:
    """Count attention-related ops in the exported graph."""
    counts = {}
    for node in exported_program.graph.nodes:
        if node.op == "call_function":
            name = str(node.target)
            if any(kw in name for kw in ("scaled_dot_product", "custom_sdpa", "sdpa")):
                counts[name] = counts.get(name, 0) + 1
    return counts


# ── Load model once, export twice ───────────────────────────────────────────
print(f"Loading {MODEL_ID} ...")
model, tokenizer = load_model()

# ── Export 1: use_custom_sdpa=False (default) ────────────────────────────────
print("\n=== Export WITHOUT custom SDPA (use_custom_sdpa=False) ===")
recipe_default = CausalLMExportableModule(
    model,
    max_seq_len=MAX_SEQ_LEN,
    use_custom_sdpa=False,
)
print(f"_attn_implementation before export: {model.config._attn_implementation!r}")

exported_default = recipe_default.export()
ep_default = exported_default["model"]

attn_impl_default = model.config._attn_implementation
print(f"_attn_implementation after export:  {attn_impl_default!r}")

ops_default = count_sdpa_ops(ep_default)
print(f"SDPA ops in graph: {ops_default or '(none found by name — wrapped in subgraph)'}")
dump_aten_ir(ep_default, label="use_custom_sdpa=False")

# ── Export 2: use_custom_sdpa=True ───────────────────────────────────────────
# Reload model so config is fresh
model2, _ = load_model()

print("\n=== Export WITH custom SDPA (use_custom_sdpa=True) ===")
recipe_custom = CausalLMExportableModule(
    model2,
    max_seq_len=MAX_SEQ_LEN,
    use_custom_sdpa=True,
)
print(f"_attn_implementation before export: {model2.config._attn_implementation!r}")

exported_custom = recipe_custom.export()
ep_custom = exported_custom["model"]

attn_impl_custom = model2.config._attn_implementation
print(f"_attn_implementation after export:  {attn_impl_custom!r}")

ops_custom = count_sdpa_ops(ep_custom)
print(f"SDPA ops in graph: {ops_custom or '(none found by name — wrapped in subgraph)'}")
dump_aten_ir(ep_custom, label="use_custom_sdpa=True")

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n=== Summary ===")
print(f"Default graph nodes : {len(list(ep_default.graph.nodes))}")
print(f"Custom  graph nodes : {len(list(ep_custom.graph.nodes))}")
print()
print("Default SDPA ops:", ops_default)
print("Custom  SDPA ops:", ops_custom)
print()
print("What changes:")
print("  use_custom_sdpa=False → _attn_implementation stays as model default (e.g. 'sdpa')")
print("                          torch.ops.aten.scaled_dot_product_attention is traced into graph")
print("                          attention mask is built by the standard AttentionMaskInterface")
print()
print("  use_custom_sdpa=True  → _attn_implementation is patched to 'custom_sdpa' before tracing")
print("                          custom_sdpa_with_start_pos_forward is traced instead")
print("                          it accepts a start_pos offset so ExecuTorch runner can pass")
print("                          the current cache position without re-creating the mask")
print("                          RemoveRedundantTransposes pass also runs to clean up KV ops")
