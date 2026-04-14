"""
Export a decoder-only LM, then fuse the decomposed RMSNorm pattern
(pow → mean → add → rsqrt → mul → cast → mul) into a single custom op.

Usage:
    uv run fuse_rms_norm.py
    uv run fuse_rms_norm.py 2>/dev/null | tee fused_ir.txt
"""

import torch
from transformers import AutoModelForCausalLM
from transformers.integrations.executorch import TorchExportableModuleForDecoderOnlyLM

# ── Config ───────────────────────────────────────────────────────────────────
MODEL_ID = "Qwen/Qwen3-0.6B"
MAX_CACHE_LEN = 512
BATCH_SIZE = 1




# ── 2. Pattern matching helpers ───────────────────────────────────────────────
# ── 1. Register custom op ─────────────────────────────────────────────────────
@torch.library.custom_op("rms_norm_fuse::rms_norm", mutates_args=())
def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Reference implementation (used in eager / re-export)."""
    h = x.to(torch.float32)
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return weight * h.to(x.dtype)


# @_rms_norm.register_fake
# def _rms_norm_fake(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
#     return torch.empty_like(x)_ASSERT_OP = torch.ops.aten._assert_tensor_metadata.default


def _is(node, target) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target == target
    )


def _real_users(node: torch.fx.Node) -> list:
    """Users excluding _assert_tensor_metadata noise."""
    return [u for u in node.users if u.target != _ASSERT_OP]


def _match(rsqrt_node: torch.fx.Node):
    """
    Try to match the full RMSNorm pattern anchored at rsqrt_node.

    Expected DAG:
        original_input
            └─ cast_in = to.dtype(original_input, float32)   [optional]
                  ├─ pow_node  = pow(cast_in, 2)
                  │     └─ mean_node = mean(pow_node, [-1], keepdim=True)
                  │           └─ add_node  = add(mean_node, eps)
                  │                 └─ rsqrt_node = rsqrt(add_node)
                  └─ mul1_node = mul(cast_in, rsqrt_node)
                        └─ cast_out = to.dtype(mul1_node, original_dtype)  [optional]
                              └─ mul2_node = mul(weight, cast_out)  ← OUTPUT

    Returns (original_input, weight_node, eps_float, mul2_node, nodes_to_erase)
    or None if the pattern doesn't match.
    """
    # ── rsqrt ← add ← mean ← pow ──────────────────────────────────────────
    if not _is(rsqrt_node, torch.ops.aten.rsqrt.default):
        return None

    add_node = rsqrt_node.args[0]
    if not isinstance(add_node, torch.fx.Node):
        return None
    if add_node.target not in (torch.ops.aten.add.Tensor, torch.ops.aten.add.Scalar):
        return None

    mean_node = add_node.args[0]
    if not _is(mean_node, torch.ops.aten.mean.dim):
        return None
    # must be keepdim=True
    if len(mean_node.args) < 3 or not mean_node.args[2]:
        return None

    pow_node = mean_node.args[0]
    if not _is(pow_node, torch.ops.aten.pow.Tensor_Scalar):
        return None
    if pow_node.args[1] != 2:
        return None

    # ── extract eps ────────────────────────────────────────────────────────
    eps_arg = add_node.args[1]
    if isinstance(eps_arg, (float, int)):
        eps = float(eps_arg)
    elif isinstance(eps_arg, torch.fx.Node):
        v = eps_arg.meta.get("val", None)
        if v is not None and isinstance(v, torch.Tensor) and v.numel() == 1:
            eps = float(v.item())
        else:
            return None
    else:
        return None

    # ── cast_in (optional to.dtype cast to float32) ────────────────────────
    pow_input = pow_node.args[0]
    to_dtype_ops = (torch.ops.aten.to.dtype, torch.ops.aten._to_copy.default)
    if isinstance(pow_input, torch.fx.Node) and pow_input.target in to_dtype_ops:
        cast_in = pow_input
        original_input = cast_in.args[0]
    else:
        cast_in = None
        original_input = pow_input

    norm_input = cast_in if cast_in is not None else original_input

    # ── mul1 = norm_input * rsqrt ──────────────────────────────────────────
    mul1_node = None
    for user in rsqrt_node.users:
        if not _is(user, torch.ops.aten.mul.Tensor):
            continue
        a0, a1 = user.args[0], user.args[1]
        if (a0 is norm_input and a1 is rsqrt_node) or (a1 is norm_input and a0 is rsqrt_node):
            mul1_node = user
            break
    if mul1_node is None:
        return None

    # ── cast_out (optional) then mul2 = weight * cast_out ─────────────────
    real = _real_users(mul1_node)
    if not real:
        return None

    cast_out = None
    if isinstance(real[0], torch.fx.Node) and real[0].target in to_dtype_ops:
        cast_out = real[0]
        real2 = _real_users(cast_out)
        if not real2:
            return None
        mul2_candidate = real2[0]
        mul2_input = cast_out
    else:
        mul2_candidate = real[0]
        mul2_input = mul1_node

    if not _is(mul2_candidate, torch.ops.aten.mul.Tensor):
        return None
    mul2_node = mul2_candidate

    a0, a1 = mul2_node.args[0], mul2_node.args[1]
    if a0 is mul2_input:
        weight_node = a1
    elif a1 is mul2_input:
        weight_node = a0
    else:
        return None

    to_erase = {pow_node, mean_node, add_node, rsqrt_node, mul1_node, mul2_node}
    if cast_in is not None:
        to_erase.add(cast_in)
    if cast_out is not None:
        to_erase.add(cast_out)

    return original_input, weight_node, eps, mul2_node, to_erase


# ── 3. Fusion pass ────────────────────────────────────────────────────────────
def fuse_rms_norm(ep: torch.export.ExportedProgram) -> int:
    """
    In-place graph pass: replaces every matched RMSNorm subgraph with
    rms_norm_fuse::rms_norm.  Returns the number of fusions performed.
    """
    graph: torch.fx.Graph = ep.graph_module.graph

    # Snapshot rsqrt nodes (list may shrink as we mutate)
    rsqrt_nodes = [
        n for n in graph.nodes
        if n.op == "call_function" and n.target == torch.ops.aten.rsqrt.default
    ]

    replaced = 0
    for rsqrt_node in rsqrt_nodes:
        m = _match(rsqrt_node)
        if m is None:
            continue

        original_input, weight_node, eps, mul2_node, to_erase = m

        # Insert fused op just before the output node it replaces
        with graph.inserting_before(mul2_node):
            fused = graph.call_function(
                torch.ops.rms_norm_fuse.rms_norm,
                args=(original_input, weight_node, eps),
            )
            fused.meta = mul2_node.meta.copy()

        mul2_node.replace_all_uses_with(fused)

        # Remove _assert_tensor_metadata nodes that consume intermediates
        for node in list(graph.nodes):
            if node.op == "call_function" and node.target == _ASSERT_OP:
                if any(isinstance(a, torch.fx.Node) and a in to_erase for a in node.args):
                    graph.erase_node(node)

        # Erase intermediates back-to-front (children before parents)
        for node in reversed(list(graph.nodes)):
            if node in to_erase:
                if not node.users:
                    graph.erase_node(node)

        replaced += 1

    graph.eliminate_dead_code()
    graph.lint()
    ep.graph_module.recompile()
    return replaced


# ── 4. Export ─────────────────────────────────────────────────────────────────
print(f"Loading {MODEL_ID} ...", flush=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID, torch_dtype=torch.float32, device_map="cpu"
)
model.eval()
model.generation_config.cache_implementation = "static"

exportable = TorchExportableModuleForDecoderOnlyLM(
    model, batch_size=BATCH_SIZE, max_cache_len=MAX_CACHE_LEN
)
input_ids = torch.tensor([[1, 2, 3]], dtype=torch.long)
cache_position = torch.arange(input_ids.shape[-1], dtype=torch.long)
seq_dim = torch.export.Dim("seq_len", min=1, max=MAX_CACHE_LEN)

print("Exporting ...", flush=True)
with torch.no_grad():
    ep: torch.export.ExportedProgram = exportable.export(
        input_ids=input_ids,
        cache_position=cache_position,
        dynamic_shapes={"input_ids": {1: seq_dim}, "cache_position": {0: seq_dim}},
        strict=True,
    )

nodes_before = len(list(ep.graph_module.graph.nodes))
print(f"Export done.  Nodes before fusion: {nodes_before}\n", flush=True)

# ── 5. Fuse ───────────────────────────────────────────────────────────────────
n_fused = fuse_rms_norm(ep)
nodes_after = len(list(ep.graph_module.graph.nodes))
print(f"Fused {n_fused} RMSNorm subgraphs.  Nodes after fusion: {nodes_after}")
print(f"Nodes removed: {nodes_before - nodes_after}\n")

# ── 6. Dump fused ATen IR ─────────────────────────────────────────────────────
graph = ep.graph_module.graph
nodes = list(graph.nodes)

print("=" * 70)
print(f"FUSED ATen IR  —  {len(nodes)} nodes  ({MODEL_ID})")
print("=" * 70)

for i, node in enumerate(nodes):
    op = node.op
    if op == "placeholder":
        meta = node.meta.get("val", None)
        shape = tuple(meta.shape) if hasattr(meta, "shape") else "?"
        dtype = meta.dtype if hasattr(meta, "dtype") else "?"
        print(f"[{i:4d}] INPUT   {node.name:42s}  shape={shape}  dtype={dtype}")
    elif op == "get_attr":
        print(f"[{i:4d}] PARAM   {node.name}")
    elif op == "call_function":
        arg_shapes = []
        for a in node.args:
            if isinstance(a, torch.fx.Node):
                v = a.meta.get("val", None)
                arg_shapes.append(str(tuple(v.shape)) if hasattr(v, "shape") else a.name)
        out_meta = node.meta.get("val", None)
        out_shape = (
            f"→ {tuple(out_meta.shape)}" if hasattr(out_meta, "shape")
            else f"→ [{len(out_meta)} tensors]" if isinstance(out_meta, (list, tuple))
            else ""
        )
        print(f"[{i:4d}] OP      {str(node.target):<57s}  args={arg_shapes}  {out_shape}")
    elif op == "output":
        print(f"[{i:4d}] OUTPUT  {node.name}")
    else:
        print(f"[{i:4d}] {op.upper():<8s} {node.name}")

# ── 7. Op frequency table ─────────────────────────────────────────────────────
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
print(f"rms_norm fusions   : {n_fused}")
print("=" * 70)
