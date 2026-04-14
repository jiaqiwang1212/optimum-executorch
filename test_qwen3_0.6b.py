from optimum.executorch import ExecuTorchModelForCausalLM
from transformers import AutoTokenizer

model_id = "Qwen/Qwen3-0.6B"

# Export and load in one call (xnnpack recipe + quantization)
model = ExecuTorchModelForCausalLM.from_pretrained(
    model_id,
    recipe="xnnpack",
    attn_implementation="custom_sdpa",
    use_custom_kv_cache=False,
    **{"qlinear": "8da4w", "qembedding": "8w"},
)

tokenizer = AutoTokenizer.from_pretrained(model_id)
generated_text = model.text_generation(                                                                           tokenizer=tokenizer,
    prompt="Give me a short introduction to large language model.",
    max_seq_len=128,
)
print(generated_text)