import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()

BASE_ID = "Qwen/Qwen3-0.6B-Base"
INST_ID = "Qwen/Qwen3-0.6B"

base_tok = AutoTokenizer.from_pretrained(BASE_ID)
inst_tok = AutoTokenizer.from_pretrained(INST_ID)

print("Vocab size  — Base:", len(base_tok), "| Instruct:", len(inst_tok))
print(
    "EOS token   — Base:",
    repr(base_tok.eos_token),
    base_tok.eos_token_id,
    "| Instruct:",
    repr(inst_tok.eos_token),
    inst_tok.eos_token_id,
)
print(
    "PAD token   — Base:",
    repr(base_tok.pad_token),
    base_tok.pad_token_id,
    "| Instruct:",
    repr(inst_tok.pad_token),
    inst_tok.pad_token_id,
)

# Load Base model weights (CPU bf16 takes ~8 GB RAM, or use device_map="auto" on Colab GPU)
model = AutoModelForCausalLM.from_pretrained(
    BASE_ID, dtype=torch.bfloat16, device_map="auto"
)
print("tie_word_embeddings:", model.config.tie_word_embeddings)

emb = model.get_input_embeddings().weight.detach().float()  # [vocab, hidden]
lm_head = model.get_output_embeddings().weight.detach().float()
print("Embedding table shape:", tuple(emb.shape))

# 1) Baseline: norms of regular tokens vs. trailing unused/padded rows
regular_ids = [
    inst_tok.encode(w, add_special_tokens=False)[0]
    for w in ["the", "function", "{", "weather", "return"]
]
unused_ids = list(range(len(inst_tok), emb.shape[0]))[
    :5
]  # padded rows beyond tokenizer vocab (if any)

print(f"\nRegular tokens norm  mean={emb[regular_ids].norm(dim=-1).mean():.4f}")
if unused_ids:
    print(f"Unused pad rows norm mean={emb[unused_ids].norm(dim=-1).mean():.4f}")
print(
    f"All vocab norms      mean={emb[: len(inst_tok)].norm(dim=-1).mean():.4f}, "
    f"std={emb[: len(inst_tok)].norm(dim=-1).std():.4f}"
)

# 2) Inspect the Instruct chat & tool special tokens inside Base
special_tokens = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
]

print("\nSpecial token inspection (inside Qwen3-4B-Base):")
special_vecs = {}
for tok in special_tokens:
    tid = inst_tok.convert_tokens_to_ids(tok)
    in_base = base_tok.convert_tokens_to_ids(tok)
    vec = emb[tid]
    head_vec = lm_head[tid]
    special_vecs[tok] = vec
    print(
        f"  {tok:15s} | inst_id={tid:6d} | base_id={str(in_base):6s} "
        f"| emb_norm={vec.norm():.4f} | head_norm={head_vec.norm():.4f} "
        f"| zero={(vec.abs().max().item() == 0)}"
    )

# 3) Check if any special tokens are identical / near-clones of each other (or an unused row)
print("\nPairwise cosine similarities (watch for ~1.0 clones):")
ref_tok = "<|im_end|>"
for tok in ["<|im_start|>", "<tool_call>", "</tool_call>", "<|endoftext|>"]:
    cos = F.cosine_similarity(special_vecs[ref_tok], special_vecs[tok], dim=0).item()
    print(f"  cos({ref_tok}, {tok:15s}) = {cos:.4f}")
if unused_ids:
    cos_unused = F.cosine_similarity(
        special_vecs["<tool_call>"], emb[unused_ids[0]], dim=0
    ).item()
    print(f"  cos(<tool_call>, unused_row)      = {cos_unused:.4f}")
