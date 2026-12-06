import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from dataloader import DataLoader

# Always use the INSTRUCT tokenizer so we get the chat/tool template & <|im_end|> EOS
tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")  # or Qwen/Qwen3-4B
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-0.6B-Base", dtype=torch.bfloat16
)

ds = DataLoader("Salesforce/xlam-function-calling-60k").load_dataset("train[:20]")

trainer = SFTTrainer(
    model=model,
    args=SFTConfig(
        output_dir="/tmp/mask_check",
        per_device_train_batch_size=2,
        completion_only_loss=True,
        max_length=2048,
        report_to="none",
    ),
    train_dataset=ds,
    processing_class=tokenizer,
)

batch = next(iter(trainer.get_train_dataloader()))
input_ids = batch["input_ids"][0]
labels = batch["labels"][0]

# Find where unmasked tokens begin
unmasked_idx = (labels != -100).nonzero(as_tuple=True)[0]
first_unmasked = unmasked_idx[0].item()

print(
    "=== 8 MASKED TOKENS RIGHT BEFORE COMPLETION (should end with </think>\\n\\n) ==="
)
for i in range(max(0, first_unmasked - 8), first_unmasked):
    print(
        f"  pos={i:4d} | label={labels[i].item():6d} | tok={tokenizer.decode([input_ids[i]])!r}"
    )

print(
    "\n=== ALL UNMASKED TOKENS (should start with <tool_call> and include <|im_end|>) ==="
)
for i in unmasked_idx.tolist():
    print(
        f"  pos={i:4d} | label={labels[i].item():6d} | tok={tokenizer.decode([input_ids[i]])!r}"
    )

# Hard assertions you'll later move into tests/test_mechanics.py
assert (labels[:first_unmasked] == -100).all(), "Prompt/tools were not fully masked!"
assert tokenizer.eos_token_id in labels[unmasked_idx].tolist(), (
    "EOS (<|im_end|>) was masked out!"
)
print("\nPASS: prompt/tools masked with -100, tool call + EOS unmasked!")
