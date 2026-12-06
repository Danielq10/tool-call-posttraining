import json
import re

import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

from dataloader import DataLoader

BASE_ID = "Qwen/Qwen3-0.6B-Base"
INST_ID = "Qwen/Qwen3-0.6B"
DATASET_ID = "Salesforce/xlam-function-calling-60k"

load_dotenv()

if __name__ == "__main__":
    print("loading dataset...")
    data_loader = DataLoader(DATASET_ID)
    train_data = data_loader.load_dataset(split="train[:200]")
    eval_ex = data_loader.load_dataset(split="train[200:201]")[0]

    print("Loading model...")

    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported(
        including_emulation=False
    )

    model = AutoModelForCausalLM.from_pretrained(
        BASE_ID,
        dtype=torch.bfloat16
        if use_bf16
        else torch.float16,  # fp32 weights required when fp16=True (GradScaler)
        device_map="auto",
        use_kernels=False,  # same fix you used in run_model.py
    )

    tokenizer = AutoTokenizer.from_pretrained(INST_ID)

    # Load model with PEFT config
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        task_type="CAUSAL_LM",
        ensure_weight_tying=True,
        target_modules="all-linear",
        modules_to_save=["embed_tokens", "lm_head"],
        # trainable_token_indices=[151644, 151645, 151657, 151658],
    )

    model = get_peft_model(model, lora_config)
    if not use_bf16:
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
    model.enable_input_require_grads()

    sft_config = SFTConfig(
        output_dir="runs/smoke_test",
        max_steps=20,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,  # effective batch size = 8
        gradient_checkpointing=True,  # save memory
        optim="adafactor",
        learning_rate=2e-4,  # ~10x full-FT LR (LoRA Without Regret)
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=use_bf16,
        fp16=not use_bf16,
        max_length=1024,
        completion_only_loss=True,
        logging_steps=5,
        save_strategy="no",
        report_to="tensorboard",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_data,
        # peft_config=lora_config,
        args=sft_config,
        processing_class=tokenizer,
    )

    trainer.train()

    # 1) Verify special-token embeddings actually diverged from 1.0000!
    emb = trainer.model.get_input_embeddings().weight.detach().float()
    im_end = emb[tokenizer.convert_tokens_to_ids("<|im_end|>")]
    emb = trainer.model.get_input_embeddings().weight.detach().float()
    im_end = emb[tokenizer.convert_tokens_to_ids("<|im_end|>")]
    tc_open = emb[tokenizer.convert_tokens_to_ids("<tool_call>")]
    tc_close = emb[tokenizer.convert_tokens_to_ids("</tool_call>")]
    print("\nPost-50-step cosine similarities (was 1.0000 before training!):")
    print(
        "  cos(<|im_end|>, <tool_call>)  =",
        F.cosine_similarity(im_end, tc_open, dim=0).item(),
    )
    print(
        "  cos(<|im_end|>, </tool_call>) =",
        F.cosine_similarity(im_end, tc_close, dim=0).item(),
    )
    # 2) Generate on held-out row 200 and parse the tool call
    prompt_text = tokenizer.apply_chat_template(
        eval_ex["prompt"],
        tools=json.loads(eval_ex["tools"]),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([prompt_text], return_tensors="pt").to(trainer.model.device)
    trainer.model.eval()
    with (
        torch.no_grad(),
        torch.amp.autocast("cuda", dtype=torch.bfloat16 if use_bf16 else torch.float16),
    ):
        out = trainer.model.generate(
            **inputs,
            max_new_tokens=256,
            do_sample=False,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_text = tokenizer.decode(
        out[0][inputs["input_ids"].shape[1] :], skip_special_tokens=False
    )
    print("\n=== RAW GENERATION ===\n", gen_text)
    # 3) Parse <tool_call>...</tool_call>
    calls = [
        json.loads(m.strip())
        for m in re.findall(r"<tool_call>(.*?)</tool_call>", gen_text, re.DOTALL)
    ]
    print("\n=== PARSED CALLS ===\n", calls)
    print("\n=== EXPECTED ===\n", eval_ex["completion"])
