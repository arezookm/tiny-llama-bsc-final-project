# Training (scaled-down) on macOS/MPS
import math, random, yaml
from typing import Dict, Any
import torch
from datasets import load_dataset
from transformers import (
    LlamaConfig, LlamaForCausalLM, LlamaTokenizerFast,
    DataCollatorForLanguageModeling, TrainingArguments, Trainer
)

def set_seed(s=42):
    random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

CFG = {
    "seed": 42,
    "device": "auto",
    "data": {
        "hf_name": "wikitext",
        "hf_config": "wikitext-2-raw-v1",
        "block_size": 256,          # مقاله 2048 است؛ برای مک کم‌تر می‌گیریم
        "max_train_samples": None,
        "max_eval_samples": 2000
    },
    "model": {
        # مقاله از توکنایزر لاما استفاده می‌کند
        # (TinyLlama هم Llama2 tokenizer را به‌کار می‌گیرد)
        "tokenizer": "TinyLlama/TinyLlama_v1.1",
        # معماری LLaMA-مانند با GQA و SwiGLU+RMSNorm+RoPE (در LlamaConfig وجود دارد)
        # مقیاس کوچک‌شده (مقاله: 22 لایه، 2048 هیدن، 32 هد، KV=4 گروه)
        # اینجا برای مک:
        "num_hidden_layers": 8,
        "hidden_size": 512,
        "intermediate_size": 1382,   # تقریبی ≈ 3/2*hidden* (SwiGLU factor)
        "num_attention_heads": 8,
        "num_key_value_heads": 2,    # GQA: k/v کمتر از q-heads (مانند مقاله)
        "rope_theta": 10000.0,
        "max_position_embeddings": 2048  # مقاله 2048؛ حتی اگر block_size=512 باشد، مشکلی نیست
    },
    "train": {
        "output_dir": "output/tinyllama_like",
        "batch_size": 2,
        "grad_accum_steps": 8,
        # مقاله: AdamW(β1=0.9, β2=0.95), weight_decay=0.1, clip=1.0
        "lr": 4.0e-4,                # مقاله: max lr = 4e-4
        "min_lr": 4.0e-5,            # مقاله: min lr = 4e-5 (HF cosine به صفر می‌رود؛ تقریبی است)
        "num_epochs": 3,
        "warmup_ratio": 0.1,
        "logging_steps": 50,
        "save_steps": 500,
        "eval_steps": 200
    }
}

def pick_device(name="auto"):
    name = (name or "auto").lower()
    if name == "auto":
        if torch.cuda.is_available(): return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
        return "cpu"
    return name

def tokenize_function(examples, tok, text_key="text"):
    return tok(examples[text_key])

def group_texts(examples, block_size: int):
    concat = {k: sum(examples[k], []) for k in examples.keys()}
    total = (len(concat["input_ids"]) // block_size) * block_size
    res = {k: [t[i:i+block_size] for i in range(0, total, block_size)] for k, t in concat.items()}
    res["labels"] = res["input_ids"].copy()
    return res

def main():
    cfg = CFG
    set_seed(cfg["seed"])
    device = pick_device(cfg.get("device", "auto"))
    print(f"[info] device: {device}")

    # Tokenizer (Llama tokenizer per paper)
    tok = LlamaTokenizerFast.from_pretrained(cfg["model"]["tokenizer"], use_fast=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token

    # Model config (LLaMA-like with GQA, RoPE, RMSNorm, SwiGLU baked-in)
    llama_cfg = LlamaConfig(
        vocab_size=tok.vocab_size,           # مقاله: 32k
        hidden_size=cfg["model"]["hidden_size"],
        intermediate_size=cfg["model"]["intermediate_size"],
        num_hidden_layers=cfg["model"]["num_hidden_layers"],
        num_attention_heads=cfg["model"]["num_attention_heads"],
        num_key_value_heads=cfg["model"]["num_key_value_heads"],  # GQA
        max_position_embeddings=cfg["model"]["max_position_embeddings"],
        rope_theta=cfg["model"]["rope_theta"],
        rms_norm_eps=1e-5,
        tie_word_embeddings=False
    )
    model = LlamaForCausalLM(llama_cfg).to(device)

    # Dataset (paper trains on SlimPajama+StarCoder; here: wikitext for feasibility)
    ds = load_dataset(cfg["data"]["hf_name"], cfg["data"]["hf_config"])
    text_key = "text"
    if cfg["data"].get("max_train_samples"):
        ds["train"] = ds["train"].select(range(cfg["data"]["max_train_samples"]))
    if cfg["data"].get("max_eval_samples"):
        split = "validation" if "validation" in ds else "test"
        ds[split] = ds[split].select(range(cfg["data"]["max_eval_samples"]))

    tokenized = ds.map(lambda b: tokenize_function(b, tok, text_key), batched=True,
                       remove_columns=ds["train"].column_names, desc="Tokenizing")
    block_size = cfg["data"]["block_size"]
    lm_ds = tokenized.map(lambda b: group_texts(b, block_size), batched=True, desc="Grouping")
    collator = DataCollatorForLanguageModeling(tokenizer=tok, mlm=False)

    # TrainingArguments (paper: AdamW β=(0.9,0.95), cosine, warmup=2000, wd=0.1, clip=1.0)
    args = TrainingArguments(
         output_dir=cfg["train"]["output_dir"],
        per_device_train_batch_size=cfg["train"]["batch_size"],
        per_device_eval_batch_size=cfg["train"]["batch_size"],
        gradient_accumulation_steps=cfg["train"]["grad_accum_steps"],
        learning_rate=cfg["train"]["lr"],
        lr_scheduler_type="cosine",
        warmup_ratio=cfg["train"]["warmup_ratio"],  # ⬅️ جایگزین warmup_steps
        num_train_epochs=cfg["train"]["num_epochs"],
        weight_decay=0.1,
        logging_steps=cfg["train"]["logging_steps"],
        save_steps=cfg["train"]["save_steps"],
        report_to="none",
        fp16=(device == "cuda"),
        dataloader_pin_memory=False,
        optim="adamw_torch",
        max_grad_norm=1.0,
        adam_beta1=0.9,
        adam_beta2=0.95,
    )

    # HF Trainer (پس از HF v5 از processing_class بجای tokenizer استفاده کنید)
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=lm_ds["train"],
        eval_dataset=lm_ds["validation"] if "validation" in lm_ds else lm_ds["test"],
        data_collator=collator,
        processing_class=tok,
    )


    trainer.train()
    metrics = trainer.evaluate()
    try:
        ppl = math.exp(metrics["eval_loss"])
    except Exception:
        ppl = float("nan")
    print("[result] metrics:", metrics)
    print(f"[result] perplexity: {ppl:.3f}")

    trainer.save_model(cfg["train"]["output_dir"])
    tok.save_pretrained(cfg["train"]["output_dir"])
    print(f"[done] saved to: {cfg['train']['output_dir']}")

if __name__ == "__main__":
    main()