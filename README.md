# TinyLlama-like (Scaled-Down) — macOS/MPS

This project is a **scaled-down reproduction** of the TinyLlama paper, implemented for training on a laptop (Mac with MPS).  
It follows the same architecture and training strategy described in [TinyLlama: An Open-Source Small Language Model](https://arxiv.org/abs/2401.02385), but with reduced size and dataset for feasibility.

---

## 🧩 Architecture & Training Setup
- **Architecture**: LLaMA-like (decoder-only) with RoPE, RMSNorm, SwiGLU, and **Grouped-Query Attention (GQA)**  
- **Tokenizer**: `TinyLlama/TinyLlama_v1.1`  
- **Dataset**: `wikitext` / `wikitext-2-raw-v1` (instead of SlimPajama+StarCoder used in the paper)  
- **Objective**: Autoregressive language modeling (next-token prediction)  

### Hyperparameters (current run)
- Layers: 8  
- Hidden size: 512  
- Intermediate size: 1382  
- Attention heads: 8 (with 2 key/value heads for GQA)  
- Block size: 256 (paper uses 2048, reduced for memory)  
- Optimizer: AdamW (β1=0.9, β2=0.95)  
- LR schedule: Cosine  
- Warmup: `warmup_ratio = 0.1` (≈10% of steps)  
- Weight decay: 0.1  
- Gradient clipping: 1.0  
- Epochs: 3  
- Batch size: 2 (with gradient accumulation = 8)  

---

## 🚀 How to Run
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_tinyllama_like.py