---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
license: mit
tags:
- base_model:adapter:Qwen/Qwen2.5-0.5B-Instruct
- lora
- gsm8k
- math-reasoning
- transformers
---

# Qwen2.5-0.5B-Instruct — GSM8K LoRA Adapter (`r=16`)

LoRA adapter fine-tuned on `openai/gsm8k` (`"main"`, `6,973` training / `500` validation examples) as part of a 4-way comparison against Base, Soft Prompt Tuning, and Full Fine-Tuning.

## Training Summary
- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct` (frozen; embeddings untouched — `0.0%` drift)
- **Method:** LoRA (`r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `bias="none"`, `peft 0.22.0`)
- **Target modules:** `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`
- **Trainable params:** `8,798,208` (`1.75%` of `502,830,976` total)
- **Schedule:** `2` epochs (`872` steps), effective batch size `16`, `lr=2e-4` (cosine with `5%` warmup), `weight_decay=0.01`, `max_seq_len=512`, `seed=42`
- **Best checkpoint:** step `436` (`val_loss=0.4672`, `val_ppl=1.60`)
- **Compute:** `Tesla T4`, `30.3 min`, `3.59 GiB` peak VRAM
- **Weights size:** `33.6 MiB` (`adapter_model.safetensors`; `44.5 MiB` full folder incl. tokenizer)

## Evaluation (`test_100`, answer-only greedy decoding)
- **Accuracy:** **36 / 100 (`36%`)** — Base: `34%`, Soft Prompt: `28%`, Full FT: `24%`
- **Avg answer length:** `89.3` tokens (`0` truncated, `0` unextracted)
- **Eval wall time:** `7.3s` for all `100` problems (`Tesla T4`, `1.67 GiB` peak VRAM)

## Usage
```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_dir = "math_reasoning_comparison/models/lora_best"

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float16, device_map="cuda:0")
model = PeftModel.from_pretrained(model, adapter_dir).merge_and_unload()
model.eval()
```

## Notes & Licenses
- Adapter weights (`adapter_model.safetensors`) and duplicate `tokenizer.json` are excluded from Git via `.gitignore`; upload to Hugging Face Hub or regenerate locally with `math_reasoning_comparison/train_lora.py`.
- **Adapter config/card license:** MIT (repo code license).
- **Upstream credits:** `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0), `openai/gsm8k` (MIT).
