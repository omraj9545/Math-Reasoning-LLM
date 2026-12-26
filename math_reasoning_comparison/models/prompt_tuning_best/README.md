---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
pipeline_tag: text-generation
license: mit
tags:
- base_model:adapter:Qwen/Qwen2.5-0.5B-Instruct
- prompt-tuning
- gsm8k
- math-reasoning
- transformers
---

# Qwen2.5-0.5B-Instruct — GSM8K Soft Prompt Adapter (`32` Virtual Tokens)

Soft Prompt Tuning adapter fine-tuned on `openai/gsm8k` (`"main"`, `6,973` training / `500` validation examples) as part of a 4-way comparison against Base, LoRA, and Full Fine-Tuning.

## Training Summary
- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct` (`100%` frozen; `0.0%` weight drift)
- **Method:** `PROMPT_TUNING` (`num_virtual_tokens=32`, `token_dim=896`, `prompt_tuning_init=TEXT`, `peft 0.22.0`)
- **Init text:** `"You are a helpful math tutor. Solve the following grade-school math word problem step by step, clearly showing every calculation, and state the final numerical answer clearly."`
- **Trainable params:** `28,672` (`0.0058%` of `494,061,440` total)
- **Schedule:** `2` epochs (`872` steps), effective batch size `16`, `lr=1e-2` (cosine with `5%` warmup), `weight_decay=0.01`, `max_seq_len=512`, `seed=42`
- **Best checkpoint:** step `800` (`val_loss=0.4933`, `val_ppl=1.64`)
- **Compute:** `Tesla T4`, `19.9 min`, `3.57 GiB` peak VRAM
- **Weights size:** `112 KiB` (`adapter_model.safetensors`; `11.0 MiB` full folder incl. tokenizer)

## Evaluation (`test_100`, answer-only greedy decoding)
- **Accuracy:** **28 / 100 (`28%`)** — Base: `34%`, LoRA: `36%`, Full FT: `24%`
- **Avg answer length:** `97.6` tokens (`0` truncated, `0` unextracted)
- **Eval wall time:** `11.7s` for all `100` problems (`Tesla T4`, `2.73 GiB` peak VRAM)

## Usage
> Do **not** call `merge_and_unload()` on a `PROMPT_TUNING` adapter.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base_id = "Qwen/Qwen2.5-0.5B-Instruct"
adapter_dir = "math_reasoning_comparison/models/prompt_tuning_best"

tokenizer = AutoTokenizer.from_pretrained(base_id)
model = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.float16, device_map="cuda:0")
model = PeftModel.from_pretrained(model, adapter_dir)
model.eval()
```

## Notes & Licenses
- Adapter weights (`adapter_model.safetensors`) and duplicate `tokenizer.json` are excluded from Git via `.gitignore`; upload to Hugging Face Hub or regenerate locally with `math_reasoning_comparison/train_prompt_tuning.py`.
- **Adapter config/card license:** MIT (repo code license).
- **Upstream credits:** `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0), `openai/gsm8k` (MIT).
