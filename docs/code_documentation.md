[← Back to README](../README.md)

# Code Guide (Simple Version)

This folder has small Python scripts that train and test an AI (`Qwen2.5-0.5B-Instruct`) on grade-school math word problems (`openai/gsm8k`). Here is what each file does in plain English.

---

## 1. Settings Snapshot (`experiment_config.json`)
A tiny reference file recording the exact settings shared across runs (**note:** the scripts do not load this file dynamically — their matching defaults live in `eval_utils.py` and CLI flags):
- Same model: `Qwen/Qwen2.5-0.5B-Instruct`
- Same dataset: `openai/gsm8k` (`"main"`)
- Same splits: `6,973` practice problems, `500` check problems, `100` final test problems
- Same instructions (`SYSTEM_PROMPT`): *"You are a helpful math tutor. Solve the following math problem step by step, clearly showing your reasoning, and state the final numerical answer clearly at the end."*
- Same answer length limit: `512` tokens (`max_new_tokens`), no randomness (`do_sample = false`, `seed = 42`)

---

## 2. Cleaning the Practice Answers (`data_utils.py`)
- Cleans up GSM8K's textbook answers before training.
- Removes messy calculator tags like `<<48/2=24>>`.
- Changes the weird ending `#### 72` to `"Therefore, the final answer is 72."`
- Checked across all `6,973` practice problems: **zero answers changed**.
- Used identically by **Full FT**, **LoRA**, and **Soft Prompt Tuning**.

---

## 3. Asking & Grading Helper (`eval_utils.py`)
- Sends every math problem to the AI in the exact same way.
- Turns off the model's built-in randomness so every run is repeatable.
- **Finds the final number** no matter how the AI writes it (`#### 18`, `\boxed{18}`, `"the answer is 18"`, or the last standalone number — skipping stuff like `"4-hour"`).
- Checks if the AI's number matches the real answer (**no formatting penalty**).

---

## 4. Test Runner (`run_eval.py`)
- Runs a model on the `100` test problems and saves every single answer to `outputs/` and the final score to `scores/`.
- Works for the **Base model**, **Full Fine-Tuning** (folder of weights), **LoRA** (merges the small adapter into the base model), and **Soft Prompt Tuning** (checks `peft_type` in `adapter_config.json` and skips `merge_and_unload()` for `PROMPT_TUNING`). *(Note: the saved Soft Prompt score originally ran inside `math_reasoning_comparison.ipynb` without `merge_and_unload()`.)*
- Supports `--device` (defaults to `cuda:0` if available, else `cpu`).
- Saves progress after every batch, so if a session disconnects, it picks up right where it left off.
- Pass `--fresh` to start over cleanly.

---

## 5. The Three Training Scripts

All three train on the **same `6,973` problems**, check on the **same `500` held-out problems**, run for **2 rounds** (`872` steps), and save the **best version** to `--project_dir/models/` (works locally or on Google Drive).

| Script | What It Trains | How Many Numbers Change | Saved Weights Size\* |
|---|---|---:|---:|
| `train_prompt_tuning.py` | **32 extra hint tokens** before the question (AI brain frozen) | **`28,672`** (`0.006%`) | **`112 KiB`** |
| `train_lora.py` | **Small side-notes (adapters)** on key layers (word dictionary frozen) | **`8.8 million`** (`1.75%`) | **`33.6 MiB`** |
| `train_full_ft.py` | **The entire AI brain** | **`494 million`** (`100%`) | **`1,202 MiB`** |

*\*Weights-only `.safetensors` sizes. With tokenizer/config files included, the saved folders are `11.0 MiB` (Soft Prompt), `44.5 MiB` (LoRA), and `1,213 MiB` (Full FT).*

### A. Soft Prompt Tuning (`train_prompt_tuning.py`)
- Adds 32 learnable hint slots at the start of every prompt.
- Uses a faster learning speed (`lr = 0.01`) because only a tiny table is moving.
- Never changes any of the model's original weights.

### B. LoRA (`train_lora.py`)
- Freezes the main AI and attaches small rank-`16` add-on layers (`q/k/v/o/gate/up/down`).
- Uses `lr = 0.0002` (`10×` faster than Full FT, which works well for small adapters).
- Saves resumable checkpoints in `<1s` (`0.6–0.8s`) and best-adapter folders in `~1s` (`0.9–1.1s`).

### C. Full Fine-Tuning (`train_full_ft.py`)
- Unlocks every single weight in the AI (`lr = 0.00002`).
- Uses careful mixed precision (`FP32` + `FP16`) and memory-saving tricks so all `494M` weights fit on a free Colab `T4` GPU.
- Only computes error on the **answer part** (ignoring the question), which saves huge GPU memory.

---

## 6. Chart Maker (`plot_comparison.py`)
- Runs right on your computer in seconds (no GPU needed).
- Reads the saved score/history files and regenerates the **3** main comparison charts in `math_reasoning_comparison/figures/`: `four_way_dashboard.png`, `four_way_learning_curves_simple.png`, and `four_way_by_difficulty.png`. *(The `four_way_efficiency_spectrum.png` chart comes from `math_reasoning_comparison.ipynb`.)*
