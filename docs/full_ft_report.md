[← Back to README](../README.md)

# Full Fine-Tuning Report

Full Fine-Tuning means **changing every single number (`494 million` = `100%`)** in the AI's brain using our `6,973` practice math problems. We then tested it on the **exact same `100` problems** as the Base AI.

---

## Scoreboard (Same 100 Problems)
| Model | Right | Wrong | Score | Avg Length | Cut Off | Train Time | GPU Memory | Saved Weights\* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Base (no training)** | **34** | **66** | **34%** | `283` tokens | `4` | — | — | — |
| **Full Fine-Tuning** | **24** | **76** | **24%** | **`97` tokens** | **`0`** | `63 min`† | `9.8 GiB` | `1,202 MiB` |

*\*Weights-only `model.safetensors` size (`1,202 MiB`); full folder including tokenizer and config files is `1,213 MiB`.*
*†Saving huge resumable checkpoints (`latest_state.pt`, `~5.5 GiB`) to Google Drive added extra wait time (`84–283s` each).*

![Base vs Full Fine-Tuning](../math_reasoning_comparison/figures/full_ft_vs_base_math.png)

- **17 problems** — Both got right.
- **17 problems** — Base got right, Full Fine-Tuning **broke**.
- **7 problems** — Base got wrong, Full Fine-Tuning **fixed**.
- **59 problems** — Both got wrong.

---

## Why Did Full Fine-Tuning Get *Worse*?

It wasn't a code bug — every answer was clean English with no glitches. Two big things went wrong:

1. **It started rushing its work (`3×` shorter answers).**
   The Base AI used to take its time (`~283` tokens). The practice textbook answers from GSM8K are super short (about `89` tokens incl. EOS). Full Fine-Tuning copied that short style (**middle length: `88` tokens!**), skipping careful scratchpad steps. On hard **`5–6` step problems**, its score fell from **`11%` down to `0%`**.

2. **It memorized instead of understanding.**
   In Round 1 it improved smoothly on the `500` check problems (best version saved at step `436`). As soon as Round 2 started, it got way better on the *practice* questions while getting *worse* on the *new* check problems — classic **overfitting**. Changing all `494M` numbers also pushed its word dictionary around (`3.74%` change in embeddings).

![Full Fine-Tuning Learning Curves](../math_reasoning_comparison/figures/full_ft_training_curves.png)

---

## Examples: What It Broke vs. What It Fixed
- **Broke (`orig_index = 247`):** Party shopping list with 5 items → Base added all 5 and got **`$32`**. Full FT rushed and only added the first 2 items (`"$12 + $43 = $55"`, then `"$55 / 3 = $18.33"`).
- **Broke (`orig_index = 277`):** `30` small holes and `15` large holes → Base got **`4` hours**. Full FT misread `30` as `3`, also mis-added `9 + 150 = 169` (instead of `159`), and divided `169 / 60 = 2.75 hours` (true `169 / 60` is `~2.82`).
- **Broke (`orig_index = 265`):** House budget → Full FT did `$350,000 + $17,500 + $42,000 = $847,500` instead of `$409,500` (wrong by `$438,000`!).
- **Fixed (`orig_index = 535`):** Candy problem → Base overthought (`330` tokens, wrong). Full FT solved it cleanly in 2 lines (`3+5=8`, `2×8=16`).

---

## Bottom Line
Changing **100%** of the AI's brain on short textbook answers backfired: it took the **longest time (`63 min`)**, used the **most memory (`9.8 GiB`)**, made the **biggest weights file (`1,202 MiB` / `1,213 MiB` folder)**, and got **10 fewer right answers** than doing no training at all (`24` vs. `34`).
