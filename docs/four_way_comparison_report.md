[← Back to README](../README.md)

# Four-Way Math Reasoning Report

We tested **4 ways to use/train the same small AI (`Qwen2.5-0.5B-Instruct`)** on the **exact same `100` grade-school math word problems** (`openai/gsm8k`, `"main"`). Every version got the same instructions, same practice problems (`6,973`), and same grading rule: **did it get the final number right?**

Think of it like teaching a student for a math test:
- **Base** — No extra studying. Uses its usual style.
- **Soft Prompt Tuning** — Adds **32 tiny hint slots** before each question. Never touches the student's brain.
- **LoRA** — Tweaks only **`1.75%`** of the brain (small add-on notes), leaving its word dictionary untouched.
- **Full Fine-Tuning** — Rewrites **`100%`** of the brain.

---

## Final Scoreboard (Same 100 Math Problems)

| Method | Right | Wrong | Score | Avg Length | Cut Off | Test Speed | Params Changed | Train Time | GPU Memory | Weights Size\* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **LoRA (`r = 16`)** *(Winner)* | **36** | **64** | **36%** | **`89` tokens** | **`0`** | **`7.3 sec`** | `8.8M` (`1.75%`) | `30 min` | **`3.6 GiB`** | `33.6 MiB` |
| **Base** *(No training)* | 34 | 66 | **34%** | `283` tokens | `4` | `21.4 sec` | `0` (`0%`) | — | — | — |
| **Soft Prompt** *(32 hints)* | 28 | 72 | **28%** | `98` tokens | **`0`** | `11.7 sec` | **`28.7K` (`0.006%`)** | **`20 min`** | **`3.6 GiB`** | **`112 KiB`** |
| **Full Fine-Tuning** | 24 | 76 | **24%** | `97` tokens | **`0`** | `38.4 sec` | `494M` (`100%`) | `63 min`† | `9.8 GiB` | `1,202 MiB` |

*\*Weights-only `.safetensors` sizes: `112 KiB` (Soft Prompt), `33.6 MiB` (LoRA), and `1,202 MiB` (Full FT). Full folders including tokenizer/config files are `11.0 MiB`, `44.5 MiB`, and `1,213 MiB`.*
*†Full FT took extra time saving `~5.5 GiB` resumable checkpoints (`latest_state.pt`) to Google Drive (`84–283s` each). Soft Prompt resumable checkpoints saved in `<0.1s` (`0.02–0.05s`) and LoRA in `<1s` (`0.6–0.8s`); best-model/adapter folder saves (including tokenizer) took `~0.64–0.75s` (Soft Prompt), `~0.9–1.1s` (LoRA), and `10–142s` (Full FT).*

With `100` test problems, small score gaps like **`36` vs. `34`** are close — LoRA's biggest clear edge over Base is running `3×` faster with `3×` shorter answers and zero cutoffs.

![Four-Way Comparison Dashboard](../math_reasoning_comparison/figures/four_way_dashboard.png)

---

## Three Big Takeaways

### 1. Not Too Little, Not Too Much — LoRA Was "Just Right"
- **Soft Prompt (`28.7K`):** Almost nothing changed → safe from overfitting, beat Full FT (`28` vs. `24`), tiny **`112 KiB`** weights — just too small to beat Base.
- **LoRA (`8.8M`):** Sweet spot → **highest score (`36/100`)**, **fastest answers (`7.3s`)**, small **`33.6 MiB`** weights, and kept the AI's word dictionary frozen (`0%` change).
- **Full FT (`494M`):** Changed too much → memorized practice answers, drifted its word dictionary (`3.74%`), slowest (`63 min`), biggest (`1,202 MiB` weights / `1,213 MiB` folder), **lowest score (`24/100`)**.

![Parameter-Efficiency Spectrum](../math_reasoning_comparison/figures/four_way_efficiency_spectrum.png)

### 2. Shorter Answers Alone Are Only Part of the Story
Even though Soft Prompt Tuning **never changed a single weight** in the AI's brain, just learning short-answer hints dropped its answers from **`283` → `98` tokens** and lowered its score from **`34%` → `28%`**.
- That **suggests** copying short textbook answers **probably contributed** to the drop (`34% → 28%`), while overwriting the whole brain likely made things worse (`28% → 24%`).
- However, shorter answers weren't automatically fatal: **LoRA** also averaged **`89` tokens** and still scored **`36%`**.

### 3. More Tunable Numbers = More Memorizing
![Learning Curves by Tuning Style](../math_reasoning_comparison/figures/four_way_learning_curves_simple.png)

- **Lower is better** on the curves above.
- **Soft Prompt (purple):** Smooth and steady, zero memorizing.
- **LoRA (green):** Best score on the unseen check problems, only a tiny wobble in Round 2.
- **Full FT (orange):** Dropped sharply on practice questions in Round 2 while getting *worse* on unseen check problems — classic **overfitting**.

---

## Easy vs. Hard Problems
![Math Accuracy by Problem Difficulty](../math_reasoning_comparison/figures/four_way_by_difficulty.png)

| Difficulty | Count | Base | Soft Prompt | LoRA | Full FT |
|---|---:|---:|---:|---:|---:|
| Easy (`1–2` steps) | 24 | 54% | **58%** | **58%** | 42% |
| Medium (`3–4` steps) | 55 | **35%** | 20% | 31% | 25% |
| Hard (`5+` steps) | 21 | 10% | 14% | **24%** | **0%** |

- On **hard `5+` step problems** (`n = 21`), LoRA led clearly (**`24%`**, `5/21`) while Full FT solved **zero**. *(Note: only `2` problems had `7+` steps — Soft Prompt got `1/2`, LoRA/Base/Full FT got `0/2`.)*
- All 4 versions got `12` problems right and missed `47` problems.

---

## Which One Should You Pick?
- **Best overall:** **LoRA** — highest accuracy (`36%`), fastest test speed (`7.3s`), low GPU memory (`3.6 GiB`), small weights (`33.6 MiB`).
- **Smallest & fastest to train:** **Soft Prompt Tuning** — **`112 KiB`** weights, `20 min`, zero damage to the AI's brain, still beats Full FT.
- **Skip here:** **Full Fine-Tuning** — slowest, biggest (`1,202 MiB` weights), and worst score (`24%`) on this already-trained small AI.
