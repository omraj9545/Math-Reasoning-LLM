[← Back to README](../README.md)

# Base Model Report (`Qwen2.5-0.5B-Instruct`)

This report tests the **untrained Base AI** — straight out of the box, with zero extra training — on **100 grade-school math word problems** (`openai/gsm8k`, `"main"`).

---

## Scoreboard
| Model | Right | Wrong | Score | Avg Answer Length | Cut Off (`512` limit) | Time to Solve 100 |
|---|---:|---:|---:|---:|---:|---:|
| **Base (no training)** | **34** | **66** | **34%** | `283` tokens | `4` problems | `21.4 sec` |

- Every single answer had a readable number (`0` missing).
- Tested on a `Tesla T4` GPU using only **`1.96 GiB`** of video memory.

---

## The Dataset Splits
We split the dataset cleanly so the AI never cheats by seeing test questions during practice:
- **Practice (`train`):** `6,973` problems
- **Check (`val`):** `500` problems (used to pick the best checkpoint)
- **Final test (`test_100`):** `100` problems (never seen during training)

![Dataset Split Overview](../math_reasoning_comparison/figures/dataset_overview_100.png)

---

## What It Was Good At — and Where It Struggled

![Base Model Math Overview](../math_reasoning_comparison/figures/base_math_overview.png)

### By Number of Steps Needed
| Problem Difficulty | Count | Right | Wrong | Score |
|---|---:|---:|---:|---:|
| Easy (`1–2` steps) | 24 | 13 | 11 | **54%** |
| Medium (`3–4` steps) | 55 | 19 | 36 | **35%** |
| Hard (`5–6` steps) | 19 | 2 | 17 | **11%** |
| Very Hard (`7+` steps) | 2 | 0 | 2 | **0%** |

### By Question Length
- **Shortest questions (`16–32` words):** **48%** right (`12/25`)
- **Longest questions (`54–97` words):** **9%** right (`2/23`)

### Answer Length & Running Out of Space
![Base Model Answer Length and Errors](../math_reasoning_comparison/figures/base_math_diagnostics.png)

- Right answers were shorter (**middle length: `213` tokens**) than wrong answers (**`323` tokens**).
- When the AI ran out of its `512`-token limit (`4` times), it got **0 out of 4 right**.
- Most wrong answers were **not** tiny typos — **`58` out of `66`** were off by more than `10%` because the AI skipped a step or set up the wrong math.

---

## Example Answers
- **Right (`orig_index = 49`):** Apartment building with 15 floors, 8 units each, 3/4 full → `15×8 = 120`, `90` full, **`30` empty**. Clean!
- **Missed a clue (`orig_index = 63`):** Streaming service costs `$140/month`, then `10%` cheaper for the second half of the year → AI did `140×12 = 1680` and forgot the discount (real answer: **`1,596`**).
- **Inverted ratio (`orig_index = 44`):** Beeswax candles → AI inverted `10 candles/pound` into `1/10`, turning `20` candles into **`200` candles** (`200×$2 − 20×$10 = $200` profit; real answer: **`$20`**).
- **Wrong setup + cut off (`orig_index = 184`):** Die probability problem → used the wrong formula and hit the `512`-token limit (real answer: **`25`**).

---

## Bottom Line
The Base AI already solves about **1 out of 3** word problems (`34/100`) and shows lots of work — especially on short problems (`54%`). It struggles badly on longer, multi-step problems (`11%` on `5–6` steps, `0%` on `7+` steps).
