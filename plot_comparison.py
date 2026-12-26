"""Generate clean, easy-to-read four-way comparison charts directly from saved results."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "math_reasoning_comparison"
SCORES = DATA_DIR / "scores"
OUTPUTS = DATA_DIR / "outputs"
MODELS = DATA_DIR / "models"
DATA = DATA_DIR / "data"
FIGURES = DATA_DIR / "figures"

COLORS = {
    "Base": "#3B82F6",
    "Soft Prompt": "#8B5CF6",
    "LoRA": "#10B981",
    "Full FT": "#F97316",
}


def format_param_count(n: int) -> str:
    if n >= 100_000_000:
        return f"{n / 1e6:.0f}M params"
    if n >= 1_000_000:
        return f"{n / 1e6:.1f}M params"
    if n >= 1_000:
        return f"{n / 1e3:.1f}K params"
    return f"{n} params"


def get_weights_only_mib(name: str, train_sum: dict) -> float:
    weight_paths = {
        "Soft Prompt": MODELS / "prompt_tuning_best" / "adapter_model.safetensors",
        "LoRA": MODELS / "lora_best" / "adapter_model.safetensors",
        "Full FT": MODELS / "full_ft_best" / "model.safetensors",
    }
    p = weight_paths[name]
    if p.exists():
        return p.stat().st_size / (1024 ** 2)
    s = train_sum[name]
    if "saved_weights_only_kb" in s:
        return s["saved_weights_only_kb"] / 1024.0
    if "saved_adapter_size_mb" in s:
        return s["saved_adapter_size_mb"]
    return s["saved_model_size_mb"]


def format_size_label(mib: float) -> str:
    if mib < 1.0:
        return f"{mib * 1024.0:.0f} KiB"
    if mib < 100.0:
        return f"{mib:.1f} MiB"
    return f"{mib:,.0f} MiB"


def get_train_target_median_tokens(train_sum: dict):
    """Compute training response median tokens from local train_split.jsonl + cached tokenizer (no download)."""
    train_path = DATA / "train_split.jsonl"
    data_utils_path = DATA_DIR / "data_utils.py"
    if not train_path.exists() or not data_utils_path.exists():
        return None
    try:
        import importlib.util
        from transformers import AutoTokenizer

        model_name = train_sum["Full FT"].get("model_name", "Qwen/Qwen2.5-0.5B-Instruct")
        tok = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        spec = importlib.util.spec_from_file_location("data_utils", data_utils_path)
        data_utils = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(data_utils)
        train_df = pd.read_json(train_path, lines=True)
        eos = tok.eos_token or ""
        lens = [
            len(tok.encode(data_utils.clean_gsm8k_solution(a) + eos, add_special_tokens=False))
            for a in train_df["answer"]
        ]
        return float(np.median(lens))
    except Exception:
        return None


def load_results():
    scores = {
        "Base": json.loads((SCORES / "base_test100_scores.json").read_text(encoding="utf-8")),
        "Soft Prompt": json.loads((SCORES / "prompt_tuning_test100_scores.json").read_text(encoding="utf-8")),
        "LoRA": json.loads((SCORES / "lora_test100_scores.json").read_text(encoding="utf-8")),
        "Full FT": json.loads((SCORES / "full_ft_test100_scores.json").read_text(encoding="utf-8")),
    }
    train_sum = {
        "Soft Prompt": json.loads((SCORES / "prompt_tuning_summary.json").read_text(encoding="utf-8")),
        "LoRA": json.loads((SCORES / "lora_summary.json").read_text(encoding="utf-8")),
        "Full FT": json.loads((SCORES / "full_ft_summary.json").read_text(encoding="utf-8")),
    }
    histories = {
        "Soft Prompt": json.loads((SCORES / "prompt_tuning_history.json").read_text(encoding="utf-8")),
        "LoRA": json.loads((SCORES / "lora_history.json").read_text(encoding="utf-8")),
        "Full FT": json.loads((SCORES / "full_ft_history.json").read_text(encoding="utf-8")),
    }
    preds = {
        "Base": pd.read_json(OUTPUTS / "base_test100_predictions.jsonl", lines=True).sort_values("orig_index").reset_index(drop=True),
        "Soft Prompt": pd.read_json(OUTPUTS / "prompt_tuning_test100_predictions.jsonl", lines=True).sort_values("orig_index").reset_index(drop=True),
        "LoRA": pd.read_json(OUTPUTS / "lora_test100_predictions.jsonl", lines=True).sort_values("orig_index").reset_index(drop=True),
        "Full FT": pd.read_json(OUTPUTS / "full_ft_test100_predictions.jsonl", lines=True).sort_values("orig_index").reset_index(drop=True),
    }
    return scores, train_sum, histories, preds


def plot_dashboard(scores, train_sum):
    """Simple 4-panel overview: Accuracy, Answer Length/Speed, Train Time/Memory, Weights-Only Size."""
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.2))
    all_names = ["Base", "Soft Prompt", "LoRA", "Full FT"]
    tuned = ["Soft Prompt", "LoRA", "Full FT"]

    # Panel A: Accuracy (correct out of 100)
    accs = [scores[n]["correct"] for n in all_names]
    acc_max = max(accs) if accs else 1
    bars = axes[0, 0].bar(all_names, accs, color=[COLORS[n] for n in all_names], width=0.55)
    for b, val in zip(bars, accs):
        axes[0, 0].text(b.get_x() + b.get_width() / 2, val + max(0.8, acc_max * 0.03), f"{val}/100", ha="center", va="bottom", fontsize=10, fontweight="bold")
    axes[0, 0].set_ylim(0, max(10, acc_max * 1.28))
    axes[0, 0].set_ylabel("Correct Answers (out of 100)")
    axes[0, 0].set_title("A. Math Reasoning Score (Higher Is Better)")

    # Panel B: Average Answer Length & Inference Speed
    avg_tok = [scores[n]["avg_gen_tokens"] for n in all_names]
    eval_s = [scores[n]["eval_wall_time_s"] for n in all_names]
    tok_max = max(avg_tok) if avg_tok else 1
    bars = axes[0, 1].bar(all_names, avg_tok, color=[COLORS[n] for n in all_names], width=0.55)
    for b, tok, sec in zip(bars, avg_tok, eval_s):
        axes[0, 1].text(b.get_x() + b.get_width() / 2, tok + max(4, tok_max * 0.02), f"{tok:.0f} tok\n({sec:.1f}s)", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    train_med = get_train_target_median_tokens(train_sum)
    if train_med is not None:
        axes[0, 1].axhline(train_med, color="#111827", ls=":", lw=1.4, label=f"Training target median ({train_med:.0f} tok)")
        axes[0, 1].legend(frameon=True, fontsize=8.5)
    axes[0, 1].set_ylim(0, max(50, tok_max * 1.26))
    axes[0, 1].set_ylabel("Avg Tokens per Answer")
    axes[0, 1].set_title("B. Answer Length & Eval Time (100 Problems)")

    # Panel C: Training Time & Peak GPU Memory
    t_min = [train_sum[n]["train_wall_time_s"] / 60.0 for n in tuned]
    vram = [train_sum[n]["peak_vram_gb"] for n in tuned]
    t_max = max(t_min) if t_min else 1
    v_max = max(vram) if vram else 1
    x = np.arange(len(tuned))
    ax = axes[1, 0]
    b1 = ax.bar(x - 0.18, t_min, width=0.34, color=[COLORS[n] for n in tuned], label="Train Time (min)")
    for b in b1:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(0.8, t_max * 0.02), f"{b.get_height():.0f} min", ha="center", fontsize=8.8, fontweight="bold")
    ax.set_ylabel("Training Time (min, Lower Is Better)")
    ax.set_ylim(0, max(10, t_max * 1.22))
    ax2 = ax.twinx()
    b2 = ax2.bar(x + 0.18, vram, width=0.34, color="#64748B", alpha=0.82, label="Peak VRAM (GiB)")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + max(0.15, v_max * 0.022), f"{b.get_height():.1f}G", ha="center", fontsize=8.8, fontweight="bold", color="#334155")
    ax2.set_ylabel("Peak GPU Memory (GiB)", color="#334155")
    ax2.set_ylim(0, max(2, v_max * 1.25))
    ax2.grid(False)
    ax.set_xticks(x)
    ax.set_xticklabels(tuned)
    ax.set_title("C. Training Time & GPU Memory (Lower Is Better)")

    # Panel D: Weights-Only Size on Disk (log scale, consistent across all 3 tuned models)
    sizes_mb = [get_weights_only_mib(n, train_sum) for n in tuned]
    labels_sz = [
        f"{format_size_label(sz)}\n({format_param_count(int(train_sum[n]['trainable_params']))})"
        for n, sz in zip(tuned, sizes_mb)
    ]
    bars = axes[1, 1].bar(tuned, sizes_mb, color=[COLORS[n] for n in tuned], width=0.52)
    axes[1, 1].set_yscale("log")
    min_sz = max(min(sizes_mb), 1e-4)
    max_sz = max(sizes_mb)
    axes[1, 1].set_ylim(min_sz * 0.25, max_sz * 6.0)
    for b, lb in zip(bars, labels_sz):
        axes[1, 1].text(b.get_x() + b.get_width() / 2, b.get_height() * 1.35, lb, ha="center", va="bottom", fontsize=8.6, fontweight="bold")
    axes[1, 1].set_ylabel("Weights-Only Size on Disk (MiB, log scale)")
    axes[1, 1].set_title("D. Saved Model / Adapter Size (Weights Only)")

    fig.suptitle("Four-Way Comparison Dashboard — Qwen2.5-0.5B-Instruct on GSM8K (100 Test Problems)", fontsize=13.5, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = FIGURES / "four_way_dashboard.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_curves(histories, train_sum):
    ref_sum = train_sum["Full FT"]
    ep1_step = None
    if ref_sum.get("epochs") and ref_sum.get("total_steps"):
        ep1_step = ref_sum["total_steps"] / ref_sum["epochs"]
    elif ref_sum.get("train_examples") and ref_sum.get("effective_batch_size"):
        ep1_step = math.ceil(ref_sum["train_examples"] / ref_sum["effective_batch_size"])

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.3))
    for name in ["Full FT", "LoRA", "Soft Prompt"]:
        tr = pd.DataFrame(histories[name]["train"])
        va = pd.DataFrame(histories[name]["val"])
        axes[0].plot(tr["step"], tr["loss"].rolling(20, min_periods=1).mean(), color=COLORS[name], lw=2.0, label=name)
        axes[1].plot(va["step"], va["val_loss"], color=COLORS[name], marker="o", ms=4.5, lw=2.0, label=f"{name} (best {train_sum[name]['best_val_loss']:.3f})")
    for ax in axes:
        if ep1_step is not None:
            ax.axvline(ep1_step, color="#6B7280", ls=":", lw=1.2, label="Epoch 1 end")
        ax.set_xlabel("Training Step")
        ax.legend(frameon=True, fontsize=8.5)
    axes[0].set_ylabel("Train Loss (smoothed)")
    axes[0].set_title("A. Training Loss")
    axes[1].set_ylabel("Validation Loss (500 held-out)")
    axes[1].set_title("B. Validation Loss")
    fig.suptitle("Learning Curves by Tuning Style", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIGURES / "four_way_learning_curves_simple.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def plot_difficulty(preds):
    base_df = preds["Base"].copy()
    base_df["steps"] = base_df["gold_answer_text"].map(
        lambda s: len([ln for ln in str(s).splitlines() if ln.strip() and not ln.strip().startswith("####")])
    )
    base_df["bucket"] = base_df["steps"].map(
        lambda k: "1–2 steps" if k <= 2 else ("3–4 steps" if k <= 4 else "5+ steps")
    )
    buckets = ["1–2 steps", "3–4 steps", "5+ steps"]
    names = ["Base", "Soft Prompt", "LoRA", "Full FT"]
    x = np.arange(len(buckets))
    w = 0.20

    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    max_val = 0.0
    for i, name in enumerate(names):
        vals = [100.0 * preds[name].loc[base_df["bucket"] == b, "correct"].mean() for b in buckets]
        max_val = max(max_val, max(vals, default=0.0))
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, color=COLORS[name], label=name)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + max(1.0, max_val * 0.02), f"{v:.0f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    counts = [int((base_df["bucket"] == b).sum()) for b in buckets]
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={c} problems)" for b, c in zip(buckets, counts)])
    ax.set_ylim(0, min(115, max(20, max_val * 1.24)))
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Math Accuracy by Problem Difficulty (Steps Needed)")
    ax.legend(frameon=True, ncol=4, loc="upper right", fontsize=8.8)
    plt.tight_layout()
    out = FIGURES / "four_way_by_difficulty.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 160})
    scores, train_sum, histories, preds = load_results()
    plot_dashboard(scores, train_sum)
    plot_curves(histories, train_sum)
    plot_difficulty(preds)
    print("All comparison charts regenerated.")


if __name__ == "__main__":
    main()
