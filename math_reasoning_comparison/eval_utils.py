import re, json, math, random
import numpy as np
import pandas as pd
import torch

SYSTEM_PROMPT = (
    "You are a helpful math tutor. Solve the following math problem step by step, "
    "clearly showing your reasoning, and state the final numerical answer clearly at the end."
)

MAX_NEW_TOKENS = 512
DO_SAMPLE = False
SEED = 42

def seed_everything(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def build_messages(question):
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question.strip()},
    ]

def format_prompt(question, tok):
    return tok.apply_chat_template(
        build_messages(question),
        tokenize=False,
        add_generation_prompt=True,
    )

def _parse_numeric_token(raw):
    if raw is None:
        return None
    s = str(raw).strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = s.replace("**", "").replace("*", "")
    s = s.replace(r"\$", "").replace("$", "").replace(",", "").replace(" ", "")
    s = s.replace(r"\%", "").replace("%", "")
    s = s.strip(".,;:!?)(")
    frac = re.fullmatch(r"(-?)\\(?:d?frac)\{(-?\d+(?:\.\d+)?)\}\{(-?\d+(?:\.\d+)?)\}", s)
    if frac:
        sign = -1.0 if frac.group(1) == "-" else 1.0
        denom = float(frac.group(3))
        return sign * float(frac.group(2)) / denom if denom != 0 else None
    # Isolated plain ASCII numeric fraction (avoids dates like 2026/12/26 or paths/URLs)
    ascii_frac = re.fullmatch(r"(-?\d+(?:\.\d+)?)/(-?\d+(?:\.\d+)?)", s)
    if ascii_frac:
        denom = float(ascii_frac.group(2))
        return float(ascii_frac.group(1)) / denom if denom != 0 else None
    try:
        return float(s)
    except ValueError:
        pass
    m = re.search(r"-?\d+(?:\.\d+)?", s)
    if m:
        try:
            return float(m.group(0))
        except ValueError:
            return None
    return None

def _extract_last_boxed(text):
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    i = start
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:
        return None
    return text[start:i - 1]

def extract_gold_answer(answer_text):
    """Parse the reference numerical answer from a GSM8K solution string."""
    m = re.search(r"####\s*([^\n]+)", str(answer_text))
    if not m:
        return None
    return _parse_numeric_token(m.group(1))

def extract_predicted_answer(response_text):
    """
    Extract only the final numerical math answer regardless of output style.
    Checks: #### line -> \\boxed{...} -> explicit final-answer phrase -> last standalone number.
    Returns dict: {"value": float|None, "raw_match": str|None, "method": str}.
    """
    if not response_text:
        return {"value": None, "raw_match": None, "method": "none"}
    text = str(response_text).strip()

    hash_matches = re.findall(r"####\s*([^\n]+)", text)
    if hash_matches:
        raw = hash_matches[-1].strip().strip("*").strip()
        val = _parse_numeric_token(raw)
        if val is not None:
            return {"value": val, "raw_match": raw, "method": "delimiter"}

    boxed = _extract_last_boxed(text)
    if boxed is not None:
        val = _parse_numeric_token(boxed)
        if val is not None:
            return {"value": val, "raw_match": boxed.strip(), "method": "boxed"}

    phrase_matches = re.findall(
        r"(?:final answer|the answer|answer)\s*(?:is|:)\s*\**\s*([^\n]{1,60})",
        text,
        flags=re.IGNORECASE,
    )
    if phrase_matches:
        raw = phrase_matches[-1].strip().strip("*").strip()
        val = _parse_numeric_token(raw)
        if val is not None:
            return {"value": val, "raw_match": raw, "method": "final_phrase"}

    nums = re.findall(
        r"(?<![a-zA-Z0-9.])(-?\d{1,3}(?:,\d{3})*(?:\.\d+)?|-?\d+(?:\.\d+)?)(?!-[a-zA-Z])",
        text,
    )
    if nums:
        raw = nums[-1]
        val = _parse_numeric_token(raw)
        if val is not None:
            return {"value": val, "raw_match": raw, "method": "last_number"}

    return {"value": None, "raw_match": None, "method": "none"}

def answers_match(pred, gold, tol=1e-6):
    if pred is None or gold is None:
        return False
    pf, gf = float(pred), float(gold)
    if not (math.isfinite(pf) and math.isfinite(gf)):
        return False
    return abs(pf - gf) <= tol

def generate_batch(mdl, tok, prompts, max_new_tokens=MAX_NEW_TOKENS):
    inputs = tok(prompts, return_tensors="pt", padding=True, truncation=False).to(mdl.device)
    input_len = inputs["input_ids"].shape[1]
    gen_cfg = getattr(mdl, "generation_config", None)
    eos_ids = getattr(gen_cfg, "eos_token_id", None)
    if eos_ids is None:
        eos_set = set()
    elif isinstance(eos_ids, int):
        eos_set = {eos_ids}
    else:
        eos_set = set(eos_ids)
    with torch.inference_mode():
        output_ids = mdl.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=eos_ids,
            use_cache=True,
        )
    gen_ids = output_ids[:, input_len:]
    texts = tok.batch_decode(gen_ids, skip_special_tokens=True)
    gen_lens, truncated = [], []
    for row in gen_ids.tolist():
        hit_eos = False
        for k, tid in enumerate(row):
            if tid in eos_set:
                gen_lens.append(k + 1)
                truncated.append(False)
                hit_eos = True
                break
        if not hit_eos:
            gen_lens.append(len(row))
            truncated.append(True)
    return texts, gen_lens, truncated

def summarize_predictions(pred_path, total_time_s=None, batch_size=None):
    with open(pred_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    df = pd.DataFrame(rows).sort_values("orig_index").reset_index(drop=True)
    n = len(df)
    corr = df["correct"].astype(int).to_numpy()
    rng = np.random.default_rng(SEED)
    boot = rng.choice(corr, size=(10000, n), replace=True).mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot, [2.5, 97.5])

    summary = {
        "n_examples": int(n),
        "correct": int(df["correct"].sum()),
        "incorrect": int((~df["correct"]).sum()),
        "accuracy": float(df["correct"].mean()),
        "ci_95_bootstrap": [float(ci_lo), float(ci_hi)],
        "n_truncated": int(df["truncated"].sum()),
        "truncation_rate": float(df["truncated"].mean()),
        "n_unextracted": int(df["pred_num"].isna().sum()),
        "avg_gen_tokens": float(df["gen_tokens"].mean()),
        "median_gen_tokens": float(df["gen_tokens"].median()),
        "total_gen_tokens": int(df["gen_tokens"].sum()),
        "system_prompt": SYSTEM_PROMPT,
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": DO_SAMPLE,
        "seed": SEED,
    }
    if total_time_s is not None:
        summary["eval_wall_time_s"] = float(total_time_s)
        summary["tokens_per_s"] = float(summary["total_gen_tokens"] / total_time_s) if total_time_s > 0 else None
        summary["ms_per_example"] = float(1000.0 * total_time_s / n) if n > 0 else None
    if batch_size is not None:
        summary["batch_size"] = int(batch_size)
    return summary, df
