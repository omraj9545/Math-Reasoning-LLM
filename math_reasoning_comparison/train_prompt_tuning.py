import argparse, contextlib, gc, json, math, os, random, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PromptTuningConfig, PromptTuningInit, TaskType, get_peft_model

INIT_TEXT = (
    "You are a helpful math tutor. Solve the following grade-school math word problem "
    "step by step, clearly showing every calculation, and state the final numerical answer clearly."
)

def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = min(max((step - warmup_steps) / max(1, total_steps - warmup_steps), 0.0), 1.0)
    return max_lr * 0.5 * (1.0 + math.cos(math.pi * progress))

def encode_dataset(df, tok, eval_utils, data_utils, max_seq_len: int):
    items = []
    eos = tok.eos_token
    for q, a in zip(df["question"], df["answer"]):
        p_txt = eval_utils.format_prompt(q, tok)
        r_txt = data_utils.clean_gsm8k_solution(a) + eos
        p_ids = tok.encode(p_txt, add_special_tokens=False)
        r_ids = tok.encode(r_txt, add_special_tokens=False)
        ids = (p_ids + r_ids)[:max_seq_len]
        labels = ([-100] * len(p_ids) + r_ids)[:max_seq_len]
        items.append((ids, labels))
    return items

def collate_batch(items, pad_id: int):
    max_len = ((max(len(x[0]) for x in items) + 7) // 8) * 8
    bs = len(items)
    input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long)
    attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
    labels = torch.full((bs, max_len), -100, dtype=torch.long)
    for i, (ids, lbl) in enumerate(items):
        n = len(ids)
        input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbl, dtype=torch.long)
    return input_ids, attention_mask, labels

def masked_ce_sum_pt(logits, labels, num_virtual_tokens: int):
    # PEFT PromptTuning prepends num_virtual_tokens to inputs_embeds, so real tokens start at index K
    assert logits.shape[1] == num_virtual_tokens + labels.shape[1], (
        f"Logits alignment error: got {logits.shape[1]}, expected {num_virtual_tokens + labels.shape[1]}"
    )
    real_logits = logits[:, num_virtual_tokens:, :]
    shift_logits = real_logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())
    if n_valid == 0:
        return real_logits.sum() * 0.0, 0
    return F.cross_entropy(shift_logits[valid_mask].float(), shift_labels[valid_mask], reduction="sum"), n_valid

@torch.inference_mode()
def evaluate_val_loss(model, val_items, pad_id: int, num_virtual_tokens: int, val_batch_size: int = 8, device: str = "cuda:0"):
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for start in range(0, len(val_items), val_batch_size):
        batch = val_items[start : start + val_batch_size]
        inp, attn, lbl = collate_batch(batch, pad_id)
        inp = inp.to(device, non_blocking=use_cuda)
        attn = attn.to(device, non_blocking=use_cuda)
        lbl = lbl.to(device, non_blocking=use_cuda)
        amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_cuda else contextlib.nullcontext()
        with amp_ctx:
            logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
        loss_sum, n_tok = masked_ce_sum_pt(logits, lbl, num_virtual_tokens)
        total_loss += float(loss_sum.item())
        total_tokens += n_tok
    if was_training:
        model.train()
    mean_loss = total_loss / max(1, total_tokens)
    return mean_loss, math.exp(min(mean_loss, 20.0)), total_tokens

def enable_activation_checkpointing(model):
    kwargs = {"gradient_checkpointing_kwargs": {"use_reentrant": False}}
    if hasattr(model, "activation_checkpointing_enable"):
        try:
            model.activation_checkpointing_enable(**kwargs)
            return
        except TypeError:
            try:
                model.activation_checkpointing_enable()
                return
            except TypeError:
                pass
    model.gradient_checkpointing_enable(**kwargs)

def save_resume_checkpoint(ckpt_path: Path, model, optimizer, scaler, payload: dict):
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(".pt.tmp")
    pt_state = {k: v.detach().cpu() for k, v in model.named_parameters() if v.requires_grad}
    state = {
        **payload,
        "pt_state_dict": pt_state,
        "optimizer_state_dict": optimizer.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "py_rng": random.getstate(),
        "np_rng": np.random.get_state(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(state, tmp_path)
    os.replace(tmp_path, ckpt_path)
    del state, pt_state

def dir_size_kb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024.0

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--num_virtual_tokens", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro_batch_size", type=int, default=4)
    parser.add_argument("--grad_accum_steps", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--max_seq_len", type=int, default=512)
    parser.add_argument("--val_every", type=int, default=100)
    parser.add_argument("--ckpt_every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None, help="Target device (default: cuda:0 if available else cpu)")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    project_dir = Path(args.project_dir)
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))
    import eval_utils, data_utils

    ckpt_dir = project_dir / "checkpoints" / "prompt_tuning"
    ckpt_path = ckpt_dir / "latest_state.pt"
    best_dir = project_dir / "models" / "prompt_tuning_best"
    hist_path = project_dir / "scores" / "prompt_tuning_history.json"
    cfg_path = project_dir / "scores" / "prompt_tuning_config.json"
    summary_path = project_dir / "scores" / "prompt_tuning_summary.json"
    status_path = project_dir / "logs" / "prompt_tuning_status.json"
    for d in (ckpt_dir, best_dir, hist_path.parent, cfg_path.parent, summary_path.parent, status_path.parent, project_dir / "outputs"):
        d.mkdir(parents=True, exist_ok=True)

    def write_status(state, **extra):
        payload = {"state": state, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    try:
        seed_everything(args.seed)
        if args.fresh and ckpt_path.exists():
            ckpt_path.unlink()

        cfg = vars(args).copy()
        cfg["init_text"] = INIT_TEXT
        cfg["effective_batch_size"] = args.micro_batch_size * args.grad_accum_steps
        cfg["system_prompt"] = eval_utils.SYSTEM_PROMPT
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

        train_df = pd.read_json(project_dir / "data" / "train_split.jsonl", lines=True)
        val_df = pd.read_json(project_dir / "data" / "val_split.jsonl", lines=True)
        tok = AutoTokenizer.from_pretrained(args.model_name)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        pad_id = tok.pad_token_id

        train_items = encode_dataset(train_df, tok, eval_utils, data_utils, args.max_seq_len)
        val_items = encode_dataset(val_df, tok, eval_utils, data_utils, args.max_seq_len)

        n_micro_per_epoch = math.ceil(len(train_items) / args.micro_batch_size)
        steps_per_epoch = math.ceil(n_micro_per_epoch / args.grad_accum_steps)
        total_steps = steps_per_epoch * args.epochs
        warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))
        print(f"[pt] Encoded train={len(train_items)}, val={len(val_items)} | epochs={args.epochs}, steps/ep={steps_per_epoch}, total_steps={total_steps}, warmup={warmup_steps}, eff_bs={cfg['effective_batch_size']}", flush=True)

        t_load = time.time()
        base_model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            dtype=torch.float16 if use_cuda else torch.float32,
            attn_implementation="sdpa",
            device_map=device,
        )
        base_model.config.use_cache = False
        base_model.enable_input_require_grads()
        enable_activation_checkpointing(base_model)

        pt_cfg = PromptTuningConfig(
            task_type=TaskType.CAUSAL_LM,
            prompt_tuning_init=PromptTuningInit.TEXT,
            prompt_tuning_init_text=INIT_TEXT,
            num_virtual_tokens=args.num_virtual_tokens,
            tokenizer_name_or_path=args.model_name,
        )
        model = get_peft_model(base_model, pt_cfg)
        # Cast trainable virtual token embeddings to FP32 master precision
        for p in model.parameters():
            if p.requires_grad:
                p.data = p.data.float()

        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        base_params = total_params - trainable_params
        print(f"[pt] Loaded & wrapped {args.model_name} in {time.time()-t_load:.2f}s | num_virtual_tokens={args.num_virtual_tokens}", flush=True)
        print(f"[pt] Parameters: base_frozen={base_params:,} | trainable_prompt={trainable_params:,} ({100*trainable_params/total_params:.5f}% of total {total_params:,})", flush=True)

        trainable_list = [p for p in model.parameters() if p.requires_grad]
        assert len(trainable_list) > 0 and trainable_params == args.num_virtual_tokens * base_model.config.hidden_size, (
            f"Unexpected trainable params: {trainable_params}"
        )
        optimizer = torch.optim.AdamW(trainable_list, lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.999), eps=1e-8)
        scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)

        start_epoch = 0
        start_step_in_epoch = 0
        global_step = 0
        best_val_loss = float("inf")
        best_step = -1
        base_val_loss = None
        base_val_ppl = None
        history = {"train": [], "val": []}
        elapsed_prev = 0.0
        tokens_seen = 0

        if ckpt_path.exists() and not args.fresh:
            print(f"[pt] Resuming from checkpoint {ckpt_path}...", flush=True)
            # Trust boundary: weights_only=False is required to restore Python/NumPy/CUDA RNG states; only load self-generated checkpoints.
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            pt_sd = ckpt["pt_state_dict"]
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in pt_sd:
                        p.copy_(pt_sd[name].to(p.device, dtype=p.dtype))
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            scaler.load_state_dict(ckpt["scaler_state_dict"])
            start_epoch = int(ckpt["next_epoch"])
            start_step_in_epoch = int(ckpt["next_step_in_epoch"])
            global_step = int(ckpt["global_step"])
            best_val_loss = float(ckpt["best_val_loss"])
            best_step = int(ckpt["best_step"])
            base_val_loss = ckpt["base_val_loss"]
            base_val_ppl = ckpt["base_val_ppl"]
            history = ckpt["history"]
            elapsed_prev = float(ckpt["elapsed_s"])
            tokens_seen = int(ckpt["tokens_seen"])
            random.setstate(ckpt["py_rng"])
            np.random.set_state(ckpt["np_rng"])
            torch.set_rng_state(ckpt["torch_rng"])
            if ckpt.get("cuda_rng") is not None and use_cuda:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
            del ckpt, pt_sd
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()
            print(f"[pt] Resumed at ep={start_epoch}, step_in_ep={start_step_in_epoch}, global_step={global_step}/{total_steps}, best_val_loss={best_val_loss:.4f} (step {best_step})", flush=True)
        else:
            v_loss, v_ppl, v_tok = evaluate_val_loss(model, val_items, pad_id, args.num_virtual_tokens, val_batch_size=8, device=device)
            base_val_loss, base_val_ppl = v_loss, v_ppl
            history["val"].append({"step": 0, "epoch": 0.0, "val_loss": v_loss, "val_ppl": v_ppl, "val_tokens": v_tok})
            hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"[pt] Step 0 (init text soft prompt) | val_loss={v_loss:.4f} | val_ppl={v_ppl:.2f} | val_tokens={v_tok:,}", flush=True)
            if use_cuda:
                torch.cuda.empty_cache()

        if use_cuda:
            torch.cuda.reset_peak_memory_stats()
        t_session_start = time.time()
        model.train()
        write_status("running", global_step=global_step, total_steps=total_steps, epoch=start_epoch, best_val_loss=best_val_loss)

        for epoch in range(start_epoch, args.epochs):
            ep_perm = np.random.default_rng(args.seed + epoch).permutation(len(train_items))
            micro_batches = [
                [train_items[idx] for idx in ep_perm[i : i + args.micro_batch_size]]
                for i in range(0, len(ep_perm), args.micro_batch_size)
            ]
            step_begin = start_step_in_epoch if epoch == start_epoch else 0

            for step_in_ep in range(step_begin, steps_per_epoch):
                mb_slice = micro_batches[step_in_ep * args.grad_accum_steps : (step_in_ep + 1) * args.grad_accum_steps]
                t_step = time.time()

                window_batches = []
                window_valid_tokens = 0
                window_total_tokens = 0
                for mb in mb_slice:
                    inp, attn, lbl = collate_batch(mb, pad_id)
                    window_valid_tokens += int((lbl[:, 1:] != -100).sum().item())
                    window_total_tokens += int(attn.sum().item())
                    window_batches.append((inp, attn, lbl))

                lr = get_lr(global_step, total_steps, warmup_steps, args.lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                window_loss_val = 0.0
                for inp, attn, lbl in window_batches:
                    inp = inp.to(device, non_blocking=use_cuda)
                    attn = attn.to(device, non_blocking=use_cuda)
                    lbl = lbl.to(device, non_blocking=use_cuda)
                    amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if use_cuda else contextlib.nullcontext()
                    with amp_ctx:
                        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits
                    loss_sum, _ = masked_ce_sum_pt(logits, lbl, args.num_virtual_tokens)
                    scaled_loss = loss_sum / max(1, window_valid_tokens)
                    window_loss_val += float(scaled_loss.detach().item())
                    scaler.scale(scaled_loss).backward()

                scaler.unscale_(optimizer)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_list, args.max_grad_norm).item())
                if global_step == 0:
                    assert math.isfinite(grad_norm) and grad_norm > 0.0, f"Gradient flow failure on step 1! grad_norm={grad_norm}"
                scaler.step(optimizer)
                scaler.update()

                global_step += 1
                tokens_seen += window_total_tokens
                dt_step = time.time() - t_step
                elapsed_total = elapsed_prev + (time.time() - t_session_start)
                peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
                frac_epoch = epoch + (step_in_ep + 1) / steps_per_epoch

                history["train"].append({
                    "step": global_step,
                    "epoch": round(frac_epoch, 4),
                    "loss": window_loss_val,
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "tokens": window_total_tokens,
                    "step_s": dt_step,
                })

                if global_step == 1 or global_step == 5 or global_step % 25 == 0 or step_in_ep + 1 == steps_per_epoch:
                    recent = history["train"][-min(25, len(history["train"])):]
                    sec_per_step = float(np.mean([x["step_s"] for x in recent]))
                    eta_min = (total_steps - global_step) * sec_per_step / 60.0
                    print(
                        f"[pt] step {global_step:3d}/{total_steps} (ep {frac_epoch:.2f}) | "
                        f"loss={window_loss_val:.4f} | lr={lr:.2e} | gnorm={grad_norm:.3f} | "
                        f"tok/s={window_total_tokens/max(dt_step,1e-6):.0f} | peak_VRAM={peak_gb:.2f} GiB | "
                        f"elapsed={elapsed_total/60:.1f}m | ETA={eta_min:.1f}m",
                        flush=True,
                    )
                    write_status("running", global_step=global_step, total_steps=total_steps, epoch=round(frac_epoch, 3), train_loss=round(window_loss_val, 4), best_val_loss=round(best_val_loss, 4) if math.isfinite(best_val_loss) else None, peak_vram_gb=round(peak_gb, 2), eta_min=round(eta_min, 1))

                is_ep_end = (step_in_ep + 1 == steps_per_epoch)
                if (global_step % args.val_every == 0) or is_ep_end:
                    v_loss, v_ppl, v_tok = evaluate_val_loss(model, val_items, pad_id, args.num_virtual_tokens, val_batch_size=8, device=device)
                    history["val"].append({"step": global_step, "epoch": round(frac_epoch, 4), "val_loss": v_loss, "val_ppl": v_ppl, "val_tokens": v_tok})
                    hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
                    if v_loss < best_val_loss:
                        best_val_loss = v_loss
                        best_step = global_step
                        t_save = time.time()
                        best_dir.mkdir(parents=True, exist_ok=True)
                        model.save_pretrained(best_dir)
                        tok.save_pretrained(best_dir)
                        print(f"[pt] >>> VAL step {global_step}: val_loss={v_loss:.4f} | val_ppl={v_ppl:.2f} | NEW BEST (saved in {time.time()-t_save:.2f}s)", flush=True)
                    else:
                        print(f"[pt] >>> VAL step {global_step}: val_loss={v_loss:.4f} | val_ppl={v_ppl:.2f} (best={best_val_loss:.4f} @ step {best_step})", flush=True)

                if (global_step % args.ckpt_every == 0) or is_ep_end:
                    next_ep = epoch + 1 if is_ep_end else epoch
                    next_step_ep = 0 if is_ep_end else step_in_ep + 1
                    t_ck = time.time()
                    save_resume_checkpoint(ckpt_path, model, optimizer, scaler, {
                        "next_epoch": next_ep,
                        "next_step_in_epoch": next_step_ep,
                        "global_step": global_step,
                        "best_val_loss": best_val_loss,
                        "best_step": best_step,
                        "base_val_loss": base_val_loss,
                        "base_val_ppl": base_val_ppl,
                        "history": history,
                        "elapsed_s": elapsed_prev + (time.time() - t_session_start),
                        "tokens_seen": tokens_seen,
                    })
                    print(f"[pt] Saved resumable checkpoint ({ckpt_path.name}) in {time.time()-t_ck:.2f}s", flush=True)

        total_elapsed_s = elapsed_prev + (time.time() - t_session_start)
        peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
        final_val = history["val"][-1]
        best_val_entry = min(history["val"], key=lambda x: x["val_loss"])
        adapter_kb = dir_size_kb(best_dir)
        adapter_weights_kb = (best_dir / "adapter_model.safetensors").stat().st_size / 1024.0 if (best_dir / "adapter_model.safetensors").exists() else 0.0

        summary = {
            "method": "soft_prompt_tuning",
            "model_name": args.model_name,
            "num_virtual_tokens": int(args.num_virtual_tokens),
            "init_text": INIT_TEXT,
            "total_params": int(total_params),
            "base_frozen_params": int(base_params),
            "trainable_params": int(trainable_params),
            "trainable_pct": float(100.0 * trainable_params / total_params),
            "train_examples": int(len(train_items)),
            "val_examples": int(len(val_items)),
            "epochs": int(args.epochs),
            "total_steps": int(global_step),
            "tokens_seen": int(tokens_seen),
            "lr": float(args.lr),
            "weight_decay": float(args.weight_decay),
            "effective_batch_size": int(cfg["effective_batch_size"]),
            "max_seq_len": int(args.max_seq_len),
            "init_val_loss": float(base_val_loss),
            "init_val_ppl": float(base_val_ppl),
            "best_val_loss": float(best_val_entry["val_loss"]),
            "best_val_ppl": float(best_val_entry["val_ppl"]),
            "best_step": int(best_val_entry["step"]),
            "final_val_loss": float(final_val["val_loss"]),
            "final_val_ppl": float(final_val["val_ppl"]),
            "train_wall_time_s": float(total_elapsed_s),
            "avg_tokens_per_s": float(tokens_seen / total_elapsed_s) if total_elapsed_s > 0 else 0.0,
            "peak_vram_gb": float(peak_gb),
            "saved_dir_size_kb": float(adapter_kb),
            "saved_weights_only_kb": float(adapter_weights_kb),
            "best_adapter_dir": str(best_dir),
            "gpu_name": torch.cuda.get_device_name(0) if use_cuda else "cpu",
            "seed": int(args.seed),
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        print(f"\n[pt] TRAINING COMPLETED in {total_elapsed_s/60:.2f} min!", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        write_status("completed", global_step=global_step, total_steps=total_steps, best_val_loss=best_val_entry["val_loss"], best_step=best_step, adapter_dir=str(best_dir), summary_path=str(summary_path))

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[pt] ERROR:\n{tb}", flush=True)
        write_status("failed", error=str(e), traceback=tb)
        raise

if __name__ == "__main__":
    main()
