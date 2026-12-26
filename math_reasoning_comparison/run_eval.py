import argparse, gc, json, os, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project_dir", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default=None)
    parser.add_argument("--split_file", type=str, required=True)
    parser.add_argument("--run_name", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=100)
    parser.add_argument("--device", type=str, default=None, help="Target device (default: cuda:0 if available else cpu)")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    project_dir = Path(args.project_dir)
    if str(project_dir) not in sys.path:
        sys.path.insert(0, str(project_dir))
    import eval_utils

    out_path = project_dir / "outputs" / f"{args.run_name}_predictions.jsonl"
    score_path = project_dir / "scores" / f"{args.run_name}_scores.json"
    status_path = project_dir / "logs" / f"{args.run_name}_status.json"
    timing_path = project_dir / "logs" / f"{args.run_name}_timing.json"
    for d in (out_path.parent, score_path.parent, status_path.parent, timing_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    if args.fresh:
        for p in [out_path, score_path, timing_path]:
            if p.exists():
                p.unlink()

    def write_status(state, **extra):
        payload = {"state": state, "run_name": args.run_name, "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
        status_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    try:
        eval_utils.seed_everything(eval_utils.SEED)
        df = pd.read_json(args.split_file, lines=True)
        total_n = len(df)

        done_ids = set()
        if out_path.exists():
            with open(out_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        done_ids.add(int(json.loads(line)["orig_index"]))
                    except json.JSONDecodeError:
                        continue

        prev_elapsed = 0.0
        batch_stats = []
        if timing_path.exists():
            tprev = json.loads(timing_path.read_text(encoding="utf-8"))
            prev_elapsed = float(tprev.get("elapsed_s", 0.0))
            batch_stats = tprev.get("batch_stats", [])

        remaining_df = df[~df["orig_index"].astype(int).isin(done_ids)].copy()
        print(f"[{args.run_name}] Total={total_n}, Already done={len(done_ids)}, Remaining={len(remaining_df)}", flush=True)
        write_status("running", done=len(done_ids), total=total_n, batch_size=args.batch_size)

        if len(remaining_df) > 0:
            t_load = time.time()
            tok = AutoTokenizer.from_pretrained(args.model_path)
            tok.padding_side = "left"
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token

            model_dtype = torch.float16 if use_cuda else torch.float32
            mdl = AutoModelForCausalLM.from_pretrained(
                args.model_path,
                dtype=model_dtype,
                device_map=device,
            )
            if args.adapter_path:
                from peft import PeftModel
                adapter_cfg_path = Path(args.adapter_path) / "adapter_config.json"
                peft_type = ""
                if adapter_cfg_path.exists():
                    peft_type = str(json.loads(adapter_cfg_path.read_text(encoding="utf-8")).get("peft_type", "")).upper()
                if peft_type in {"PROMPT_TUNING", "PREFIX_TUNING", "P_TUNING"}:
                    print(f"[{args.run_name}] Loading {peft_type} adapter from {args.adapter_path} (no merge_and_unload)...", flush=True)
                    mdl = PeftModel.from_pretrained(mdl, args.adapter_path)
                else:
                    print(f"[{args.run_name}] Merging {peft_type or 'LoRA'} adapter from {args.adapter_path}...", flush=True)
                    mdl = PeftModel.from_pretrained(mdl, args.adapter_path)
                    mdl = mdl.merge_and_unload()
            mdl.eval()
            gpu_label = torch.cuda.get_device_name(0) if use_cuda else device
            vram_gb = (torch.cuda.memory_allocated() / 1024**3) if use_cuda else 0.0
            print(f"[{args.run_name}] Model loaded in {time.time()-t_load:.2f}s | device={gpu_label} | VRAM={vram_gb:.3f} GiB", flush=True)

            prompts = [eval_utils.format_prompt(q, tok) for q in remaining_df["question"]]
            plens = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
            order = np.argsort(plens)
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()

            n_batches = (len(order) + args.batch_size - 1) // args.batch_size
            done_count = len(done_ids)
            elapsed_total = prev_elapsed

            with open(out_path, "a", encoding="utf-8") as fout:
                for b in range(n_batches):
                    b_order = order[b * args.batch_size : (b + 1) * args.batch_size]
                    b_prompts = [prompts[i] for i in b_order]
                    t0 = time.time()
                    texts, gen_lens, truncated = eval_utils.generate_batch(
                        mdl, tok, b_prompts, max_new_tokens=eval_utils.MAX_NEW_TOKENS
                    )
                    dt = time.time() - t0
                    elapsed_total += dt

                    b_correct = 0
                    for local_i, row_pos in enumerate(b_order):
                        row = remaining_df.iloc[row_pos]
                        gold_num = eval_utils.extract_gold_answer(row["answer"])
                        ext = eval_utils.extract_predicted_answer(texts[local_i])
                        is_ok = eval_utils.answers_match(ext["value"], gold_num)
                        b_correct += int(is_ok)
                        rec = {
                            "orig_index": int(row["orig_index"]),
                            "prompt_tokens": int(plens[row_pos]),
                            "question": row["question"],
                            "gold_answer_text": row["answer"],
                            "gold_num": gold_num,
                            "response": texts[local_i],
                            "pred_num": ext["value"],
                            "raw_match": ext["raw_match"],
                            "extraction_method": ext["method"],
                            "correct": bool(is_ok),
                            "gen_tokens": int(gen_lens[local_i]),
                            "truncated": bool(truncated[local_i]),
                        }
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

                    fout.flush()
                    os.fsync(fout.fileno())
                    done_count += len(b_order)
                    peak_gb = (torch.cuda.max_memory_allocated() / (1024 ** 3)) if use_cuda else 0.0
                    b_tok = int(sum(gen_lens))
                    tok_per_s = (b_tok / dt) if dt > 0 else 0.0
                    batch_stats.append({
                        "batch": int(b + 1),
                        "n": int(len(b_order)),
                        "correct": int(b_correct),
                        "incorrect": int(len(b_order) - b_correct),
                        "truncated": int(sum(truncated)),
                        "seconds": float(dt),
                        "tokens_per_s": float(tok_per_s),
                        "peak_vram_gb": float(peak_gb),
                    })
                    timing_path.write_text(json.dumps({"elapsed_s": elapsed_total, "peak_vram_gb": peak_gb, "batch_stats": batch_stats}, indent=2), encoding="utf-8")
                    print(
                        f"[{args.run_name}] Batch {b+1}/{n_batches} (n={len(b_order)}) | {dt:.1f}s | {tok_per_s:.1f} tok/s | "
                        f"correct={b_correct}, incorrect={len(b_order)-b_correct} ({100*b_correct/len(b_order):.1f}%) | "
                        f"trunc={sum(truncated)} | peak_VRAM={peak_gb:.2f} GiB | progress={done_count}/{total_n}",
                        flush=True,
                    )
                    write_status("running", done=done_count, total=total_n, batch=b+1, n_batches=n_batches, elapsed_s=elapsed_total, peak_vram_gb=peak_gb)

            del mdl
            gc.collect()
            if use_cuda:
                torch.cuda.empty_cache()

        tmeta = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.exists() else {}
        summary, res_df = eval_utils.summarize_predictions(
            out_path,
            total_time_s=tmeta.get("elapsed_s"),
            batch_size=args.batch_size,
        )
        summary["run_name"] = args.run_name
        summary["model_path"] = args.model_path
        summary["adapter_path"] = args.adapter_path
        summary["split_file"] = args.split_file
        summary["peak_vram_gb"] = tmeta.get("peak_vram_gb")
        summary["gpu_name"] = torch.cuda.get_device_name(0) if use_cuda else "cpu"
        summary["predictions_path"] = str(out_path)

        score_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[{args.run_name}] COMPLETED — {summary['correct']} correct / {summary['incorrect']} incorrect ({100*summary['accuracy']:.2f}%)", flush=True)
        print(f"[{args.run_name}] Saved scores to {score_path}", flush=True)
        write_status("completed", done=len(res_df), total=total_n, score_path=str(score_path))

    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        print(f"[{args.run_name}] ERROR:\n{tb}", flush=True)
        write_status("failed", error=str(e), traceback=tb)
        raise

if __name__ == "__main__":
    main()
