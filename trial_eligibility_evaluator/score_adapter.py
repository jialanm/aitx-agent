"""Problem 4: score a trained QLoRA adapter on a split, with the prompted arm's metrics.

finetune_lora.py scores its adapter on dev only; this scores the saved adapter
on any split (test, for problem 4) the same way: full trial text, label words,
no examples, greedy, thinking off, the first words read as the label. Writes
predictions and metrics beside the adapter.

Usage, on a GPU machine:
    uv run --group hw12 python trial_eligibility_evaluator/score_adapter.py --split test \
        --adapter data/hw12/lora_qwen3_4b/adapter
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from prompt_search import build_messages, load_pairs, metrics, parse_label  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--adapter", default="data/hw12/lora_qwen3_4b/adapter")
    ap.add_argument("--split", default="test", choices=["dev", "test", "train"])
    ap.add_argument("--data", default="data/hw12")
    ap.add_argument("--max-length", type=int, default=3072)
    ap.add_argument("--limit", type=int, default=None, help="score only the first N pairs (smoke test)")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    pairs = load_pairs(Path(args.data) / f"trec_pairs_{args.split}.jsonl")
    if args.limit:
        pairs = pairs[: args.limit]
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    print(f"Loading {args.model} in 4-bit NF4 with adapter {args.adapter}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter)
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, device_map="auto", dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    golds, preds, rows = [], [], []
    t0 = time.time()
    for i, pair in enumerate(pairs, 1):
        prompt = tokenizer.apply_chat_template(build_messages(pair, "full", "words", []), tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=args.max_length).to(model.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=8, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        text = tokenizer.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        pred = parse_label(text, "words")
        golds.append(pair["label"]); preds.append(pred)
        rows.append({"topic_id": pair["topic_id"], "nct_id": pair["nct_id"], "gold": pair["label"], "pred": pred, "raw": text[:80]})
        if i % 20 == 0:
            print(f"  {i}/{len(pairs)} acc so far {sum(g == p for g, p in zip(golds, preds)) / i:.3f}", flush=True)

    m = metrics(golds, preds)
    m.update({"seconds": round(time.time() - t0, 1), "split": args.split, "model": args.model, "adapter": args.adapter,
              "precision": "nf4 4-bit base, bf16 compute (QLoRA)", "decoding": "greedy (do_sample=False)",
              "commit": commit, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    out = Path(args.adapter).parent
    (out / f"{args.split}_predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / f"{args.split}_metrics.json").write_text(json.dumps(m, indent=1) + "\n")
    print(f"{args.split}: acc {m['accuracy']} | macro-F1 {m['macro_f1']} | false-eligible {m['false_eligible_rate']} | unparsed {m['unparsed']} | {m['seconds']}s")


if __name__ == "__main__":
    main()
