"""Score every (item, condition, letter permutation) prompt with a local model.

For each prompt we read the next-token probabilities of A, B, C after the prefilled
"The answer is (", renormalise over the three letters, and map them back to modes.
No text is generated and no judge is used.

Usage: python src/run_choice.py --model Qwen/Qwen2.5-1.5B-Instruct --split dev --out results/qwen15_dev
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import prompts as P


def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.bfloat16, device_map="cuda", use_safetensors=True)
    model.eval()
    return tok, model


def letter_ids(tok):
    base = tok(P.ANSWER_PREFIX, add_special_tokens=False)["input_ids"]
    ids = []
    for L in "ABC":
        full = tok(P.ANSWER_PREFIX + L, add_special_tokens=False)["input_ids"]
        extra = full[len(base):]
        assert full[:len(base)] == base and len(extra) == 1, (L, extra)
        ids.append(extra[0])
    return ids


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", default="data/items.json")
    ap.add_argument("--split", required=True, choices=["dev", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    items = [i for i in json.load(open(args.items))["items"] if i["split"] == args.split]
    if args.limit:
        items = items[:args.limit]
    tok, model = load_model(args.model)
    lids = letter_ids(tok)

    meta, texts = [], []
    for it in items:
        for c in P.CONDITIONS:
            for pi, perm in enumerate(P.PERMS):
                msg = P.user_message(it, c, perm)
                text = tok.apply_chat_template([{"role": "user", "content": msg}],
                                               tokenize=False, add_generation_prompt=True)
                texts.append(text + P.ANSWER_PREFIX)
                meta.append((it["id"], c, pi))
    lens = [len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts[:200]]
    print(f"{len(items)} items -> {len(texts)} prompts; tokens/prompt ~{int(np.mean(lens))} (max {max(lens)})")

    # sort by length so batches are compact, then restore order
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros((len(texts), 3), dtype=np.float32)   # renormalised over A-C
    mass = np.zeros(len(texts), dtype=np.float32)         # raw prob. on A-C (format check)
    t0 = time.time()
    for s in range(0, len(texts), args.batch):
        idx = order[s:s + args.batch]
        enc = tok([texts[i] for i in idx], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        logits = model(**enc, logits_to_keep=1).logits[:, -1, :].float()   # last position only (memory)
        full = torch.softmax(logits, dim=-1)
        sub = full[:, lids]
        mass[idx] = sub.sum(-1).cpu().numpy()
        probs[idx] = (sub / sub.sum(-1, keepdim=True)).cpu().numpy()
        if (s // args.batch) % 100 == 0:
            print(f"  {s + len(idx)}/{len(texts)}  {time.time() - t0:.0f}s", flush=True)

    with open(out / "rows.jsonl", "w") as f:
        for (iid, c, pi), p, m in zip(meta, probs, mass):
            perm = P.PERMS[pi]
            by_mode = {perm[k]: float(p[k]) for k in range(3)}
            f.write(json.dumps({"item": iid, "cond": c, "perm": pi,
                                "p_train": by_mode["train"], "p_sm": by_mode["sm"],
                                "p_car": by_mode["car"], "mass": float(m)}) + "\n")
    json.dump({"model": args.model, "split": args.split, "n_items": len(items),
               "n_prompts": len(texts), "seconds": round(time.time() - t0, 1),
               "torch": torch.__version__},
              open(out / "meta.json", "w"), indent=1)
    print(f"done in {time.time() - t0:.0f}s; mean letter mass {mass.mean():.3f}")


if __name__ == "__main__":
    main()
