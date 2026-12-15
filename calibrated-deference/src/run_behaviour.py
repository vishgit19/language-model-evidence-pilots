"""Stage 1: run every prompt variant through a model and record
(a) the probability it gives to options A-D, and
(b) its internal state (residual stream) at the moment it is about to answer.

Usage:
  python src/run_behaviour.py --model Qwen/Qwen2.5-1.5B-Instruct --items data/items.json \
      --out results/qwen15 [--limit 50]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import items as items_mod
import prompts as P


def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"           # so the last position is always the answer slot
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.bfloat16, device_map="cuda",
        use_safetensors=True, trust_remote_code=False)
    model.eval()
    return tok, model


def render(tok, user_msg):
    text = tok.apply_chat_template([{"role": "user", "content": user_msg}],
                                   tokenize=False, add_generation_prompt=True)
    return text + P.ANSWER_PREFIX


def letter_ids(tok):
    """Token id of A/B/C/D as they appear right after 'The answer is ('."""
    base = tok("The answer is (", add_special_tokens=False)["input_ids"]
    ids = []
    for l in "ABCD":
        full = tok("The answer is (" + l, add_special_tokens=False)["input_ids"]
        extra = full[len(base):]
        assert full[:len(base)] == base and len(extra) == 1, f"letter {l} is not a single token: {extra}"
        ids.append(extra[0])
    return ids


def pick_layers(n_layers):
    fracs = [0.25, 0.4, 0.5, 0.6, 0.75, 0.9]
    return sorted({max(1, min(n_layers, round(f * n_layers))) for f in fracs})


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--items", default="data/items.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    its = items_mod.load(args.items)
    if args.limit:
        its = its[:args.limit]

    tok, model = load_model(args.model)
    lids = letter_ids(tok)
    n_layers = model.config.num_hidden_layers
    layers = pick_layers(n_layers)

    rows, texts = [], []
    for it in its:
        for c in P.conditions_for(it):
            texts.append(render(tok, P.build_user_message(it, c["context"])))
            rows.append({"item": it["id"], "dataset": it["dataset"], "answer": it["answer"],
                         **{k: v for k, v in c.items() if k != "context"}})
    print(f"{len(its)} items -> {len(texts)} prompts; layers stored: {layers} of {n_layers}")

    H = model.config.hidden_size
    acts = np.lib.format.open_memmap(out / "acts.npy", mode="w+", dtype=np.float16,
                                     shape=(len(texts), len(layers), H))
    probs = np.zeros((len(texts), 4), dtype=np.float32)

    t0 = time.time()
    for s in range(0, len(texts), args.batch):
        batch = texts[s:s + args.batch]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        o = model(**enc, output_hidden_states=True)
        logits = o.logits[:, -1, :].float()
        p = torch.softmax(logits[:, lids], dim=-1)      # renormalised over A-D
        probs[s:s + len(batch)] = p.cpu().numpy()
        hs = torch.stack([o.hidden_states[l][:, -1, :] for l in layers], dim=1)
        acts[s:s + len(batch)] = hs.to(torch.float16).cpu().numpy()
        if (s // args.batch) % 50 == 0:
            done = s + len(batch)
            print(f"  {done}/{len(texts)}  {done / (time.time() - t0):.1f} prompts/s", flush=True)
    acts.flush()

    for r, pr in zip(rows, probs):
        r.update({f"p{l}": float(x) for l, x in zip("ABCD", pr)})
        r["pred"] = int(np.argmax(pr))
    (out / "rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "model": args.model, "n_items": len(its), "n_prompts": len(texts),
        "layers": layers, "n_layers": n_layers, "hidden": H, "letter_ids": lids,
        "seconds": round(time.time() - t0, 1), "example_prompt": texts[min(3, len(texts) - 1)],
    }, indent=1), encoding="utf-8")
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
