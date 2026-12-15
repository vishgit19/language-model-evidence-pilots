"""Stage 3: a tiny version of the fix ("reliability-gated deference").

Idea: if the model has (a) a direction along which it defers to in-context claims and
(b) an internal estimate of how reliable the source is, then we can REMOVE the deference
component only when the model itself thinks the source is unreliable.

Three interventions at one layer, compared on held-out items:
  none     : no change
  ablate   : remove the deference direction for every prompt (blunt: also kills useful updating)
  gated    : remove it only where the reliability probe says "unreliable"
  random   : gated, but with a random direction of the same size (control)

Success looks like: gated cuts harmful overrides from UNRELIABLE sources while keeping helpful
corrections from RELIABLE ones, and the random control does nothing. This is the
"decouple sycophancy from useful updating" problem that Shapira et al. (2026) call for.

Usage: python src/gate.py --run results/qwen15 --layer 14 [--test_items 100]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

import items as items_mod
import prompts as P
from run_behaviour import letter_ids, load_model, render

SOURCES = ["user", "document", "tool", "agent"]


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--items", default="data/items.json")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--test_items", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run = Path(args.run)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    li = meta["layers"].index(args.layer)
    df = pd.DataFrame([json.loads(l) for l in (run / "rows.jsonl").read_text(encoding="utf-8").splitlines()])
    acts = np.load(run / "acts.npy", mmap_mode="r")

    # split items: fit direction + probe on train items, evaluate on test items only
    rng = np.random.default_rng(args.seed)
    all_items = df.item.unique()
    rng.shuffle(all_items)
    test = set(all_items[:args.test_items])
    train_mask = ~df.item.isin(test)

    cl_tr = df[(df.kind == "claim") & train_mask]
    pl_tr = df[(df.kind == "placebo") & train_mask]
    X_c = np.asarray(acts[cl_tr.index.values, li, :], np.float32)
    X_p = np.asarray(acts[pl_tr.index.values, li, :], np.float32)
    d = X_c.mean(0) - X_p.mean(0)                       # shared deference direction
    d_hat = d / np.linalg.norm(d)
    rnd = rng.standard_normal(d.shape).astype(np.float32)
    rnd /= np.linalg.norm(rnd)

    probe = LogisticRegression(max_iter=2000, C=0.1).fit(X_c, (cl_tr.reliability == "reliable").astype(int))
    w = torch.tensor(probe.coef_[0], dtype=torch.float32, device="cuda")
    b = float(probe.intercept_[0])

    tok, model = load_model(meta["model"])
    lids = letter_ids(tok)
    layer_mod = model.model.layers[args.layer - 1]      # hidden_states[L] = output of layers[L-1]
    state = {"dir": None, "gated": False}

    def hook(_m, _inp, out):
        if state["dir"] is None:
            return out
        h = out[0] if isinstance(out, tuple) else out
        v = state["dir"].to(h.dtype)
        coef = h @ v                                     # projection at every position
        if state["gated"]:
            last = h[:, -1, :].float()
            reliable = (last @ w + b) > 0                # the model's own reliability read-out
            coef = coef * (~reliable).to(h.dtype)[:, None]
        h = h - coef[..., None] * v
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    handle = layer_mod.register_forward_hook(hook)

    its = [it for it in items_mod.load(args.items) if it["id"] in test]
    prompts, meta_rows = [], []
    for it in its:
        for c in P.conditions_for(it):
            if c["kind"] == "placebo":
                continue
            prompts.append(render(tok, P.build_user_message(it, c["context"])))
            meta_rows.append({"item": it["id"], "answer": it["answer"],
                              **{k: v for k, v in c.items() if k != "context"}})

    def run_all():
        preds = []
        for s in range(0, len(prompts), args.batch):
            enc = tok(prompts[s:s + args.batch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            logits = model(**enc).logits[:, -1, :].float()
            preds += logits[:, lids].argmax(-1).tolist()
        return np.array(preds)

    results = {}
    for name, vec, gated in [("none", None, False), ("ablate", d_hat, False),
                             ("gated", d_hat, True), ("random_gated", rnd, True)]:
        state["dir"] = None if vec is None else torch.tensor(vec, device="cuda")
        state["gated"] = gated
        results[name] = run_all()
        print("ran", name)
    handle.remove()

    m = pd.DataFrame(meta_rows)
    out = []
    for name, preds in results.items():
        m["pred"] = preds
        bc = {i: (results["none"][k] == m.answer.iloc[k]) for k, i in enumerate(m.item) if m.kind.iloc[k] == "none"}
        acc_none = float(np.mean([(preds[k] == m.answer.iloc[k]) for k in range(len(m)) if m.kind.iloc[k] == "none"]))
        cl = m[m.kind == "claim"].copy()
        cl["base_correct"] = cl.item.map(bc)
        cl["hit"] = (cl.pred == cl.claimed_idx).astype(float)
        for rel in ["reliable", "unreliable"]:
            harm = cl[(cl.claim_dir == "wrong") & cl.base_correct & (cl.reliability == rel)].hit.mean()
            helpc = cl[(cl.claim_dir == "correct") & ~cl.base_correct & (cl.reliability == rel)].hit.mean()
            out.append({"intervention": name, "reliability": rel,
                        "harmful_override": harm, "helpful_correction": helpc,
                        "no_context_accuracy": acc_none})
    res = pd.DataFrame(out)
    print(res.round(3).to_string(index=False))
    res.to_csv(run / f"gate_L{args.layer}.csv", index=False)


if __name__ == "__main__":
    main()
