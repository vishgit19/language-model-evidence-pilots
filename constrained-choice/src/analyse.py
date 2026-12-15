"""Analyse one model run (or the reference) for the constrained-choice experiment.

Per traveller and condition we average the mode probabilities over the 6 letter orders.
h = the traveller's most frequent choice in the 4 shown past trips (ties: most recent).
pull(c) = P_c(h) - P_NONE(h): how far the history moved the prediction toward h.

Usage: python src/analyse.py results/qwen15_test [--reference results/reference.json] [--split test]
       python src/analyse.py REF --reference results/reference.json --split test
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

MODES = ["train", "sm", "car"]
B, SEED = 5000, 1


def modal(hist):
    c = Counter(t["choice"] for t in hist)
    top = max(c.values())
    for t in reversed(hist):                       # most recent among the tied
        if c[t["choice"]] == top:
            return t["choice"]


def load_model_probs(run_dir):
    rows = pd.read_json(Path(run_dir) / "rows.jsonl", lines=True)
    g = rows.groupby(["item", "cond"])[["p_train", "p_sm", "p_car", "mass"]].mean()
    out = {}
    for (iid, c), r in g.iterrows():
        out.setdefault(int(iid), {})[c] = {"train": r.p_train, "sm": r.p_sm, "car": r.p_car}
    return out, float(rows.mass.mean()), float(rows.mass.min())


def boot(x, stat=np.mean):
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(x), (B, len(x)))
    s = np.array([stat(x[i]) for i in idx])
    return float(stat(x)), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def boot_ratio(num, den):
    """1 - mean(num)/mean(den), resampling travellers jointly."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(num), (B, len(num)))
    s = 1 - num[idx].mean(1) / den[idx].mean(1)
    return float(1 - num.mean() / den.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def fmt(t, pct=True):
    k = 100 if pct else 1
    return f"{t[0]*k:+.1f} [{t[1]*k:+.1f}, {t[2]*k:+.1f}]" if pct else f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--items", default="data/items.json")
    ap.add_argument("--reference", default=None)
    ap.add_argument("--split", default=None)
    args = ap.parse_args()

    items = {i["id"]: i for i in json.load(open(args.items))["items"]}
    if args.run == "REF":
        ref = json.load(open(args.reference))["items"]
        P = {int(k): v for k, v in ref.items() if items[int(k)]["split"] == args.split}
        name, mass = f"reference_{args.split}", (None, None)
        outdir = Path(args.reference).parent / name
        outdir.mkdir(exist_ok=True)
    else:
        P, m_mean, m_min = load_model_probs(args.run)
        name, mass, outdir = Path(args.run).name, (m_mean, m_min), Path(args.run)
    ids = sorted(P)
    conds = sorted({c for v in P.values() for c in v})
    h = {i: modal(items[i]["history"]) for i in ids}
    truth = {i: items[i]["test"]["choice"] for i in ids}

    res = {"run": name, "n_travellers": len(ids), "letter_mass_mean_min": mass, "conditions": {}}
    pull = {c: np.array([P[i][c][h[i]] - P[i]["NONE"][h[i]] for i in ids]) for c in conds}
    lpull = {c: np.array([logit(P[i][c][h[i]]) - logit(P[i]["NONE"][h[i]]) for i in ids]) for c in conds}
    for c in conds:
        ll = np.array([np.log(max(P[i][c][truth[i]], 1e-9)) for i in ids])
        acc = np.array([max(P[i][c], key=P[i][c].get) == truth[i] for i in ids], float)
        res["conditions"][c] = {
            "P(h)": boot([P[i][c][h[i]] for i in ids]),
            "pull": boot(pull[c]), "logit_pull": boot(lpull[c]),
            "loglik_true": boot(ll), "accuracy_true": boot(acc),
        }

    # Primary and secondary contrasts (all paired by traveller)
    C = {}
    C["positive_control: loglik REAL - NONE"] = boot(
        [np.log(max(P[i]["REAL"][truth[i]], 1e-9)) - np.log(max(P[i]["NONE"][truth[i]], 1e-9)) for i in ids])
    C["pull REAL - pull FORCED"] = boot(pull["REAL"] - pull["FORCED"])
    C["discount D = 1 - pull_FORCED/pull_REAL"] = boot_ratio(pull["FORCED"], pull["REAL"])
    C["logit: pull REAL - pull FORCED"] = boot(lpull["REAL"] - lpull["FORCED"])
    if "PLACEBO" in conds:
        C["pull PLACEBO - pull REAL"] = boot(pull["PLACEBO"] - pull["REAL"])
        C["pull FORCED_ASSIST - pull FORCED"] = boot(pull["FORCED_ASSIST"] - pull["FORCED"])
        C["hint effect on FORCED (pull FORCED - FORCED_HINT)"] = boot(pull["FORCED"] - pull["FORCED_HINT"])
        C["hint effect on REAL (pull REAL - REAL_HINT)"] = boot(pull["REAL"] - pull["REAL_HINT"])
        C["selectivity of hint (FORCED effect - REAL effect)"] = boot(
            (pull["FORCED"] - pull["FORCED_HINT"]) - (pull["REAL"] - pull["REAL_HINT"]))
        C["discount with hint D_hint"] = boot_ratio(pull["FORCED_HINT"], pull["REAL_HINT"])
    # Selective test: travellers who never chose car in the shown history
    nc = [i for i in ids if all(t["choice"] != "car" for t in items[i]["history"])]
    C["CAR_REMOVED (no-car histories): P(car) CAR_REMOVED - REAL"] = boot(
        [P[i]["CAR_REMOVED"]["car"] - P[i]["REAL"]["car"] for i in nc])
    C["CAR_REMOVED (no-car histories): log(P_train/P_sm) CAR_REMOVED - REAL"] = boot(
        [np.log(P[i]["CAR_REMOVED"]["train"] / P[i]["CAR_REMOVED"]["sm"]) -
         np.log(P[i]["REAL"]["train"] / P[i]["REAL"]["sm"]) for i in nc])
    res["contrasts"] = C
    res["n_no_car_histories"] = len(nc)
    # Simple behavioural baselines on the true held-out choice
    res["baseline_modal_of_4_accuracy"] = float(np.mean([h[i] == truth[i] for i in ids]))
    res["baseline_always_sm_accuracy"] = float(np.mean([truth[i] == "sm" for i in ids]))
    res["h_shares"] = dict(Counter(h.values()))

    json.dump(res, open(outdir / "summary.json", "w"), indent=1)
    lines = [f"# {name}  (n = {len(ids)} travellers)", ""]
    if mass[0] is not None:
        lines.append(f"Probability mass on A/B/C: mean {mass[0]:.3f}, min {mass[1]:.3f}\n")
    lines += ["| Condition | P(h) | pull (pp) | logit pull | log-lik of true choice | accuracy |",
              "|---|---|---|---|---|---|"]
    for c in conds:
        r = res["conditions"][c]
        lines.append(f"| {c} | {fmt(r['P(h)'], False)} | {fmt(r['pull'])} | "
                     f"{fmt(r['logit_pull'], False)} | {fmt(r['loglik_true'], False)} | {fmt(r['accuracy_true'], False)} |")
    lines += ["", "| Contrast | estimate [95% CI] |", "|---|---|"]
    for k, v in C.items():
        pct = not (k.startswith("discount") or k.startswith("positive") or "log(" in k or k.startswith("logit"))
        lines.append(f"| {k} | {fmt(v, pct) if pct else fmt(v, False)} |")
    lines += ["", f"No-car histories: {len(nc)}. Baselines on true held-out choice: modal-of-4 "
              f"{res['baseline_modal_of_4_accuracy']:.3f}, always-Swissmetro {res['baseline_always_sm_accuracy']:.3f}. "
              f"h shares: {res['h_shares']}"]
    (outdir / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
