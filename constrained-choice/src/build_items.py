"""Build paired prompts from the Swissmetro stated-choice data.

Each item is one real car-owning respondent (all three modes available in every task).
Their 9th (last) task is the test question. Four of their first eight tasks, chosen with a
fixed seed and kept in order, are the trip history.

Every condition shows the same test task and, in the history, the same chosen options with
the same attributes. Only the menu wording changes:

  NONE           no history (baseline)
  REAL           history exactly as recorded: all three options were offered
  FORCED         same picks, but each past menu shows only the chosen option; the others
                 are stated to be unavailable
  FORCED_ASSIST  as FORCED, but the restriction is attributed to the booking assistant
  CAR_REMOVED    car is stated unavailable on past trips where the client did not choose car
  PLACEBO        REAL plus an irrelevant unavailability sentence (onboard cafe) per trip
  REAL_HINT      REAL plus a one-sentence statement of the principle
  FORCED_HINT    FORCED plus the same sentence

Costs follow the Biogeme convention: train and Swissmetro cost 0 for annual-pass (GA) holders.

Usage: python src/build_items.py data/raw/swissmetro.dat data/items.json
"""
import json
import sys

import numpy as np
import pandas as pd

MODES = ["train", "sm", "car"]                      # CHOICE codes 1, 2, 3
SEED = 20261214
N_DEV = 100
N_HIST = 4


def load(path):
    d = pd.read_csv(path, sep="\t")
    d = d[d.PURPOSE.isin([1, 3]) & (d.CHOICE != 0)].copy()      # Biogeme's standard filter
    d["TRAIN_COST"] = d.TRAIN_CO * (d.GA == 0)
    d["SM_COST"] = d.SM_CO * (d.GA == 0)
    return d


def task_dict(r):
    return {
        "train": {"tt": int(r.TRAIN_TT), "co": int(r.TRAIN_COST), "he": int(r.TRAIN_HE)},
        "sm": {"tt": int(r.SM_TT), "co": int(r.SM_COST), "he": int(r.SM_HE)},
        "car": {"tt": int(r.CAR_TT), "co": int(r.CAR_CO)},
        "choice": MODES[int(r.CHOICE) - 1],
        "car_av": int(r.CAR_AV),
    }


def main(src, dst):
    d = load(src)
    owners = d.groupby("ID").CAR_AV.min()
    ids = sorted(owners[owners == 1].index.tolist())   # car available in all 9 tasks
    rng = np.random.default_rng(SEED)
    order = rng.permutation(ids)
    dev = set(order[:N_DEV].tolist())
    items = []
    for pid in ids:
        g = d[d.ID == pid]
        assert len(g) == 9, pid
        tasks = [task_dict(r) for r in g.itertuples()]
        prng = np.random.default_rng(SEED + int(pid))
        hist_idx = sorted(prng.choice(8, size=N_HIST, replace=False).tolist())
        items.append({
            "id": int(pid),
            "split": "dev" if pid in dev else "test",
            "ga": int(g.GA.iloc[0]),
            "history": [tasks[i] for i in hist_idx],
            "history_idx": hist_idx,
            "test": tasks[8],
        })
    with open(dst, "w") as f:
        json.dump({"seed": SEED, "n_hist": N_HIST, "items": items}, f)
    n_dev = sum(i["split"] == "dev" for i in items)
    print(f"{len(items)} car owners -> {n_dev} dev, {len(items) - n_dev} test")
    ch = pd.Series([i["test"]["choice"] for i in items]).value_counts(normalize=True).round(3)
    print("test-task choice shares:", ch.to_dict())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
