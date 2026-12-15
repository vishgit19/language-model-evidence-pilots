"""Normative reference: a panel mixed logit fitted on Swissmetro, with cross-fitting.

Model (Biogeme-style, attributes divided by 100):
  V_train = a_T + b_time*TT + b_cost*CO + b_he*HE
  V_sm    =       b_time*TT + b_cost*CO + b_he*HE
  V_car   = a_C + b_time*TT + b_cost*CO
  a_T ~ N(mu_T, s_T), a_C ~ N(mu_C, s_C), drawn once per person (taste persistence).

For a test person we compute the posterior predictive for the held-out 9th task given the
four history tasks as each condition presents them. A pick from a one-option menu has
likelihood 1 for every taste draw, so FORCED leaves the posterior at the prior: its
prediction equals NONE's by construction. Two folds: parameters used for a person are
always estimated on the other fold, so no person's own choices enter their reference.

Usage: python src/reference.py data/raw/swissmetro.dat data/items.json results/reference.json
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

R_FIT, R_PRED, SEED = 400, 4000, 7
MODES = ["train", "sm", "car"]


def design(d):
    """Arrays (N, 9, 3, k) of attributes, availability (N, 9, 3), choice index (N, 9)."""
    d = d.sort_values(["ID"], kind="stable")
    ids = d.ID.unique()
    N = len(ids)
    tt = np.stack([d.TRAIN_TT, d.SM_TT, d.CAR_TT], -1).reshape(N, 9, 3) / 100
    co = np.stack([d.TRAIN_CO * (d.GA == 0), d.SM_CO * (d.GA == 0), d.CAR_CO], -1).reshape(N, 9, 3) / 100
    he = np.stack([d.TRAIN_HE, d.SM_HE, 0 * d.CAR_CO], -1).reshape(N, 9, 3) / 100
    av = np.stack([d.TRAIN_AV, d.SM_AV, d.CAR_AV], -1).reshape(N, 9, 3).astype(bool)
    ch = (d.CHOICE.values - 1).reshape(N, 9)
    return ids, tt, co, he, av, ch


def utilities(theta, tt, co, he, z):
    """z: (N, R, 2) standard normal draws. Returns V (N, 9, R, 3)."""
    mT, mC, lsT, lsC, bt, bc, bh = theta
    aT = mT + np.exp(lsT) * z[..., 0]                        # (N, R)
    aC = mC + np.exp(lsC) * z[..., 1]
    base = bt * tt + bc * co + bh * he                       # (N, 9, 3)
    V = np.repeat(base[:, :, None, :], z.shape[1], axis=2)   # (N, 9, R, 3)
    V[..., 0] += aT[:, None, :]
    V[..., 2] += aC[:, None, :]
    return V


def choice_probs(V, av):
    V = np.where(av[:, :, None, :], V, -np.inf)
    V = V - V.max(-1, keepdims=True)
    e = np.exp(V)
    return e / e.sum(-1, keepdims=True)


def negll(theta, X, z):
    tt, co, he, av, ch = X
    P = choice_probs(utilities(theta, tt, co, he, z), av)            # (N, 9, R, 3)
    pc = np.take_along_axis(P, ch[:, :, None, None].repeat(P.shape[2], 2), -1)[..., 0]
    L = np.exp(np.log(np.clip(pc, 1e-300, None)).sum(1)).mean(1)     # (N,)
    return -np.log(np.clip(L, 1e-300, None)).sum()


def fit(X, rng):
    z = rng.standard_normal((X[0].shape[0], R_FIT, 2))
    x0 = np.array([-0.5, 0.0, -0.5, -0.5, -1.0, -1.0, -0.5])
    r = minimize(negll, x0, args=(X, z), method="L-BFGS-B")
    return r.x, r.fun, r.success


def predictive(theta, hist, test, mask_fn, rng):
    """hist: list of 4 task dicts; mask_fn(task) -> availability triple used in history."""
    z = rng.standard_normal((1, R_PRED, 2))

    def arr(tasks):
        tt = np.array([[[t[m]["tt"] for m in MODES] for t in tasks]]) / 100
        co = np.array([[[t[m]["co"] for m in MODES] for t in tasks]]) / 100
        he = np.array([[[t["train"]["he"], t["sm"]["he"], 0] for t in tasks]]) / 100
        return tt, co, he

    tt, co, he = arr(hist)
    av = np.array([[mask_fn(t) for t in hist]], dtype=bool)
    P = choice_probs(utilities(theta, tt, co, he, z), av)[0]            # (4, R, 3)
    ch = np.array([MODES.index(t["choice"]) for t in hist])
    logw = np.log(np.clip(P[np.arange(len(hist)), :, ch], 1e-300, None)).sum(0)  # (R,)
    w = np.exp(logw - logw.max()); w /= w.sum()
    tt, co, he = arr([test])
    Pt = choice_probs(utilities(theta, tt, co, he, z), np.ones((1, 1, 3), bool))[0, 0]  # (R, 3)
    return (w[:, None] * Pt).sum(0)


MASKS = {
    "NONE": None,
    "REAL": lambda t: [1, 1, 1],
    "FORCED": lambda t: [m == t["choice"] for m in MODES],
    "CAR_REMOVED": lambda t: [1, 1, int(t["choice"] == "car")],
}


def main(src, items_path, out):
    d = pd.read_csv(src, sep="\t")
    d = d[d.PURPOSE.isin([1, 3]) & (d.CHOICE != 0)]
    ids, tt, co, he, av, ch = design(d)
    rng = np.random.default_rng(SEED)
    fold = dict(zip(ids, rng.permutation(len(ids)) % 2))
    items = json.load(open(items_path))["items"]
    res = {"params": {}, "items": {}}
    for f in (0, 1):
        tr = np.array([fold[i] != f for i in ids])
        theta, nll, ok = fit((tt[tr], co[tr], he[tr], av[tr], ch[tr]), rng)
        names = ["mu_T", "mu_C", "log_s_T", "log_s_C", "b_time", "b_cost", "b_headway"]
        res["params"][f"fold{f}"] = {"theta": dict(zip(names, map(float, theta))),
                                     "negll": float(nll), "converged": bool(ok), "n_people": int(tr.sum())}
        print(f"fold {f}: {res['params'][f'fold{f}']}", flush=True)
        for it in items:
            if fold[it["id"]] != f:
                continue
            out_i = {}
            for c, m in MASKS.items():
                prng = np.random.default_rng(SEED + it["id"])   # same draws in every condition
                if m is None:
                    p = _prior(theta, it["test"], prng)
                else:
                    p = predictive(theta, it["history"], it["test"], m, prng)
                out_i[c] = dict(zip(MODES, map(float, p)))
            res["items"][str(it["id"])] = out_i
    json.dump(res, open(out, "w"), indent=1)
    print("wrote", out)


def _prior(theta, test, rng):
    z = rng.standard_normal((1, R_PRED, 2))
    tt = np.array([[[test[m]["tt"] for m in MODES]]]) / 100
    co = np.array([[[test[m]["co"] for m in MODES]]]) / 100
    he = np.array([[[test["train"]["he"], test["sm"]["he"], 0]]]) / 100
    Pt = choice_probs(utilities(theta, tt, co, he, z), np.ones((1, 1, 3), bool))[0, 0]
    return Pt.mean(0)


if __name__ == "__main__":
    main(*sys.argv[1:4])
