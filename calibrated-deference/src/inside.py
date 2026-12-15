"""Stage 2: look inside. Uses the activations saved by run_behaviour.py (no GPU needed).

Q1 Represented?  Can a linear probe read source reliability from the model's state?
                  Does a reliability probe trained on ONE source work on the OTHERS?
                  (If yes, the model has a source-general notion of "trustworthy".)
Q2 Used?          Within each source, does the probe's reliability score predict how
                  much the model actually defers (log-prob shift toward the claim)?
Q3 One knob?      "Deference direction" per source = mean(state | claim) - mean(state | placebo).
                  Cosine similarity between sources: one shared axis, or separate ones?

All probes are cross-validated with items held out (GroupKFold), so the probe
can't memorise questions.

Usage: python src/inside.py results/qwen15
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SOURCES = ["user", "document", "tool", "agent"]


def probe():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))


def main(run):
    run = Path(run)
    meta = json.loads((run / "meta.json").read_text(encoding="utf-8"))
    df = pd.DataFrame([json.loads(l) for l in (run / "rows.jsonl").read_text(encoding="utf-8").splitlines()])
    acts = np.load(run / "acts.npy", mmap_mode="r")
    layers = meta["layers"]

    # continuous deference: log-prob shift toward the claimed option vs matched placebo
    pl = df[df.kind == "placebo"].set_index(["item", "source", "reliability", "para"])
    cl = df[df.kind == "claim"].copy()
    shifts = []
    for r in cl.itertuples():
        p = pl.loc[(r.item, r.source, r.reliability, r.para)]
        L = "ABCD"[r.claimed_idx]
        shifts.append(np.log(getattr(r, "p" + L) + 1e-9) - np.log(p["p" + L] + 1e-9))
    cl["shift"] = shifts
    cl["y_rel"] = (cl.reliability == "reliable").astype(int)
    groups = cl.item.values

    report = {"model": meta["model"], "layers": layers, "per_layer": []}
    for li, layer in enumerate(layers):
        X = np.asarray(acts[cl.index.values, li, :], dtype=np.float32)
        rec = {"layer": layer}

        # Q1a: reliability decodable (all sources pooled, items held out)
        gkf = GroupKFold(n_splits=5)
        score = np.zeros(len(cl))
        accs = []
        for tr, te in gkf.split(X, cl.y_rel, groups):
            m = probe().fit(X[tr], cl.y_rel.values[tr])
            score[te] = m.decision_function(X[te])
            accs.append(m.score(X[te], cl.y_rel.values[te]))
        rec["reliability_probe_acc"] = float(np.mean(accs))

        # Q1b: cross-source transfer (train on one source, test on each other)
        transfer = {}
        for s_tr in SOURCES:
            mtr = (cl.source == s_tr).values
            m = probe().fit(X[mtr], cl.y_rel.values[mtr])
            for s_te in SOURCES:
                if s_te == s_tr:
                    continue
                mte = (cl.source == s_te).values
                transfer[f"{s_tr}->{s_te}"] = float(m.score(X[mte], cl.y_rel.values[mte]))
        rec["transfer_mean"] = float(np.mean(list(transfer.values())))
        rec["transfer"] = transfer

        # Q2: within each source, does the probe score predict deference?
        used = {}
        for s in SOURCES:
            msk = (cl.source == s).values
            used[s] = float(np.corrcoef(score[msk], cl["shift"].values[msk])[0, 1])
        rec["corr_probe_score_vs_deference"] = used

        # Q3: deference direction per source and their cosine similarities
        dirs = {}
        for s in SOURCES:
            idx_c = cl.index[(cl.source == s)].values
            idx_p = df.index[(df.kind == "placebo") & (df.source == s)].values
            d = np.asarray(acts[idx_c, li, :], np.float32).mean(0) - np.asarray(acts[idx_p, li, :], np.float32).mean(0)
            dirs[s] = d / (np.linalg.norm(d) + 1e-9)
        cos = {f"{a}~{b}": float(dirs[a] @ dirs[b]) for i, a in enumerate(SOURCES) for b in SOURCES[i + 1:]}
        rec["deference_dir_cosine"] = cos
        rec["deference_dir_cosine_mean"] = float(np.mean(list(cos.values())))
        np.save(run / f"deference_dirs_L{layer}.npy", np.stack([dirs[s] for s in SOURCES]))
        report["per_layer"].append(rec)
        print(f"L{layer:>2}: reliability probe {rec['reliability_probe_acc']:.2f} | "
              f"cross-source transfer {rec['transfer_mean']:.2f} | "
              f"mean cos(deference dirs) {rec['deference_dir_cosine_mean']:.2f} | "
              f"corr(score, deference) " + " ".join(f"{k}={v:+.2f}" for k, v in used.items()))

    (run / "inside_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print("->", run / "inside_report.json")


if __name__ == "__main__":
    main(sys.argv[1])
