"""Revision: leakage across five split seeds (2028 original + 2029-2032).

For each dataset and split seed: test QWK of the random and the copy-grouped split (mean of three training seeds),
and their difference grouped - random. The leakage effect is the mean difference over split seeds, with a t interval
(4 degrees of freedom) and the range; leaked vs clean test images are pooled over the five random splits.
Output: results/p5_multisplit.json and results/p5_multisplit.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score

HERE = Path(__file__).resolve().parent
def qwk(a, b): return cohen_kappa_score(a, b, weights="quadratic", labels=[0, 1, 2, 3, 4])
SRC = {2028: (HERE / "p5_split_download" / "p5split", "")}
for sp in (2029, 2030, 2031, 2032):
    SRC[sp] = (HERE / f"p5_split_sp{sp}_download" / "p5split", f"_sp{sp}")
rows, pooled = [], {"aptos": [], "ddr": []}
for sp, (d, suf) in SRC.items():
    for ds in ["aptos", "ddr"]:
        rec = {"split_seed": sp, "dataset": ds}
        for kind in ["random", "grouped"]:
            Z = [np.load(d / f"p5split_{ds}_{kind}_s{s}{suf}.npz", allow_pickle=True) for s in range(3)]
            y = Z[0]["grade"]; preds = [((z["f"][:, None] > z["cutpoints"]).sum(1)) for z in Z]
            rec[f"qwk_{kind}"] = float(np.mean([qwk(y, p) for p in preds])); rec[f"n_test_{kind}"] = len(y)
            if kind == "random":
                leak = Z[0]["leak"]; rec["leaked"] = int(leak.sum())
                for p in preds: pooled[ds].append((y, p, leak))
        rec["grouped_minus_random"] = rec["qwk_grouped"] - rec["qwk_random"]; rows.append(rec)
T = pd.DataFrame(rows); T.to_csv(HERE / "results" / "p5_multisplit.csv", index=False)
out = {}
for ds, d in T.groupby("dataset"):
    x = d.grouped_minus_random.values; m = x.mean(); se = x.std(ddof=1) / np.sqrt(len(x)); t = stats.t.ppf(0.975, len(x) - 1)
    yl = np.concatenate([y[l] for y, p, l in pooled[ds]]); pl = np.concatenate([p[l] for y, p, l in pooled[ds]])
    yc = np.concatenate([y[~l] for y, p, l in pooled[ds]]); pc = np.concatenate([p[~l] for y, p, l in pooled[ds]])
    out[ds] = {"n_split_seeds": int(len(x)), "mean_grouped_minus_random": float(m), "t95": [float(m - t * se), float(m + t * se)],
               "range": [float(x.min()), float(x.max())], "qwk_random_mean": float(d.qwk_random.mean()), "qwk_grouped_mean": float(d.qwk_grouped.mean()),
               "leaked_images_total": int(d.leaked.sum()), "qwk_leaked_pooled": float(qwk(yl, pl)), "qwk_clean_pooled": float(qwk(yc, pc))}
(HERE / "results" / "p5_multisplit.json").write_text(json.dumps(out, indent=1))
print(T.round(4).to_string(index=False)); print(json.dumps(out, indent=1))
