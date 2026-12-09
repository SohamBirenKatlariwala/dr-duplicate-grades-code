"""Expansion analyses. Writes results/p5_v2.json.

1. Label resampling: replace each APTOS test label by a draw from the copy transition matrix T (a simulated second
   release) and re-score the saved predictions of each seed (random and grouped splits). B = 2,000 resamples.
   Compares the spread of QWK under re-grading with the spread between seeds (stand-ins for competing models).
2. Ceiling sensitivity: (a) excluding groups with more than two copies; (b) leave-one-group-out range;
   (c) ceiling with the copies' own grade mix; (d) ceiling for linear-weighted kappa.
3. Referable sensitivity/specificity of the trained grader (random split) for context.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)
HERE = Path(__file__).resolve().parent; SPL = HERE / "p5_split_download" / "p5split"; rng = np.random.default_rng(11)
T = np.load(HERE / "results" / "transition_T.npy")
mix = pd.read_csv((DATA / "APTOS2019/extracted/train.csv")).diagnosis.value_counts(normalize=True).reindex(range(5)).values
def qwk(a, b, w="quadratic"): return cohen_kappa_score(a, b, weights=w, labels=[0, 1, 2, 3, 4])
out = {}
# 1. label resampling
for kind in ["random", "grouped"]:
    Z = [np.load(SPL / f"p5split_aptos_{kind}_s{s}.npz", allow_pickle=True) for s in range(3)]
    y = Z[0]["grade"]; preds = [((z["f"][:, None] > z["cutpoints"]).sum(1)) for z in Z]
    base = [qwk(y, p) for p in preds]; cum = np.cumsum(T, 1)
    sims = np.zeros((2000, 3))
    for b in range(2000):
        u = rng.random(len(y)); yr = (u[:, None] > cum[y]).sum(1)
        sims[b] = [qwk(yr, p) for p in preds]
    out[f"resample_{kind}"] = {"qwk_original_labels": base, "qwk_resampled_mean": sims.mean(0).tolist(),
                               "qwk_resampled_p2.5": np.percentile(sims, 2.5, 0).tolist(), "qwk_resampled_p97.5": np.percentile(sims, 97.5, 0).tolist(),
                               "resampled_sd": sims.std(0).tolist(), "seed_range": float(max(base) - min(base)),
                               "rank_flip_prob_seed01": float(np.mean(np.sign(sims[:, 0] - sims[:, 1]) != np.sign(base[0] - base[1])))}
# 2. ceiling sensitivity
P = pd.read_csv(HERE / "phase0" / "p5_aptos_pairs.csv"); P = P[P.is_copy & (P.split_a == "train") & (P.split_b == "train")].reset_index(drop=True)
par = {}
def f(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for a, b in zip(P.id_code_a, P.id_code_b): par[f(a)] = f(b)
P["group"] = [f(x) for x in P.id_code_a]; gsize = P.groupby("group").size()
W2 = (np.subtract.outer(range(5), range(5)) ** 2) / 16; W1 = np.abs(np.subtract.outer(range(5), range(5))) / 4
def ceil(d, prior=mix, W=W2):
    C = np.zeros((5, 5)); np.add.at(C, (d.diagnosis_a, d.diagnosis_b), 1); np.add.at(C, (d.diagnosis_b, d.diagnosis_a), 1)
    rs = C.sum(1, keepdims=True); Tm = np.where(rs > 0, C / np.maximum(rs, 1), np.eye(5)); J = prior[:, None] * Tm
    E = np.outer(J.sum(1), J.sum(0)); return float(1 - (W * J).sum() / (W * E).sum())
pairs_only = P[P.group.isin(gsize[gsize == 1].index)]
own = np.bincount(np.r_[P.diagnosis_a, P.diagnosis_b], minlength=5) / (2 * len(P))
logo = [ceil(P[P.group != g]) for g in P.group.unique()]
out["ceiling_sensitivity"] = {"all": ceil(P), "two_copy_groups_only": ceil(pairs_only), "n_pairs_two_copy": int(len(pairs_only)),
                              "leave_one_group_out_min": float(min(logo)), "leave_one_group_out_max": float(max(logo)),
                              "copies_own_mix": ceil(P, own), "linear_weighted": ceil(P, W=W1)}
# 3. referable operating point of the trained grader (random split, mean over seeds)
Z = [np.load(SPL / f"p5split_aptos_random_s{s}.npz", allow_pickle=True) for s in range(3)]
y = Z[0]["grade"]; se, sp = [], []
for z in Z:
    p = (z["f"][:, None] > z["cutpoints"]).sum(1); se.append(((p >= 2) & (y >= 2)).sum() / (y >= 2).sum()); sp.append(((p < 2) & (y < 2)).sum() / (y < 2).sum())
out["grader_referable"] = {"sensitivity": float(np.mean(se)), "specificity": float(np.mean(sp))}
(HERE / "results" / "p5_v2.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))
