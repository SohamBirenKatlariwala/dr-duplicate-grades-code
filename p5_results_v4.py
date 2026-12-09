"""Revision analyses (2026-11-30). Writes results/p5_v4.json.

1. Copy transition counts per row with Wilson 95% intervals for each diagonal entry.
2. Ceiling sensitivity to sparse rows: (a) Dirichlet smoothing of each row of T toward the pooled row (prior weight 4);
   (b) symmetric joint J_sym with both margins equal to the APTOS training mix (iterative proportional fitting of the
   symmetrized copy table, +0.5 per cell); (c) bound with grade-0 transitions set to the identity.
3. Re-grading: SD of the QWK difference between seed pairs under re-grading and the reversal probability for all three
   seed pairs (random and grouped splits), B = 2,000.
4. Leakage: leaked test images split by whether the training copy carries the same grade; bootstrap over copy groups
   with B = 2,000 for the leaked-minus-clean difference.
5. Effective sample size of the grade-reweighted agreement.
"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)

HERE = Path(__file__).resolve().parent; SPL = HERE / "p5_split_download" / "p5split"; rng = np.random.default_rng(31)
mix = pd.read_csv((DATA / "APTOS2019/extracted/train.csv")).diagnosis.value_counts(normalize=True).reindex(range(5)).values
W = (np.subtract.outer(range(5), range(5)) ** 2) / 16
def qwkJ(J): E = np.outer(J.sum(1), J.sum(0)); return float(1 - (W * J).sum() / (W * E).sum())
def qwk(a, b): return cohen_kappa_score(a, b, weights="quadratic", labels=[0, 1, 2, 3, 4])
out = {}

P = pd.read_csv(HERE / "phase0" / "p5_aptos_pairs.csv"); P = P[P.is_copy & (P.split_a == "train") & (P.split_b == "train")]
C = np.zeros((5, 5)); np.add.at(C, (P.diagnosis_a, P.diagnosis_b), 1); np.add.at(C, (P.diagnosis_b, P.diagnosis_a), 1)
rows = C.sum(1); T = C / rows[:, None]
def wilson(k, n, z=1.96):
    if n == 0: return [np.nan, np.nan]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [float(c - h), float(c + h)]
out["transition_counts_symmetrized"] = C.astype(int).tolist()
out["row_counts"] = rows.astype(int).tolist()
out["diag"] = [{"grade": g, "p_same": float(T[g, g]), "wilson95": wilson(C[g, g], rows[g]), "n": int(rows[g])} for g in range(5)]
out["ceiling_main"] = qwkJ(mix[:, None] * T)
pooled = C.sum(0) / C.sum(); Ts = (C + 4 * pooled) / (rows[:, None] + 4)
out["ceiling_dirichlet_w4"] = qwkJ(mix[:, None] * Ts)
J = C + 0.5
for _ in range(500):
    J *= (mix / J.sum(1))[:, None]; J *= (mix / J.sum(0))[None, :]
J = (J + J.T) / 2; out["ceiling_symmetric_ipf"] = qwkJ(J / J.sum())
T0 = T.copy(); T0[0] = np.eye(5)[0]; out["ceiling_grade0_identity_bound"] = qwkJ(mix[:, None] * T0)
out["second_release_margin_main"] = (mix @ T).tolist()

lo = np.minimum(P.diagnosis_a.values, P.diagnosis_b.values); pm = pd.Series(lo).value_counts(normalize=True)
w = np.array([mix[g] / pm[g] for g in lo]); out["reweighting_ess"] = float(w.sum() ** 2 / (w ** 2).sum()); out["reweighting_max_weight"] = float(w.max())

cum = np.cumsum(T, 1)
for kind in ["random", "grouped"]:
    Z = [np.load(SPL / f"p5split_aptos_{kind}_s{s}.npz", allow_pickle=True) for s in range(3)]
    y = Z[0]["grade"]; preds = [((z["f"][:, None] > z["cutpoints"]).sum(1)) for z in Z]
    base = [qwk(y, p) for p in preds]; sims = np.zeros((2000, 3))
    for b in range(2000):
        yr = (rng.random(len(y))[:, None] > cum[y]).sum(1); sims[b] = [qwk(yr, p) for p in preds]
    pairs = {}
    for i, j in combinations(range(3), 2):
        d = sims[:, i] - sims[:, j]; pairs[f"s{i}-s{j}"] = {"released_gap": float(base[i] - base[j]), "sd_diff_regraded": float(d.std()),
                                                         "reversal_prob": float(np.mean(np.sign(d) != np.sign(base[i] - base[j])))}
    out[f"regrade_{kind}"] = {"sd_single": sims.std(0).tolist(), "seed_sd": float(np.std(base, ddof=1)), "seed_range": float(max(base) - min(base)), "pairs": pairs}

Cp = pd.read_csv(SPL / "copy_pairs_p5.csv"); S = pd.read_csv(SPL / "splits_p5.csv").set_index("image")
for ds in ["aptos", "ddr"]:
    Z = [np.load(SPL / f"p5split_{ds}_random_s{s}.npz", allow_pickle=True) for s in range(3)]
    y = Z[0]["grade"]; leak = Z[0]["leak"]; grp = Z[0]["copy_group"]; img = Z[0]["image"] if "image" in Z[0].files else None
    preds = [((z["f"][:, None] > z["cutpoints"]).sum(1)) for z in Z]
    rec = {"n_leaked": int(leak.sum())}
    if img is not None:
        part = S.loc[img, "part"] if "part" in S.columns else None
        g = S.grade
        conc = np.zeros(len(y), bool)
        for i in np.where(leak)[0]:
            mates = Cp[(Cp.img_a == img[i]) | (Cp.img_b == img[i])]
            others = set(mates.img_a) | set(mates.img_b); others.discard(img[i])
            others = [o for o in others if o in g.index and S.loc[o, "split_random"] == "train"]   # the copies the model saw
            conc[i] = all(g[o] == y[i] for o in others)
        rec["leaked_concordant"] = int((leak & conc).sum()); rec["leaked_discordant"] = int((leak & ~conc).sum())
        for name, m in [("concordant", leak & conc), ("discordant", leak & ~conc)]:
            if m.sum() > 2: rec[f"exact_match_{name}"] = float(np.mean([(p[m] == y[m]).mean() for p in preds]))
    ug = np.unique(grp); gi = {u: np.where(grp == u)[0] for u in ug}
    def stat(ix, mk): return np.mean([qwk(y[ix][mk[ix]], p[ix][mk[ix]]) for p in preds])
    ds_ = []
    for _ in range(2000):
        ix = np.concatenate([gi[u] for u in rng.choice(ug, len(ug))])
        if leak[ix].sum() > 3: ds_.append(stat(ix, leak) - stat(ix, ~leak))
    rec["leaked_minus_clean_ci_B2000"] = np.nanpercentile(ds_, [2.5, 97.5]).tolist(); out[f"leak_{ds}"] = rec
(HERE / "results" / "p5_v4.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float)[:4000])
