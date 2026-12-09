"""Additional numbers: bootstrap CI of the reliability ceiling, per-grade reproducibility, test-set exposure,
and the ceiling for referable-DR kappa. Writes results/p5_extra.json."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)
HERE = Path(__file__).resolve().parent; rng = np.random.default_rng(7)
P = pd.read_csv(HERE / "phase0" / "p5_aptos_pairs.csv"); P = P[P.is_copy]
TT = P[(P.split_a == "train") & (P.split_b == "train")].reset_index(drop=True)
par = {}
def f(x):
    par.setdefault(x, x)
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
for a, b in zip(TT.id_code_a, TT.id_code_b): par[f(a)] = f(b)
TT["group"] = [f(x) for x in TT.id_code_a]
mix = pd.read_csv((DATA / "APTOS2019/extracted/train.csv")).diagnosis.value_counts(normalize=True).reindex(range(5)).values
W = (np.subtract.outer(range(5), range(5)) ** 2) / 16
def ceiling(d, prior=mix, K=5):
    C = np.zeros((5, 5)); np.add.at(C, (d.diagnosis_a, d.diagnosis_b), 1); np.add.at(C, (d.diagnosis_b, d.diagnosis_a), 1)
    rs = C.sum(1, keepdims=True); T = np.where(rs > 0, C / np.maximum(rs, 1), np.eye(5))
    J = prior[:, None] * T; E = np.outer(J.sum(1), J.sum(0)); return 1 - (W * J).sum() / (W * E).sum(), T, J
c0, T, J = ceiling(TT)
ug = TT.group.unique(); gi = {g: np.where(TT.group == g)[0] for g in ug}
bs = [ceiling(TT.iloc[np.concatenate([gi[g] for g in rng.choice(ug, len(ug))])])[0] for _ in range(2000)]
# referable ceiling: kappa of binary (>=2) under J
Jb = np.array([[J[:2, :2].sum(), J[:2, 2:].sum()], [J[2:, :2].sum(), J[2:, 2:].sum()]])
po = np.trace(Jb); pe = (Jb.sum(1) * Jb.sum(0)).sum(); kref = (po - pe) / (1 - pe)
sens_ceiling = Jb[1, 1] / Jb[1].sum()          # probability the other release is referable given one is referable
per_grade = {int(g): float(T[g, g]) for g in range(5)}
test_ids = set(P[P.split_a == "test"].id_code_a) | set(P[P.split_b == "test"].id_code_b)
tr_te = P[P.split_a != P.split_b]
exposed = set(np.where(tr_te.split_a == "test", tr_te.id_code_a, tr_te.id_code_b))
out = {"ceiling_qwk": float(c0), "ceiling_ci": np.percentile(bs, [2.5, 97.5]).tolist(),
       "ceiling_referable_kappa": float(kref), "referable_reproducibility": float(sens_ceiling),
       "per_grade_same_grade_prob": per_grade, "test_images_with_train_copy": len(exposed), "test_images_total": 1928,
       "group_sizes": TT.groupby("group").size().value_counts().to_dict() if False else pd.Series([len(set(TT.id_code_a[TT.group==g]) | set(TT.id_code_b[TT.group==g])) for g in ug]).value_counts().to_dict()}
(HERE / "results" / "p5_extra.json").write_text(json.dumps(out, indent=1, default=float)); print(json.dumps(out, indent=1, default=float))
np.save(HERE / "results" / "transition_T.npy", T)
