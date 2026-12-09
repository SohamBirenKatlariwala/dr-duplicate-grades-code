"""DDR contrast (ceiling + re-grading) and data for the re-grading figure. Writes results/p5_v3.json and
results/regrade_samples_aptos_random.npy."""
import json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import cohen_kappa_score
HERE = Path(__file__).resolve().parent; SPL = HERE / "p5_split_download" / "p5split"; rng = np.random.default_rng(13)
def qwk(a, b): return cohen_kappa_score(a, b, weights="quadratic", labels=[0, 1, 2, 3, 4])
S = pd.read_csv(SPL / "splits_p5.csv"); C = pd.read_csv(SPL / "copy_pairs_p5.csv"); g = S.set_index("image").grade
W = (np.subtract.outer(range(5), range(5)) ** 2) / 16; out = {}
for ds in ["aptos", "ddr"]:
    c = C[C.img_a.str.startswith(ds)]; a, b = g[c.img_a].values, g[c.img_b].values
    M = np.zeros((5, 5)); np.add.at(M, (a, b), 1); np.add.at(M, (b, a), 1); rs = M.sum(1, keepdims=True)
    T = np.where(rs > 0, M / np.maximum(rs, 1), np.eye(5)); mix = np.bincount(S[S.domain == ds].grade, minlength=5) / (S.domain == ds).sum()
    J = mix[:, None] * T; E = np.outer(J.sum(1), J.sum(0)); ceil = float(1 - (W * J).sum() / (W * E).sum())
    Z = [np.load(SPL / f"p5split_{ds}_random_s{s}.npz", allow_pickle=True) for s in range(3)]
    y = Z[0]["grade"]; preds = [((z["f"][:, None] > z["cutpoints"]).sum(1)) for z in Z]; cum = np.cumsum(T, 1)
    sims = np.array([[qwk((rng.random(len(y))[:, None] > cum[y]).sum(1), p) for p in preds] for _ in range(1000)])
    base = [qwk(y, p) for p in preds]
    out[ds] = {"ceiling_256": ceil, "seed_qwk": base, "regraded_mean": float(sims.mean()), "regraded_sd": float(sims.std(0).mean()),
               "seed_range": float(max(base) - min(base))}
    if ds == "aptos": np.save(HERE / "results" / "regrade_samples_aptos_random.npy", sims)
(HERE / "results" / "p5_v3.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
