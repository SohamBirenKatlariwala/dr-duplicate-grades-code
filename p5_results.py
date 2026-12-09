"""All reported numbers, with 95% bootstrap intervals (B = 2,000, unit = copy group or test-image group).

Inputs (this study's own outputs):
  phase0/p5_aptos_pairs.csv      APTOS originals, detector 1 (pHash + 128 px high-pass correlation)
  phase0/p5_verify_summary.json  detector 2 (ORB + RANSAC + aligned residual)
  p5_split_download/p5split/copy_pairs_p5.csv, splits_p5.csv, p5split_*.npz   256 px release: APTOS + DDR copies,
                                          random vs copy-grouped splits, 3 seeds each
Outputs: results/ (CSV + JSON) used by the paper.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"; OUT.mkdir(exist_ok=True)
SPL = HERE / "p5_split_download" / "p5split"
rng = np.random.default_rng(2027); B = 2000


def qwk(a, b):
    return cohen_kappa_score(a, b, weights="quadratic", labels=[0, 1, 2, 3, 4]) if len(set(a) | set(b)) > 1 else np.nan


def agree(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return {"pairs": len(a), "exact": float((a == b).mean()), "within1": float((abs(a - b) <= 1).mean()),
            "referable": float(((a >= 2) == (b >= 2)).mean()), "qwk": float(qwk(a, b))}


def boot_pairs(P, groups, stat):
    """Bootstrap over copy groups: resample groups, keep all pairs of each group."""
    ug = np.unique(groups); idx = {g: np.where(groups == g)[0] for g in ug}; vals = []
    for _ in range(B):
        take = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))]); vals.append(stat(P.iloc[take]))
    return np.nanpercentile(vals, [2.5, 97.5]).tolist()


def components(a_ids, b_ids):
    par = {}
    def f(x):
        par.setdefault(x, x)
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in zip(a_ids, b_ids): par[f(a)] = f(b)
    return {x: f(x) for x in list(par)}


def main():
    res = {}
    # ---- A. APTOS originals (detector 1, primary) ----
    P = pd.read_csv(HERE / "phase0" / "p5_aptos_pairs.csv"); P = P[P.is_copy]
    TT = P[(P.split_a == "train") & (P.split_b == "train")].copy()
    comp = components(TT.id_code_a, TT.id_code_b); TT["group"] = TT.id_code_a.map(comp)
    a, b = TT.diagnosis_a.values, TT.diagnosis_b.values
    r = agree(a, b)
    for k, fn in [("exact", lambda d: (d.diagnosis_a == d.diagnosis_b).mean()),
                  ("referable", lambda d: ((d.diagnosis_a >= 2) == (d.diagnosis_b >= 2)).mean()),
                  ("qwk", lambda d: qwk(d.diagnosis_a, d.diagnosis_b))]:
        r[k + "_ci"] = boot_pairs(TT, TT.group.values, fn)
    gsz = pd.Series(list(comp.values())).value_counts()
    r.update(groups=int(len(gsz)), images=int(len(comp)), group_size_max=int(gsz.max()),
             conflicting_groups=int(TT.groupby("group").apply(lambda d: len(set(d.diagnosis_a) | set(d.diagnosis_b)) > 1).sum()),
             train_test_pairs=int((P.split_a != P.split_b).sum()), test_test_pairs=int(((P.split_a == "test") & (P.split_b == "test")).sum()))
    # grade-weighted agreement: weight each pair so the distribution of its lower grade matches the APTOS train mix
    tr = pd.read_csv((DATA / "APTOS2019/extracted/train.csv")); mix = tr.diagnosis.value_counts(normalize=True)
    lo = np.minimum(a, b); pmix = pd.Series(lo).value_counts(normalize=True); w = np.array([mix[g] / pmix[g] for g in lo])
    r["exact_grade_weighted"] = float(np.average(a == b, weights=w)); r["referable_grade_weighted"] = float(np.average((a >= 2) == (b >= 2), weights=w))
    # disagreement matrix (symmetrised) and noise floor: expected QWK of a perfect predictor against labels corrupted by T
    C = np.zeros((5, 5)); np.add.at(C, (a, b), 1); np.add.at(C, (b, a), 1); T = C / C.sum(1, keepdims=True)
    prior = mix.reindex(range(5)).values; J = prior[:, None] * T; W = (np.subtract.outer(range(5), range(5)) ** 2) / 16
    E = np.outer(J.sum(1), J.sum(0)); r["noise_floor_qwk"] = float(1 - (W * J).sum() / (W * E).sum())
    pd.DataFrame(C.astype(int) // 2 + np.diag(np.diag(C).astype(int) // 2 * 0), index=range(5), columns=range(5))
    pd.crosstab(a, b).to_csv(OUT / "aptos_copy_crosstab.csv")
    res["aptos_originals"] = r
    v = json.load(open(HERE / "phase0" / "p5_verify_summary.json")); v.pop("copies_not_verified", None); res["detector2"] = v
    # ---- B. 256 px release: APTOS + DDR (copy detector inside the split notebook) ----
    S = pd.read_csv(SPL / "splits_p5.csv"); Cp = pd.read_csv(SPL / "copy_pairs_p5.csv"); g = S.set_index("image").grade
    for ds in ["aptos", "ddr"]:
        c = Cp[Cp.img_a.str.startswith(ds)]; a_, b_ = g[c.img_a].values, g[c.img_b].values
        rr = agree(a_, b_); grp = S.set_index("image").copy_group[c.img_a].values; c = c.assign(ga=a_, gb=b_)
        rr["qwk_ci"] = boot_pairs(c, grp, lambda d: qwk(d.ga, d.gb)); rr["exact_ci"] = boot_pairs(c, grp, lambda d: (d.ga == d.gb).mean())
        sub = S[S.domain == ds]; rr["images_in_copies"] = int(sub.copy_group.duplicated(keep=False).sum())
        res[f"{ds}_256"] = rr
    s1 = set(map(frozenset, zip(TT.id_code_a, TT.id_code_b)))
    s2 = set(map(frozenset, zip(Cp[Cp.img_a.str.startswith("aptos")].img_a.str.replace("aptos_aptos_", ""),
                                Cp[Cp.img_a.str.startswith("aptos")].img_b.str.replace("aptos_aptos_", ""))))
    res["aptos_detector_agreement"] = {"originals_train_pairs": len(s1), "release256_pairs": len(s2), "shared": len(s1 & s2)}
    # ---- C. leakage experiment ----
    rows = []
    for ds in ["aptos", "ddr"]:
        for kind in ["random", "grouped"]:
            Z = [np.load(SPL / f"p5split_{ds}_{kind}_s{s}.npz", allow_pickle=True) for s in range(3)]
            y = Z[0]["grade"]; leak = Z[0]["leak"]; grp = Z[0]["copy_group"]
            preds = [((z["f"][:, None] > z["cutpoints"]).sum(1)) for z in Z]
            def stat(ix, mask=None):
                return np.mean([qwk(y[ix][m], p[ix][m]) for p in preds for m in [np.ones(len(ix), bool) if mask is None else mask[ix]]])
            ug = np.unique(grp); gi = {u: np.where(grp == u)[0] for u in ug}
            boots = [np.concatenate([gi[u] for u in rng.choice(ug, len(ug))]) for _ in range(B)]
            allix = np.arange(len(y)); rec = {"dataset": ds, "split": kind, "n_test": len(y), "leaked": int(leak.sum()),
                                              "qwk": stat(allix), "qwk_ci": np.percentile([stat(ix) for ix in boots], [2.5, 97.5]).tolist()}
            if leak.sum() > 10:
                rec["qwk_leaked"] = stat(allix, leak); rec["qwk_clean"] = stat(allix, ~leak)
                rec["leaked_minus_clean_ci"] = np.nanpercentile([stat(ix, leak) - stat(ix, ~leak) for ix in boots[:1000]], [2.5, 97.5]).tolist()
            rec["majority_qwk"] = 0.0
            rows.append(rec)
    L = pd.DataFrame(rows); L.to_csv(OUT / "leakage.csv", index=False); res["leakage"] = rows
    (OUT / "p5_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
