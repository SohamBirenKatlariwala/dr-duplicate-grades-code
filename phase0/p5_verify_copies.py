"""Phase 0: second, independent verification of the APTOS copy pairs (no human rater).

Detector 1 (p5_copies_aptos.py) used a 128 px high-pass correlation. This script checks every detected copy pair with
a different principle, keypoint geometry plus pixel residual at higher resolution:
  1. both images retina-cropped and resized to 512 px (long side); grayscale + CLAHE;
  2. ORB keypoints (3,000 per image), Hamming matching with Lowe's ratio test (0.8), also against the mirrored partner;
  3. RANSAC similarity transform (cv2.estimateAffinePartial2D, reprojection threshold 3 px): inlier count and ratio;
  4. after warping one image onto the other, the median absolute grayscale difference inside the overlap.
Negatives: the 300 highest-scoring NON-copy candidate pairs of detector 1 (the hardest look-alikes) and 300 random
pairs. Thresholds are set from the negatives (a pair verifies if inliers exceed the maximum over all negatives).
Outputs: p5_verify_pairs.csv, p5_verify_summary.json.
"""
import json
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)

SRC = (DATA / "APTOS2019/extracted")
OUT = Path(__file__).resolve().parent


def load(idc, split):
    a = cv2.imread(str(SRC / f"{split}_images" / f"{idc}.png"), cv2.IMREAD_COLOR)
    m = a.max(2) > 15
    if m.any():
        r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
        a = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    s = 512 / max(a.shape[:2])
    g = cv2.cvtColor(cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    return cv2.createCLAHE(2.0, (8, 8)).apply(g)


def match(g1, g2):
    orb = cv2.ORB_create(3000)
    k1, d1 = orb.detectAndCompute(g1, None); k2, d2 = orb.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 10 or len(k2) < 10: return 0, 0.0, 255.0
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = [m for m, n in (p for p in bf.knnMatch(d1, d2, k=2) if len(p) == 2) if m.distance < 0.8 * n.distance]
    if len(good) < 6: return len(good) // 3, 0.0, 255.0
    p1 = np.float32([k1[m.queryIdx].pt for m in good]); p2 = np.float32([k2[m.trainIdx].pt for m in good])
    M, inl = cv2.estimateAffinePartial2D(p1, p2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
    if M is None: return 0, 0.0, 255.0
    n_in = int(inl.sum())
    w = cv2.warpAffine(g1, M, (g2.shape[1], g2.shape[0]))
    ov = (cv2.warpAffine(np.ones_like(g1), M, (g2.shape[1], g2.shape[0])) > 0) & (g2 > 20)
    resid = float(np.median(np.abs(w[ov].astype(int) - g2[ov].astype(int)))) if ov.sum() > 1000 else 255.0
    return n_in, n_in / len(good), resid


def check(row):
    ida, sa, idb, sb, kind = row
    g1, g2 = load(ida, sa), load(idb, sb)
    best = max([match(g1, g2), match(g1, cv2.flip(g2, 1))], key=lambda t: t[0])
    return {"id_a": ida, "id_b": idb, "kind": kind, "inliers": best[0], "inlier_ratio": best[1], "resid": best[2]}


def main():
    P = pd.read_csv(OUT / "p5_aptos_pairs.csv")
    cp = P[P.is_copy]; hard = P[~P.is_copy].nlargest(300, "ncc")
    rng = np.random.default_rng(0)
    ids = pd.concat([P[["id_code_a", "split_a"]].set_axis(["id", "split"], axis=1),
                     P[["id_code_b", "split_b"]].set_axis(["id", "split"], axis=1)]).drop_duplicates("id").values
    rnd = [(ids[i][0], ids[i][1], ids[j][0], ids[j][1], "random") for i, j in rng.integers(0, len(ids), (300, 2)) if i != j]
    jobs = ([(r.id_code_a, r.split_a, r.id_code_b, r.split_b, "copy") for r in cp.itertuples()] +
            [(r.id_code_a, r.split_a, r.id_code_b, r.split_b, "hard_negative") for r in hard.itertuples()] + rnd)
    with Pool(8) as pool:
        res = pd.DataFrame(pool.map(check, jobs, chunksize=4))
    res.to_csv(OUT / "p5_verify_pairs.csv", index=False)
    neg = res[res.kind != "copy"]; c = res[res.kind == "copy"]
    thr_in = int(neg.inliers.max())
    summ = {"copy_pairs": len(c), "negatives": len(neg), "neg_max_inliers": thr_in,
            "neg_inliers_q99": float(neg.inliers.quantile(0.99)),
            "copy_inliers_min": int(c.inliers.min()), "copy_inliers_median": float(c.inliers.median()),
            "copies_verified": int((c.inliers > thr_in).sum()),
            "copy_resid_median": float(c.resid.median()), "neg_resid_median": float(neg.resid.median()),
            "copies_not_verified": c[c.inliers <= thr_in][["id_a", "id_b", "inliers", "resid"]].values.tolist()}
    (OUT / "p5_verify_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main()
