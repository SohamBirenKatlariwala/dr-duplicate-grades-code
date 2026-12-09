"""Phase 0: copy discovery in the APTOS 2019 originals (train 3,662 labelled + test 1,928 unlabelled), with a
method independent of any other pipeline.

Per image: retina crop (pixels whose largest RGB value > 15 on a 512 px preview), square pad, grayscale, resize to
64x64 (area). Features: 64-bit DCT perceptual hash (pHash, 8x8 low frequencies of 32x32) and the 64x64 z-scored
image. Candidate pairs: pHash Hamming distance <= 12. Verification: Pearson correlation (NCC) of the 64x64 z-scored
images, also against the horizontally flipped partner. The copy threshold is set from known non-copies: the 99.9th
percentile of NCC over 200,000 random pairs, and a pair is a copy if NCC >= max(that value, 0.95).
Outputs (phase0/): p5_aptos_features.npz, p5_aptos_pairs.csv, p5_aptos_summary.json,
p5_aptos_audit_montage_*.png (random sample of copy pairs for a blinded manual audit; grades not shown).
Usage: python p5_copies_aptos.py
"""
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.fft import dct
from scipy.ndimage import binary_erosion, gaussian_filter
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)

SRC = (DATA / "APTOS2019/extracted")
OUT = Path(__file__).resolve().parent


def feat(path):
    im = Image.open(path); im.draft("RGB", (512, 512)); im = im.convert("RGB")
    im.thumbnail((512, 512))
    a = np.asarray(im)
    m = a.max(2) > 15
    if m.any():
        r, c = np.where(m.any(1))[0], np.where(m.any(0))[0]
        a = a[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    h, w = a.shape[:2]; s = max(h, w)
    sq = np.zeros((s, s, 3), np.uint8); sq[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = a
    g = Image.fromarray(sq).convert("L")
    g32 = np.asarray(g.resize((32, 32), Image.BOX), np.float32)
    d = dct(dct(g32, axis=0, norm="ortho"), axis=1, norm="ortho")[:8, :8].ravel()
    bits = d > np.median(d[1:])
    # vessel-level detail: 128 px high-pass (minus a Gaussian blur, sigma 4 px) inside the eroded retina mask,
    # z-scored within the mask and zero outside, so the dark border and global brightness do not drive similarity
    g128 = np.asarray(g.resize((128, 128), Image.BOX), np.float32)
    hp = g128 - gaussian_filter(g128, 4)
    m128 = binary_erosion(g128 > 15, iterations=5)
    v = hp[m128]; z = np.zeros_like(hp)
    if v.size > 100:
        z[m128] = (v - v.mean()) / (v.std() + 1e-6)
    z /= np.sqrt(max(int(m128.sum()), 1) / z.size)      # so that mean(z_a * z_b) ~ correlation over the mask
    return bits, z.astype(np.float16), a.shape[1], a.shape[0]


def main():
    tr = pd.read_csv(SRC / "train.csv"); te = pd.read_csv(SRC / "test.csv")
    df = pd.concat([tr.assign(split="train"), te.assign(split="test", diagnosis=-1)], ignore_index=True)
    df["path"] = [str(SRC / f"{s}_images" / f"{i}.png") for s, i in zip(df.split, df.id_code)]
    fz = OUT / "p5_aptos_features_hp128.npz"
    if fz.exists():                       # reuse features from an earlier run (same code, same images)
        F = np.load(fz, allow_pickle=True); assert (F["ids"] == df.id_code.values).all()
        H = F["hash"]; Z = F["z"].astype(np.float32)
        df["crop_w"] = F["crop_w"] if "crop_w" in F.files else -1; df["crop_h"] = F["crop_h"] if "crop_h" in F.files else -1
    else:
        with Pool(8) as pool:
            res = pool.map(feat, df.path.tolist(), chunksize=16)
        H = np.array([r[0] for r in res]); Z = np.stack([r[1] for r in res]).astype(np.float32).reshape(len(df), -1)
        df["crop_w"] = [r[2] for r in res]; df["crop_h"] = [r[3] for r in res]
        np.savez_compressed(fz, ids=df.id_code.values, hash=H, z=Z.astype(np.float16),
                            crop_w=df.crop_w.values, crop_h=df.crop_h.values)
    n = len(df); Zf = Z.reshape(n, 128, 128)[:, :, ::-1].reshape(n, -1)
    # negatives: random pairs, computed in chunks to bound memory
    rng = np.random.default_rng(0); i, j = rng.integers(0, n, 200000), rng.integers(0, n, 200000); k = i != j
    i, j = i[k], j[k]
    ncc_neg = np.concatenate([np.maximum((Z[i[s:s + 10000]] * Z[j[s:s + 10000]]).mean(1),
                                         (Z[i[s:s + 10000]] * Zf[j[s:s + 10000]]).mean(1)) for s in range(0, len(i), 10000)])
    thr = max(float(np.quantile(ncc_neg, 0.999)), 0.95)
    # candidates by pHash Hamming distance
    Hi = H.astype(np.uint8); A_, B_, D_ = [], [], []
    for a in range(n - 1):
        d = (Hi[a + 1:] != Hi[a]).sum(1); cand = np.where(d <= 12)[0]
        A_.append(np.full(len(cand), a)); B_.append(cand + a + 1); D_.append(d[cand])
    A_, B_, D_ = np.concatenate(A_), np.concatenate(B_), np.concatenate(D_)
    ncc = np.concatenate([np.maximum((Z[A_[s:s + 5000]] * Z[B_[s:s + 5000]]).mean(1),
                                     (Z[A_[s:s + 5000]] * Zf[B_[s:s + 5000]]).mean(1)) for s in range(0, len(A_), 5000)])
    P = pd.DataFrame({"a": A_, "b": B_, "hamming": D_, "ncc": ncc})
    for c in ["id_code", "split", "diagnosis", "crop_w", "crop_h"]:
        P[c + "_a"] = df[c].values[P.a]; P[c + "_b"] = df[c].values[P.b]
    P["is_copy"] = P.ncc >= thr
    P.to_csv(OUT / "p5_aptos_pairs.csv", index=False)
    C = P[P.is_copy]
    tt = C[(C.split_a == "train") & (C.split_b == "train")]
    from sklearn.metrics import cohen_kappa_score
    summ = {"images": n, "train": int((df.split == "train").sum()), "test": int((df.split == "test").sum()),
            "ncc_threshold": thr, "neg_ncc_q999": float(np.quantile(ncc_neg, 0.999)), "candidates": len(P),
            "copy_pairs": len(C), "copy_pairs_train_train": len(tt),
            "copy_pairs_train_test": int(((C.split_a != C.split_b)).sum()),
            "copy_pairs_test_test": int(((C.split_a == "test") & (C.split_b == "test")).sum()),
            "images_in_any_copy_pair": int(len(set(C.a) | set(C.b))),
            "train_train_exact_agree": float((tt.diagnosis_a == tt.diagnosis_b).mean()) if len(tt) else None,
            "train_train_referable_agree": float(((tt.diagnosis_a >= 2) == (tt.diagnosis_b >= 2)).mean()) if len(tt) else None,
            "train_train_qwk": float(cohen_kappa_score(tt.diagnosis_a, tt.diagnosis_b, weights="quadratic")) if len(tt) else None,
            "train_train_crosstab": pd.crosstab(tt.diagnosis_a, tt.diagnosis_b).to_dict() if len(tt) else None}
    (OUT / "p5_aptos_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    # blinded audit montages: 50 random copy pairs + 25 near-threshold non-copies, no grades shown
    sel = pd.concat([C.sample(min(50, len(C)), random_state=1).assign(kind="copy"),
                     P[(~P.is_copy) & (P.ncc > thr - 0.1)].sample(min(25, int(((~P.is_copy) & (P.ncc > thr - 0.1)).sum())), random_state=1).assign(kind="near")])
    sel = sel.sample(frac=1, random_state=2).reset_index(drop=True)
    sel[["id_code_a", "id_code_b", "ncc", "kind"]].to_csv(OUT / "p5_aptos_audit_key.csv")
    for page in range(0, len(sel), 15):
        tiles = []
        for r in sel.iloc[page:page + 15].itertuples():
            pa, pb = [Image.open(df.path.values[x]).convert("RGB").resize((220, 220)) for x in (r.a, r.b)]
            t = Image.new("RGB", (450, 230), "white"); t.paste(pa, (5, 5)); t.paste(pb, (225, 5)); tiles.append(t)
        sheet = Image.new("RGB", (900, 230 * ((len(tiles) + 1) // 2)), "white")
        for k_, t in enumerate(tiles): sheet.paste(t, ((k_ % 2) * 450, (k_ // 2) * 230))
        sheet.save(OUT / f"p5_aptos_audit_montage_{page // 15 + 1}.png")
    print(json.dumps({k: v for k, v in summ.items() if k != "train_train_crosstab"}, indent=1))


if __name__ == "__main__":
    main()
