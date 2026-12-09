"""Revision: recall of the hash-gated copy detector.

The detector scored only pairs that passed a pHash gate (Hamming <= 12). Here every one of the 15.6 million image pairs
of the 5,590 APTOS originals is scored with the same 128-px high-pass correlation (and against the mirrored partner),
without any gate. Pairs at or above the copy threshold that the gate missed are the detector's misses.
Output: results/p5_recall.json, results/p5_recall_missed_pairs.csv.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
Z = np.load(HERE / "phase0" / "p5_aptos_features_hp128.npz", allow_pickle=True)
ids = Z["ids"]; X = Z["z"].astype(np.float32); n, d = X.shape; side = int(np.sqrt(d))
def unit(A):
    A = A - A.mean(1, keepdims=True); return A / np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-8)
U = unit(X); Uf = unit(X.reshape(n, side, side)[:, :, ::-1].reshape(n, d))
summ = json.load(open(HERE / "phase0" / "p5_aptos_summary.json"))
thr = max(0.95, float(summ["neg_ncc_q999"]))
P = pd.read_csv(HERE / "phase0" / "p5_aptos_pairs.csv"); found = P[P.is_copy]
found_set = {frozenset((a, b)) for a, b in zip(found.id_code_a, found.id_code_b)}
hits, near = [], 0
for s in range(0, n, 512):
    C = np.maximum(U[s:s + 512] @ U.T, U[s:s + 512] @ Uf.T)
    for i in range(C.shape[0]):
        gi = s + i; C[i, :gi + 1] = -1
    a, b = np.where(C >= thr); hits += [(ids[s + i], ids[j], float(C[i, j])) for i, j in zip(a, b)]
    near += int(((C >= 0.80) & (C < thr)).sum())
H = pd.DataFrame(hits, columns=["id_a", "id_b", "r"])
H["found_by_gated_detector"] = [frozenset((x, y)) in found_set for x, y in zip(H.id_a, H.id_b)]
missed = H[~H.found_by_gated_detector]; missed.to_csv(HERE / "results" / "p5_recall_missed_pairs.csv", index=False)
out = {"pairs_scored": int(n * (n - 1) // 2), "threshold": thr, "exhaustive_copies": int(len(H)),
       "gated_copies": int(len(found_set)), "found_by_both": int(H.found_by_gated_detector.sum()), "missed_by_gate": int(len(missed)),
       "gated_not_in_exhaustive": int(len(found_set - {frozenset((x, y)) for x, y in zip(H.id_a, H.id_b)})),
       "pairs_between_0.80_and_threshold": near}
(HERE / "results" / "p5_recall.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
if len(missed): print(missed.head(20).to_string(index=False))
