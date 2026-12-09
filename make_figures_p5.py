"""Figures. Fig. 1: four APTOS copy pairs (identical photographs) released with different grades."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})   # Type 42: Type 3 digits rendered as "J" in proofs
from PIL import Image
import os as _os
DATA = Path(_os.environ.get("DR_DATA", "data"))  # folder holding the public datasets (see README)
HERE = Path(__file__).resolve().parent; SRC = (DATA / "APTOS2019/extracted/train_images")
P = pd.read_csv(HERE / "phase0" / "p5_aptos_pairs.csv"); P = P[P.is_copy & (P.split_a == "train") & (P.split_b == "train")]
P = P.assign(gap=(P.diagnosis_a - P.diagnosis_b).abs()).sort_values(["gap", "ncc"], ascending=False)
sel = P.drop_duplicates("id_code_a").head(4)
names = ["No DR", "Mild", "Moderate", "Severe", "PDR"]
fig, ax = plt.subplots(2, 4, figsize=(7.0, 3.75))
for j, r in enumerate(sel.itertuples()):
    for i, (idc, g) in enumerate([(r.id_code_a, r.diagnosis_a), (r.id_code_b, r.diagnosis_b)]):
        im = Image.open(SRC / f"{idc}.png").convert("RGB"); im.thumbnail((360, 360))
        ax[i, j].imshow(im); ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
        ax[i, j].set_title(f"grade {g} ({names[g]})", fontsize=8, pad=2)
        for s in ax[i, j].spines.values(): s.set_visible(False)
    ax[1, j].set_xlabel(f"pair {j + 1}: r = {r.ncc:.3f}", fontsize=8)
fig.tight_layout(h_pad=0.4, w_pad=0.3)
out = HERE / "figures"; out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_pairs.pdf", bbox_inches="tight", dpi=200); fig.savefig(out / "fig_pairs.png", bbox_inches="tight", dpi=150)
print(sel[["id_code_a", "id_code_b", "diagnosis_a", "diagnosis_b", "ncc"]].to_string(index=False))

# ---- Fig. 2: (a) per-grade reproducibility, (b) reliability ceiling vs scores ----
import json
X = json.load(open(HERE / "results" / "p5_extra.json")); R = json.load(open(HERE / "results" / "p5_results.json"))
BLUE, ORANGE, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#1f1f1e", "#6b6a64", "#e4e3df"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.edgecolor": MUTED, "pdf.fonttype": 42})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.45, 1.75), gridspec_kw={"width_ratios": [1.15, 1]})
pg = [X["per_grade_same_grade_prob"][str(g)] for g in range(5)]
a1.bar(range(5), pg, color=BLUE, width=0.65); a1.set_xticks(range(5)); a1.set_xticklabels(["0", "1", "2", "3", "4"])
a1.set_ylim(0, 1); a1.set_xlabel("grade of one release"); a1.set_ylabel("P(other release same grade)")
for i, v in enumerate(pg): a1.text(i, v + 0.02, f"{v:.2f}", ha="center", fontsize=6)
a1.set_title("(a) per-grade reproducibility", fontsize=7)
lk = {(r["dataset"], r["split"]): r for r in R["leakage"]}
rows = [("inter-release", X["ceiling_qwk"], X["ceiling_ci"], ORANGE), ("ours, random", lk[("aptos", "random")]["qwk"], lk[("aptos", "random")]["qwk_ci"], BLUE),
        ("ours, grouped", lk[("aptos", "grouped")]["qwk"], lk[("aptos", "grouped")]["qwk_ci"], BLUE)]
for i, (lab, v, ci, col) in enumerate(rows):
    a2.errorbar(v, i, xerr=[[v - ci[0]], [ci[1] - v]], fmt="o", color=col, ms=3.5, capsize=2, lw=1, zorder=4, mfc="white" if i == 0 else col)
for v, lab, dx, ha in [(0.873, "[4]", -0.003, "right"), (0.909, "[5]", 0.003, "left")]:
    a2.axvline(v, color=INK, lw=0.8, ls=":", zorder=3)
    a2.text(v + dx, -0.75, lab, fontsize=6, color=INK, ha=ha, va="center")
a2.set_yticks(range(3)); a2.set_yticklabels([r[0] for r in rows]); a2.set_ylim(2.5, -1.05); a2.set_xlim(0.75, 0.95)
a2.set_xlabel("QWK (APTOS)"); a2.set_title("(b) agreement vs scores", fontsize=7)
for ax in (a1, a2):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.grid(axis="x" if ax is a2 else "y", color=GRID, lw=0.5); ax.set_axisbelow(True)
fig.tight_layout(w_pad=0.8)
fig.savefig(out / "fig_ceiling.pdf", bbox_inches="tight"); fig.savefig(out / "fig_ceiling.png", bbox_inches="tight", dpi=200)
print("fig_ceiling written")

# ---- Fig. 3: re-graded QWK distribution per seed vs QWK against released labels ----
sims = np.load(HERE / "results" / "regrade_samples_aptos_random.npy"); V = json.load(open(HERE / "results" / "p5_v3.json"))["aptos"]
cols = [BLUE, ORANGE, "#1baf7a"]
fig, ax = plt.subplots(figsize=(3.45, 1.55))
bins = np.linspace(0.74, 0.90, 65)
for k in range(3):
    ax.hist(sims[:, k], bins=bins, color=cols[k], alpha=0.45, label=f"seed {k}, re-graded")
    ax.axvline(V["seed_qwk"][k], color=cols[k], lw=1.2)
ax.set_xlabel("QWK on the APTOS test split"); ax.set_ylabel("re-gradings")
ax.text(V["seed_qwk"][0] - 0.002, ax.get_ylim()[1] * 0.55, "released\nlabels", ha="right", fontsize=6, color=INK)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, handlelength=1.2, columnspacing=1.0)
fig.tight_layout(); fig.savefig(out / "fig_regrade.pdf", bbox_inches="tight"); fig.savefig(out / "fig_regrade.png", bbox_inches="tight", dpi=200)
print("fig_regrade written")
