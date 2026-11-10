"""Summary figure for the feasibility test (reads out/results.json and out/examples.npz)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
R = json.loads((OUT / "results.json").read_text())
E = np.load(OUT / "examples.npz")
rows = R["per_subject"]
SETS = ["ECG", "EMG", "ECG+EMG"]
COL = {"ECG": "#D55E00", "EMG": "#0072B2", "ECG+EMG": "#8E44AD"}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "axes.titlelocation": "left"})

r_comb = {row["subject"]: row["ECG+EMG"]["r"] for row in rows}
order = sorted(r_comb, key=r_comb.get)
median_subj = order[len(order) // 2]
best_subj = order[-1]

fig = plt.figure(figsize=(7.4, 8.2))
gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.25], hspace=0.62, wspace=0.32)

for i, (subj, lab) in enumerate(((best_subj, "best"), (median_subj, "median"))):
    ax = fig.add_subplot(gs[i, :])
    t = E[f"{subj}_t"]; y = E[f"{subj}_vol"]; p = E[f"{subj}_ECG+EMG"]
    t0 = 250 if subj == "S1" else 100
    m = (t >= t0) & (t <= t0 + 60)
    ax.plot(t[m] - t0, y[m], color="#222222", lw=1.3, label="Spirometer (reference)")
    ax.plot(t[m] - t0, p[m], color=COL["ECG+EMG"], lw=1.3, label="Reconstructed from ECG + EMG")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Volume above end-\nexpiratory level (L)")
    ax.set_title(f"{'AB'[i]}  Subject {subj} ({lab} of 8): r = {r_comb[subj]:.2f} on held-out data")
    if i == 0:
        ax.legend(frameon=False, fontsize=8, loc="upper right", ncol=2)

# C: per-subject waveform correlation
ax = fig.add_subplot(gs[2, 0])
for row in rows:
    ax.plot([0, 1, 2], [row[k]["r"] for k in SETS], color="#BBBBBB", lw=0.7, zorder=1)
for j, k in enumerate(SETS):
    v = np.array([row[k]["r"] for row in rows]); c = np.array([row[k]["chance_r"] for row in rows])
    ax.scatter(np.full(8, j), v, color=COL[k], s=16, zorder=3)
    ax.errorbar(j + 0.2, v.mean(), yerr=v.std(ddof=1), fmt="s", color="k", ms=4, capsize=3, zorder=4)
    ax.scatter(np.full(8, j) - 0.2, c, marker="x", color="#888888", s=14, zorder=2)
ax.axhline(0, color="k", lw=0.6, ls=":")
ax.set_xticks([0, 1, 2], SETS)
ax.set_xlim(-0.5, 2.5)
ax.set_ylim(-0.3, 1.25)
ax.set_ylabel("Waveform correlation r (held-out)")
ax.set_xlabel("Feature set")
ax.set_title("C  Reconstruction accuracy, 8 subjects")
T = R["tests"]
def br(x1, x2, y, txt):
    ax.plot([x1, x1, x2, x2], [y - 0.03, y, y, y - 0.03], color="k", lw=0.8)
    ax.text((x1 + x2) / 2, y + 0.015, txt, ha="center", fontsize=7.5)
br(1, 2, 1.0, f"p = {T['ECG+EMG vs EMG [r]']:.3f}")
br(0, 2, 1.13, f"p = {T['ECG+EMG vs ECG [r]']:.3f}")
ax.text(0.02, 0.02, "× = chance (features time-shifted)\n■ = mean ± SD; Wilcoxon signed-rank",
        transform=ax.transAxes, fontsize=6.8, va="bottom")

# D: per-breath tidal volume, deep vs normal
ax = fig.add_subplot(gs[2, 1])
for row in rows:
    b = row["ECG+EMG_breaths"]
    vt, vp, deep = np.array(b["vt_true"]), np.array(b["vt_pred"]), np.array(b["deep"])
    s_t, s_p = vt.mean(), vp.mean()
    ax.scatter(vt[~deep] / s_t, vp[~deep] / s_p, s=7, color="#9ECAE1", alpha=0.8, lw=0)
    ax.scatter(vt[deep] / s_t, vp[deep] / s_p, s=7, color="#08306B", alpha=0.8, lw=0)
ax.scatter([], [], s=12, color="#9ECAE1", label="normal breaths")
ax.scatter([], [], s=12, color="#08306B", label="deep breaths")
ax.legend(frameon=False, fontsize=7.5, loc="center right")
auc = R["summary"]["ECG+EMG|deep_auc"]; vtr = R["summary"]["ECG+EMG|vt_r"]
n_br = sum(row["ECG+EMG_breaths"]["n_breaths"] for row in rows)
ax.text(0.98, 0.98, f"deep vs normal AUC = {auc[0]:.2f} ± {auc[1]:.2f}\nper-breath r = {vtr[0]:.2f} ± {vtr[1]:.2f}\n{n_br} breaths, 8 subjects",
        transform=ax.transAxes, ha="right", va="top", fontsize=7)
ax.set_xlabel("Spirometer tidal volume\n(× subject mean)")
ax.set_ylabel("Reconstructed tidal volume\n(× subject mean)")
ax.set_title("D  Breath size, ECG + EMG")

fig.text(0.01, 0.003, "Data: Biagetti et al. (2019) Data in Brief 25:104217 (CC BY 4.0). ECG derived from the diaphragm sEMG channel. "
         "Ridge regression, within-subject blocked 5-fold CV.", fontsize=6.5, color="#555555")
fig.savefig(OUT / "Feasibility_ECG_EMG_to_spiro.png", dpi=300, bbox_inches="tight")
print("saved", OUT / "Feasibility_ECG_EMG_to_spiro.png", "best", best_subj, "median", median_subj)
