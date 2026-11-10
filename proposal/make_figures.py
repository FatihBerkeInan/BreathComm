"""Figures for the pre-lab proposal.

Fig 1 / Fig 2 are MOCK-UPS (simulated, plausible values; no experimental data).
Fig M1-M3 describe the system; M3 uses the app's real template generator.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from breathcomm.templates import LIBRARY, Baseline, TemplateGenConfig, build_template  # noqa: E402

OUT = ROOT / "figures"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)

C_ECG, C_EMG, C_BOTH, C_SPIRO = "#D55E00", "#0072B2", "#8E44AD", "#222222"
DEPTH_C = {"Shallow": "#9ecae1", "Normal": "#4292c6", "Deep": "#08306b"}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "axes.titlesize": 10, "axes.titlelocation": "left"})


def mock(fig):
    fig.text(0.995, 0.005, "MOCK-UP – simulated values, not experimental data",
             ha="right", va="bottom", fontsize=7, color="#b03030", style="italic")


def star(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."


def bracket(ax, x1, x2, y, text):
    ax.plot([x1, x1, x2, x2], [y - 1.5, y, y, y - 1.5], color="k", lw=0.8)
    ax.text((x1 + x2) / 2, y + 0.5, text, ha="center", va="bottom", fontsize=8)


cfg = TemplateGenConfig()
cfg.depth_levels = {"S": 0.6, "M": 1.0, "D": 1.5}

# ===================================================================== Fig 1
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 2, hspace=0.45, wspace=0.32)

# A: example trial
axA = gs[0, 0].subgridspec(3, 1, hspace=0.12)
tpl = build_template(LIBRARY[0], Baseline(amplitude=0.55, t_insp=1.5, t_exp=2.0), cfg)
fs = 100
t = np.arange(0, tpl.duration + 1.0, 1 / fs)
vol = np.interp(t - 0.3, tpl.t, tpl.v, left=0, right=0) * 0.95 + rng.normal(0, 0.004, t.size)
flow = np.gradient(vol, t)
insp = np.clip(flow, 0, None)
emg_rms = 4 + 55 * np.convolve(insp, np.ones(15) / 15, "same") + rng.normal(0, 1.0, t.size)
hr = 68 + 9 * np.convolve(vol, np.ones(120) / 120, "same") / 0.8 + rng.normal(0, 0.4, t.size)
axes = [fig.add_subplot(axA[i]) for i in range(3)]
for ax, y, c, lab in zip(axes, (vol, emg_rms, hr), (C_SPIRO, C_EMG, C_ECG),
                         ("Volume\n(L)", "EMG RMS\n(µV)", "HR\n(bpm)")):
    ax.plot(t, y, color=c, lw=1.2)
    ax.set_ylabel(lab, fontsize=8)
    for b in tpl.breaths:
        ax.axvspan(b.start + 0.3, b.start + 0.3 + b.t_insp, color="#cccccc", alpha=0.35, lw=0)
    ax.tick_params(labelsize=7)
for ax in axes[:2]:
    ax.set_xticklabels([])
axes[0].plot(t, np.interp(t, tpl.t, tpl.v, left=0, right=0), color="#999999", lw=1, ls="--", label="target")
axes[0].legend(fontsize=6.5, frameon=False, loc="upper right")
for b in tpl.breaths:
    axes[0].text(b.start + 0.3 + b.t_insp / 2, 0.92, f"B{b.index}", ha="center", fontsize=7)
axes[0].set_ylim(-0.05, 1.0)
axes[2].set_xlabel("Time (s)")
axes[0].set_title("A  Example trial: ‘YES’ (S–D–S)")

# B: EMG integral vs tidal volume (repeated-measures correlation)
axB = fig.add_subplot(gs[0, 1])
for s in range(6):
    off = rng.normal(0, 8)
    for name, lvl in (("Shallow", 0.6), ("Normal", 1.0), ("Deep", 1.5)):
        vt = rng.normal(0.55 * lvl, 0.06 * lvl, 14)
        emg = off + 62 * vt + rng.normal(0, 5, 14)
        axB.scatter(vt, emg, s=9, color=DEPTH_C[name], alpha=0.75, lw=0,
                    label=name if s == 0 else None)
    xs = np.array([0.25, 1.0])
    axB.plot(xs, off + 62 * xs, color="#555555", lw=0.6, alpha=0.6)
axB.set_xlabel("Spirometer tidal volume, V$_T$ (L)")
axB.set_ylabel("EMG inspiratory integral (µV·s)")
axB.set_title("B  EMG vs. reference V$_T$")
axB.legend(title="Instructed depth", fontsize=7, title_fontsize=7, frameon=False, loc="upper left")
axB.text(0.97, 0.05, "r$_{rm}$ = 0.74 [0.71, 0.77]\np < 0.001\nN = 15, 3,600 breaths\n(6 participants shown)",
         transform=axB.transAxes, ha="right", va="bottom", fontsize=7)

# C: Bland-Altman for inspiratory time
axC = fig.add_subplot(gs[1, 0])
ref = rng.uniform(0.8, 2.6, 260)
diff = rng.normal(-0.06, 0.19, 260)
m = ref + diff / 2
axC.scatter(m, diff, s=7, color=C_EMG, alpha=0.5, lw=0)
bias, sd = diff.mean(), diff.std(ddof=1)
for y, ls, lab in ((bias, "-", f"bias {bias:+.2f} s"), (bias + 1.96 * sd, "--", f"+1.96 SD {bias + 1.96 * sd:+.2f} s"),
                   (bias - 1.96 * sd, "--", f"−1.96 SD {bias - 1.96 * sd:+.2f} s")):
    axC.axhline(y, color="k", ls=ls, lw=0.8)
    axC.text(2.85, y + 0.02, lab, fontsize=6.5, va="bottom", ha="right",
             bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.85))
axC.set_xlabel("Mean of EMG and spirometer T$_i$ (s)")
axC.set_ylabel("EMG − spirometer T$_i$ (s)")
axC.set_title("C  Breath-duration agreement (Bland–Altman)")
axC.set_ylim(-0.9, 0.8)

# D: 3-class depth accuracy by feature set
axD = fig.add_subplot(gs[1, 1])
acc = {"ECG": rng.normal(49, 8, 15), "EMG": rng.normal(71, 9, 15), "ECG+EMG": rng.normal(79, 7, 15)}
cols = [C_ECG, C_EMG, C_BOTH]
bp = axD.boxplot(list(acc.values()), widths=0.5, patch_artist=True, showfliers=False)
for patch, c in zip(bp["boxes"], cols):
    patch.set(facecolor=c, alpha=0.25, edgecolor=c)
for med in bp["medians"]:
    med.set(color="k")
for i in range(15):
    axD.plot([1, 2, 3], [acc[k][i] for k in acc], color="#999999", lw=0.4, alpha=0.6)
for j, (k, c) in enumerate(zip(acc, cols)):
    axD.scatter(np.full(15, j + 1) + rng.normal(0, 0.04, 15), acc[k], s=10, color=c, zorder=3)
axD.axhline(100 / 3, color="k", ls=":", lw=0.8)
axD.text(0.55, 100 / 3 + 1, "chance 33.3%", fontsize=7)
axD.set_xticks([1, 2, 3], list(acc))
axD.set_ylabel("Depth classification accuracy (%)")
axD.set_xlabel("Feature set")
axD.set_ylim(20, 112)
bracket(axD, 2, 3, 98, "p = 0.008 **")
bracket(axD, 1, 3, 105, "p < 0.001 ***")
axD.set_title("D  Shallow / normal / deep discrimination")
axD.text(0.98, 0.02, "Repeated-measures ANOVA F(2,28) = 61.3, p < 0.001\npost hoc paired t, Holm-corrected",
         transform=axD.transAxes, ha="right", va="bottom", fontsize=6.5)
mock(fig)
fig.savefig(OUT / "Fig1_Aim1_mockup.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ===================================================================== Fig 2
words = ["YES", "NO", "HELP", "WATER", "STOP", "PAIN", "MORE", "BATH."]
fig = plt.figure(figsize=(7.2, 6.4))
gs = fig.add_gridspec(2, 2, hspace=0.8, wspace=0.38)

axA = fig.add_subplot(gs[0, 0])
cm = np.zeros((8, 8))
diag = rng.normal(74, 7, 8)
for i in range(8):
    rest = rng.dirichlet(np.ones(7) * 0.6) * (100 - diag[i])
    cm[i] = np.insert(rest, i, diag[i])
im = axA.imshow(cm, cmap="Purples", vmin=0, vmax=100)
for i in range(8):
    for j in range(8):
        if cm[i, j] >= 5:
            axA.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=6,
                     color="white" if cm[i, j] > 55 else "k")
axA.set_xticks(range(8), words, rotation=60, fontsize=7)
axA.set_yticks(range(8), words, fontsize=7)
axA.set_xlabel("Predicted command")
axA.set_ylabel("Target command")
axA.spines[:].set_visible(True)
cb = fig.colorbar(im, ax=axA, fraction=0.046, pad=0.03)
cb.set_label("% of target trials", fontsize=7)
cb.ax.tick_params(labelsize=6)
axA.set_title("A  Confusion matrix (ECG+EMG)")
axA.text(0.5, -0.42, "Accuracy 74.1 ± 8.2%, Cohen’s κ = 0.70 (held-out trials, pooled N = 15)",
         transform=axA.transAxes, ha="center", fontsize=6.5)

axB = fig.add_subplot(gs[0, 1])
K = np.array([2, 3, 4, 6, 8])
curves = {"ECG": [71, 55, 46, 37, 31], "EMG": [93, 85, 78, 68, 62], "ECG+EMG": [97, 92, 88, 81, 74]}
sds = {"ECG": 9, "EMG": 7, "ECG+EMG": 5}
for (k, v), c in zip(curves.items(), cols):
    axB.errorbar(K, v, yerr=sds[k], color=c, marker="o", ms=4, capsize=2.5, lw=1.3, label=k)
kk = np.linspace(2, 8, 50)
axB.plot(kk, 100 / kk, "k:", lw=0.9, label="chance (1/N)")
axB.axhline(80, color="#2a9d8f", ls="--", lw=0.9)
axB.text(8.0, 81.5, "80% criterion", ha="right", fontsize=6.5, color="#2a9d8f")
axB.annotate("largest reliable\nvocabulary = 6", xy=(6, 81), xytext=(6.3, 93), fontsize=7,
             arrowprops=dict(arrowstyle="->", lw=0.7))
axB.set_xticks(K)
axB.set_xlabel("Vocabulary size (number of commands)")
axB.set_ylabel("Classification accuracy (%)")
axB.set_ylim(0, 105)
axB.legend(fontsize=7, frameon=False, loc="lower left")
axB.set_title("B  Accuracy vs. vocabulary size")

axC = fig.add_subplot(gs[1, 0])
p8 = {}
for k, mu, sd in (("ECG", 31, 8), ("EMG", 62, 10), ("ECG+EMG", 74.1, 8.2)):   # sample mean/SD = stated values
    x = rng.normal(0, 1, 15)
    p8[k] = mu + sd * (x - x.mean()) / x.std(ddof=1)
for i in range(15):
    axC.plot([1, 2, 3], [p8[k][i] for k in p8], color="#999999", lw=0.5)
for j, (k, c) in enumerate(zip(p8, cols)):
    axC.scatter(np.full(15, j + 1), p8[k], color=c, s=12, zorder=3)
    axC.errorbar(j + 1.18, p8[k].mean(), yerr=p8[k].std(ddof=1), fmt="s", color="k", ms=4, capsize=3)
axC.axhline(12.5, color="k", ls=":", lw=0.8)
axC.text(3.45, 8, "chance 12.5%", fontsize=7, ha="right")
axC.set_xticks([1, 2, 3], list(p8))
axC.set_xlim(0.5, 3.5)
axC.set_ylim(0, 112)
axC.set_xlabel("Feature set")
axC.set_ylabel("8-class accuracy, held-out trials (%)")
bracket(axC, 2, 3, 96, "p = 0.004 **")
bracket(axC, 1, 3, 104, "p < 0.001 ***")
axC.set_title("C  Per-participant accuracy (8 commands)")
axC.text(0.98, 0.17, "All sets > chance: one-sample t, p < 0.001\nPaired t (Holm): ECG+EMG vs EMG, vs ECG",
         transform=axC.transAxes, ha="right", va="bottom", fontsize=6.5)

axD = fig.add_subplot(gs[1, 1])
trial_min = 19.0 / 60


def itr(n, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    b = np.log2(n) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / (n - 1))
    return np.maximum(b, 0) / trial_min


for (k, v), c in zip(curves.items(), cols):
    axD.plot(K, itr(K, np.array(v) / 100), marker="o", ms=4, color=c, label=k)
axD.set_xticks(K)
axD.set_xlabel("Vocabulary size (number of commands)")
axD.set_ylabel("Information transfer rate (bits/min)")
axD.legend(fontsize=7, frameon=False, loc="center right")
axD.set_title("D  Information transfer rate (Wolpaw)")
axD.text(0.98, 0.10, "19 s per trial (cue + 3 breaths + rest)", transform=axD.transAxes,
         ha="right", va="bottom", fontsize=6.5)
mock(fig)
fig.savefig(OUT / "Fig2_Aim2_mockup.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ================================================ Fig M1: system block diagram
fig, ax = plt.subplots(figsize=(7.2, 2.9))
ax.set_xlim(0, 100)
ax.set_ylim(0, 40)
ax.axis("off")


def box(x, y, w, h, text, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5",
                                fc=fc, ec="#444444", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.2)


def arrow(x1, y1, x2, y2, text=""):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.8, color="#333"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 - 3.2, text, ha="center", fontsize=6.3, color="#333")


box(1, 29, 22, 9, "Pneumotachograph +\nMPXV7002DP ΔP sensor\n(airflow reference)", "#e8f5e9")
box(1, 16, 22, 9, "AD8232 ECG front end\n3 electrodes (RA/LA/RL)\nbandpass 0.5–40 Hz", "#fdebd0")
box(1, 3, 22, 9, "MyoWare 2.0 sEMG\nparasternal intercostal\n(2nd ICS, raw output)", "#dbe9f6")
box(33, 12, 18, 16, "Arduino Uno\n10-bit ADC A0/A1/A2\nTimer1 ISR @ 1 kHz\nUSB serial 500 kbaud", "#eeeeee")
box(61, 12, 18, 16, "BreathComm app\n(Python/PyQt5)\ncue + live feedback\nevent markers", "#f3e5f5")
box(84, 23, 15, 12, "CSV per trial\n+ events\n+ raw stream", "#fafafa")
box(84, 4, 15, 13, "Offline analysis\nfilters, features,\nclassifiers, stats", "#fafafa")
for y in (33.5, 20.5, 7.5):
    arrow(23.8, y, 32.6, 20)
arrow(51.6, 20, 60.6, 20, "USB")
arrow(79.6, 22, 83.6, 28)
arrow(91.5, 22.5, 91.5, 17.6)
ax.text(70, 7.5, "gray target + green spirometer\nshown to participant", ha="center", fontsize=6.5, style="italic")
ax.text(50, 0.3, "Laptop on battery power (no mains connection) during recording", ha="center",
        fontsize=6.5, color="#b03030")
fig.savefig(OUT / "FigM1_system.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ================================================ Fig M2: session timeline
phases = [("Consent & screening", 10, "#bbbbbb"), ("Skin prep & sensors", 15, "#bbbbbb"),
          ("Signal\ncheck", 3, "#a6cee3"), ("Calibration\n60 s rest", 3, "#1f78b4"),
          ("Training\n8 commands", 12, "#b2df8a"), ("Block 1\n20 trials", 7, "#6a3d9a"), ("Rest", 2, "#eeeeee"),
          ("Block 2\n20 trials", 7, "#6a3d9a"), ("Rest", 2, "#eeeeee"), ("Block 3\n20 trials", 7, "#6a3d9a"),
          ("Rest", 2, "#eeeeee"), ("Block 4\n20 trials", 7, "#6a3d9a"), ("No-feedback\nblock (24)", 8, "#cab2d6"),
          ("Debrief", 3, "#bbbbbb")]
fig, ax = plt.subplots(figsize=(7.2, 1.9))
x = 0
for i, (name, dur, c) in enumerate(phases):
    ax.barh(0, dur, left=x, color=c, edgecolor="white", height=0.6)
    ax.text(x + dur / 2, 0.42 if i % 2 else -0.42, name, ha="center", va="bottom" if i % 2 else "top", fontsize=6)
    x += dur
ax.set_xlim(0, x)
ax.set_ylim(-1.2, 1.2)
ax.set_yticks([])
ax.set_xticks(np.arange(0, x + 1, 10))
ax.set_xlabel(f"Time from arrival (min); total ≈ {x} min per participant")
for s in ("left", "top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig(OUT / "FigM2_timeline.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ================================================ Fig M3: command set (real generator)
mapping = dict(zip(["YES", "NO", "HELP", "WATER", "STOP", "PAIN", "MORE", "BATHROOM"],
                   ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08"]))
byid = {s.template_id: s for s in LIBRARY}
fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.0), sharey=True)
for ax, (w, tid) in zip(axs.flat, mapping.items()):
    tp = build_template(byid[tid], Baseline(amplitude=1.0), cfg)
    ax.plot(tp.t, tp.v, color="#777777", lw=1.6)
    ax.set_title(f"{w}  ({tid})", fontsize=8, loc="center")
    ax.set_xlim(0, 12.5)
    ax.tick_params(labelsize=6.5)
    ax.axhline(0, color="#dddddd", lw=0.6, zorder=0)
for ax in axs[:, 0]:
    ax.set_ylabel("Target V$_T$\n(× baseline)", fontsize=7)
for ax in axs[1]:
    ax.set_xlabel("Time (s)", fontsize=7)
fig.tight_layout()
fig.savefig(OUT / "FigM3_commands.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print("figures written to", OUT)
