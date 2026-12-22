"""Figures for the paper, drawn directly from results/*.csv (python build/make_figures.py)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
RES, OUT = os.path.join(ROOT, "results"), os.path.join(ROOT, "figures")
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"word": "#257de0", "word+collapse": "#f47230", "word+dictionary": "#00b894",
       "word+learned": "#f2a600", "char": "#ee7fac", "char+dictionary": "#008a17"}
MRK = {"word": "o", "word+collapse": "v", "word+dictionary": "s", "word+learned": "D",
       "char": "^", "char+dictionary": "P"}
LAB = {"word": "Word TF-IDF + LR", "word+collapse": "Word + collapse-only",
       "word+dictionary": "Word + dictionary normalizer", "word+learned": "Word + learned normalizer",
       "char": "Char TF-IDF + LR", "char+dictionary": "Char + dictionary normalizer"}
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2})

def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

# ---- Figure 1: macro-F1 vs p (split seed 42), two panels
main = pd.read_csv(os.path.join(RES, "main_seed42.csv"))
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), dpi=300, sharey=True)
for ax, names, title in [(axes[0], ["word", "word+collapse", "word+dictionary", "word+learned"], "(a) Word-level model"),
                         (axes[1], ["char", "char+dictionary"], "(b) Character-level model")]:
    for n in names:
        d = main[main.setting == n].sort_values("p")
        ax.errorbar(d.p, d.f1, yerr=d.f1_std, color=COL[n], marker=MRK[n], markersize=4.5, lw=2,
                    capsize=2.5, elinewidth=1, label=LAB[n])
    ax.set_xticks([0, 0.25, 0.5, 0.75]); ax.set_xlabel("Perturbation level p")
    ax.set_title(title, fontsize=9, color=INK, loc="left")
    ax.set_ylim(0.70, 0.85); style(ax)
    ax.legend(frameon=False, fontsize=7.5, loc="lower left", labelcolor=INK)
axes[0].set_ylabel("Macro-F1 (test set)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_f1_vs_p.png")); plt.close(fig)

# ---- Figure 2: restoration rate by rule group (p = 0.5)
rest = pd.read_csv(os.path.join(RES, "restoration.csv"))
rest = rest[rest.p == 0.5]
groups = [("vowel", "Vowel rules"), ("word", "Word-specific rules"), ("consonant", "Consonant rules"), ("all", "All changed tokens")]
norms = [("collapse", "Collapse-only", "#f47230"), ("dictionary", "Dictionary", "#00b894"), ("learned", "Learned", "#f2a600")]
fig, ax = plt.subplots(figsize=(7.2, 3.0), dpi=300)
w = 0.26
for j, (nk, nl, c) in enumerate(norms):
    for i, (gk, _) in enumerate(groups):
        v = rest[(rest.normalizer == nk) & (rest.rule_group == gk)].restored.iloc[0]
        x = i + (j - 1) * (w + 0.02)
        ax.bar(x, v, width=w, color=c, label=nl if i == 0 else None)
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
ax.set_xticks(range(len(groups))); ax.set_xticklabels([g[1] for g in groups])
ax.set_ylim(0, 1.0); ax.set_ylabel("Share of changed tokens restored")
style(ax); ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK, ncol=3)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_restoration.png")); plt.close(fig)
print("ok")
