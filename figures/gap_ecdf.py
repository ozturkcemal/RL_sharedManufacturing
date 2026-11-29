"""
Figure for the INCOM 2027 paper: distribution of the relative gap between the
PPO policy (rule-based ordering: EDD/SPT order, learned split) and the CP optimum
on the 1,000 test instances, for F = 0.8 * sum T_j + 0.2 * Cmax^1.
Input: results/comparison_CP_vs_RL_with_times.xlsx. Run from the repository root:
    python3 figures/gap_ecdf.py
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix",
                     "font.size": 8, "svg.fonttype": "path"})

d = pd.read_excel(os.path.join(ROOT, "results", "comparison_CP_vs_RL_with_times.xlsx"), sheet_name="Comparison_Summary")
d = d.rename(columns={"CP_Cmax (Type 1)": "cpC", "RL_Cmax (Type 1)": "rlC",
                      "CP_Tardiness (Type 0)": "cpT", "RL_Tardiness (Type 0)": "rlT"})
F_cp = 0.8 * d.cpT + 0.2 * d.cpC
F_rl = 0.8 * d.rlT + 0.2 * d.rlC
gap = np.sort(((F_rl - F_cp) / F_cp * 100).values)
share = np.arange(1, len(gap) + 1) / len(gap) * 100
opt = (np.abs(gap) < 1e-9).mean() * 100

fig, ax = plt.subplots(figsize=(3.45, 1.9))
ax.step(np.concatenate([[0], gap]), np.concatenate([[0], share]), where="post", color="#d95f02", lw=1.6)
for x in (10, 20):
    s = (gap <= x + 1e-9).mean() * 100
    ax.plot([x], [s], "o", color="#d95f02", ms=3, zorder=5)
    ax.annotate(f"{s:.0f}% within {x}%", (x, s), xytext=(5, -10), textcoords="offset points", fontsize=7.5)
ax.annotate(f"{opt:.0f}% optimal", (0, opt), xytext=(5, -3), textcoords="offset points", fontsize=7.5, va="center")
ax.set_xlim(0, 70); ax.set_ylim(0, 101)
ax.set_xlabel(r"Relative gap to CP optimum, $(F^{\mathrm{RL}}-F^{\mathrm{CP}})/F^{\mathrm{CP}}$ (%)")
ax.set_ylabel("Instances within gap (%)")
ax.grid(color="0.88", lw=0.6); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout(pad=0.25)
out = os.path.join(ROOT, "figures", "gap_ecdf")
fig.savefig(f"{out}.svg")
print(f"saved {out}.svg | mean gap {gap.mean():.2f}% | optimal {opt:.1f}%")
