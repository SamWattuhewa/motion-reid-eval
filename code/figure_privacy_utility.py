"""Privacy-utility figure: one panel per dataset. No training; reads absolute_risk_full.csv and absolute_risk_main.csv.

x: activity macro-F1 loss against raw (points, five-seed mean); y: identification accuracy (window top-1, %).
Filled circles: every protection under the reference regime (A2-held). Open triangles: the naive regime's value
(A1-random) for protections where A1 is defined, joined to the reference value by a thin line (the vertical
distance is the risk misstatement). Dashed verticals: the 3- and 5-point utility margins (eligibility also needs
every seed within the margin, so a point left of a line is not automatically eligible). Dotted: chance.
Labels (with leader lines, at the reference point): the reference choice at each margin, and the naive choice
where it differs.
Usage: python code/figure_privacy_utility.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "results" / "confirm"
REF, NAIVE = "#257de0", "#f47230"          # validated categorical slots 1-2 (CVD-separated); shapes differ too
TEXTPOS = {("hapt", "P4_noise_0.5"): (0.3, 12), ("hapt", "P4_noise_1.0"): (5.6, 12),
           ("motionsense", "P4_noise_0.5"): (2.2, 66), ("motionsense", "P4_noise_1.0"): (5.8, 28),
           ("wisdm_watch", "P3_quantise_16"): (3.4, 80), ("wisdm_watch", "P4_noise_0.1"): (-0.6, 93)}
TITLES = {"hapt": "HAPT", "motionsense": "MotionSense", "wisdm_watch": "WISDM (watch)"}
SHORT = {"P4_noise_0.1": "noise 0.1", "P4_noise_0.5": "noise 0.5", "P4_noise_1.0": "noise 1.0",
         "P3_quantise_16": "quantise 16", "P3_quantise_4": "quantise 4"}


def main():
    full = pd.read_csv(ROOT / "absolute_risk_full.csv")
    main_t = pd.read_csv(ROOT / "absolute_risk_main.csv")
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, ds in zip(axes, TITLES):
        f = full[full.dataset == ds]
        ref = f[(f.regime == "A2-held") & (f.condition != "P0_raw")].set_index("condition")
        nai = f[(f.regime == "A1-random") & (f.condition != "P0_raw")].set_index("condition")
        raw = f[(f.regime == "A2-held") & (f.condition == "P0_raw")].iloc[0]
        for c in nai.index:
            ax.plot([ref.loc[c, "activity_f1_loss"]] * 2, [ref.loc[c, "top1"], nai.loc[c, "top1"]],
                    color="#bbbbbb", lw=0.8, zorder=1)
        ax.scatter(ref.activity_f1_loss, ref.top1, s=22, color=REF, edgecolor="white", linewidth=1, zorder=3,
                   label="Reference regime (A2-held)")
        ax.scatter(nai.activity_f1_loss, nai.top1, s=26, marker="^", facecolor="white", edgecolor=NAIVE,
                   linewidth=1.3, zorder=3, label="Naive regime (A1-random)")
        ax.scatter([0], [raw.top1], s=40, marker="*", color="#333333", zorder=4, label="Raw data (reference)")
        for m in (3, 5):
            ax.axvline(m, color="#888888", lw=0.8, ls="--", zorder=0)
            ax.text(m, 101, f"{m} pt", ha="center", va="bottom", fontsize=7, color="#555555")
        ax.axhline(raw.chance_top1, color="#888888", lw=0.8, ls=":", zorder=0)
        ax.text(0.02, raw.chance_top1 + 1.5, "chance", transform=ax.get_yaxis_transform(),
                ha="left", fontsize=7, color="#555555")
        sel = main_t[main_t.dataset == ds]
        ref_choices = sorted(set(sel[sel.regime == "A2-held"].choice))
        naive_only = sorted(set(sel[sel.regime == "A1-random"].choice) - set(ref_choices))
        for c in ref_choices:                     # reference choices, labelled at the reference point
            ax.annotate(SHORT.get(c, c), (ref.loc[c, "activity_f1_loss"], ref.loc[c, "top1"]),
                        xytext=TEXTPOS[(ds, c)], fontsize=7, color="#1f2933",
                        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3))
        for c in naive_only:                      # a naive choice that differs, labelled at its reference point
            ax.annotate(SHORT.get(c, c) + " (naive)", (ref.loc[c, "activity_f1_loss"], ref.loc[c, "top1"]),
                        xytext=TEXTPOS[(ds, c)], fontsize=7, color="#1f2933",
                        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=1, shrinkB=3))
        ax.set_xlim(min(-1.0, f.activity_f1_loss.min() - 0.7), 12)
        ax.set_ylim(0, 105)
        ax.set_title(TITLES[ds], fontsize=9)
        ax.set_xlabel("Activity F1 loss vs raw (points)")
        hidden = (ref.activity_f1_loss > 12).sum()
        if hidden:
            ax.text(0.98, 0.07, f"{hidden} with loss > 12 not shown", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=6, color="#555555")
    axes[0].set_ylabel("Identification accuracy (top-1, %)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"privacy_utility.{ext}", dpi=300, bbox_inches="tight")
    print("wrote privacy_utility.pdf/.png")


if __name__ == "__main__":
    main()
