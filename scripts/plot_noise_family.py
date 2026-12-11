"""Figures for the held-out repeat test of response-noise families (`noise_family_repeats.py`).

1. `held_out_scores.{png,svg}`: each family's held-out log score relative to the best of the three named families,
   ±1 SE over people, one panel per study. Panel subtitles give how many of the three simulated families the test
   picked correctly in that study.
2. `exponent_recovery.{png,svg}`: the mean-variance exponent a fitted by the general family, to people's answers and
   to answers simulated from each named family (whose true a is 0, 1 or 2).

Run:  uv run --with matplotlib python scripts/plot_noise_family.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.figure_style import FONTSIZE, GRAY, INK, NEUTRAL_HARMONY as NH, save_figure, style_axes  # noqa: E402

OUT = ROOT / "results" / "probability_updating" / "noise_family"
# Studies where the simulation check separates the families first.
STUDIES = ["Enke & Graeber A", "Augenblick 1b", "Augenblick 1a", "Enke & Graeber B", "Xie & Hayes 3 (11-point slider)"]
SHORT_STUDY = {"Xie & Hayes 3 (11-point slider)": "Xie & Hayes 3 (slider)"}
FAMILIES = ["probnorm", "beta", "logitnorm", "general", "general+S"]
FAMILY_LABEL = {"probnorm": "normal on\nprobability (a = 0)", "beta": "Beta (a = 1)", "logitnorm": "logit-normal (a = 2)",
                "general": "general (a free)", "general+S": "general, spread\nrising with strength"}
NAMED_A = {"probnorm": 0.0, "beta": 1.0, "logitnorm": 2.0}
NAMED_COLOR = {"probnorm": NH["sage"], "beta": NH["sandy"], "logitnorm": NH["terracotta"]}
A_BOUNDS = (-1.0, 5.0)
TOP_LABEL = {"probnorm": "normal (0)", "beta": "Beta (1)", "logitnorm": "logit-normal (2)"}


def fig_scores(scores, check):
    fig, axes = plt.subplots(1, len(STUDIES), figsize=(17, 5.2), sharex=True, sharey=True)
    ypos = {f: len(FAMILIES) - 1 - i for i, f in enumerate(FAMILIES)}
    for ax, study in zip(axes, STUDIES):
        d = scores[scores["study"] == study].set_index("family")
        ax.axvline(0, color=GRAY, lw=1, zorder=0)
        for f in FAMILIES:
            r = d.loc[f]
            named = f in NAMED_A
            color = NH["slate"] if named else NH["terracotta"]
            best = named and r["best_named"] == f
            ax.errorbar(r["diff_vs_best_named"], ypos[f], xerr=r["diff_se"], fmt="o" if named else "s", ms=8,
                        color=color, mfc="white" if best else color, mew=2, elinewidth=2, capsize=0, zorder=3)
        c = check[check["study"] == study]
        right = int((c["generating"] == c["best_named"]).sum())
        people = int(d["people"].iloc[0])
        style_axes(ax)
        ax.set_title(SHORT_STUDY.get(study, study), fontsize=FONTSIZE, pad=24)
        ax.text(0.5, 1.02, f"{people} people · check {right}/3 right", transform=ax.transAxes, ha="center",
                va="bottom", fontsize=FONTSIZE - 4, color=GRAY)
        ax.grid(axis="x", color="#e6e6e6", lw=0.8, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_yticks([ypos[f] for f in FAMILIES], [FAMILY_LABEL[f] for f in FAMILIES])
    axes[0].set_ylim(-0.6, len(FAMILIES) - 0.4)
    axes[2].set_xlabel("held-out log score relative to the best named family (sum over answers, ±1 SE over people)",
                       fontsize=FONTSIZE - 1)
    fig.text(0.01, 0.005, "Open circle: best of the three named families (the zero line). Squares: families with "
             "extra noise parameters. Left of zero is worse. Check: how many of the three named families the test "
             "picks when it generated the answers.", fontsize=FONTSIZE - 5, color=GRAY)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def fig_exponent(params, check):
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ypos = {s: len(STUDIES) - 1 - i for i, s in enumerate(STUDIES)}
    ax.axvspan(A_BOUNDS[0] - 0.3, A_BOUNDS[0], color="#eeeeee", lw=0, zorder=0)
    ax.axvspan(A_BOUNDS[1], A_BOUNDS[1] + 0.3, color="#eeeeee", lw=0, zorder=0)
    for f, a in NAMED_A.items():
        ax.axvline(a, color=NAMED_COLOR[f], lw=2, ls="--", zorder=1)
        ax.text(a + {"probnorm": -0.06, "beta": 0.0, "logitnorm": 0.06}[f], len(STUDIES) - 0.35, TOP_LABEL[f],
                ha={"probnorm": "right", "beta": "center", "logitnorm": "left"}[f], va="bottom", fontsize=FONTSIZE - 3, color=INK)
    offsets = {"probnorm": -0.22, "beta": -0.11, "logitnorm": 0.0}
    for study in STUDIES:
        c = check[check["study"] == study].set_index("generating")
        for f, off in offsets.items():
            ax.plot(c.loc[f, "a"], ypos[study] + off, "o", ms=9, color=NAMED_COLOR[f], mec=NH["slate"], mew=1,
                    zorder=3, label=f"simulated from {FAMILY_LABEL[f].replace(chr(10), ' ')}" if study == STUDIES[0] else None)
        a = params.loc[(params["study"] == study) & (params["family"] == "general"), "a"].iloc[0]
        ax.plot(a, ypos[study] + 0.17, "D", ms=10, color=INK, zorder=4,
                label="people's answers" if study == STUDIES[0] else None)
    ax.set_yticks([ypos[s] for s in STUDIES], [SHORT_STUDY.get(s, s) for s in STUDIES])
    ax.set_ylim(-0.5, len(STUDIES) - 0.1)
    ax.set_xlim(A_BOUNDS[0] - 0.3, A_BOUNDS[1] + 0.3)
    ax.set_xticks(np.arange(-1, 6))
    style_axes(ax, xlabel="exponent a fitted by the general family  (variance ≈ [μ(1−μ)]$^a$)")
    fig.text(0.01, 0.005, "Dashed lines: the exponent each named family implies. Gray: outside the range a was "
             "allowed (−1 to 5); points on its edge hit the bound.", fontsize=FONTSIZE - 5, color=GRAY)
    ax.legend(frameon=False, fontsize=FONTSIZE - 4, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def main():
    scores = pd.read_csv(OUT / "scores.csv")
    params = pd.read_csv(OUT / "params.csv")
    check = pd.read_csv(OUT / "check.csv")
    out = save_figure(fig_scores(scores, check), OUT / "held_out_scores")
    out += save_figure(fig_exponent(params, check), OUT / "exponent_recovery")
    for p in out:
        print(f"wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
