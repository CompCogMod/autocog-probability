"""Figures for the M1-M6 recovery simulation (`recover_conservatism_models.py`).

1. `model_choice.{png,svg}`: which model AIC picks for data from each model, with the matching noise family, pooled over
   noise types and levels (whole-percent noise types; heaped answers in their own panel). One matrix per way the fit treats the ends of the scale: clipped (first run) and, once
   `recovery.csv` exists, censored. A third panel shows the check on the ends of the scale.
2. `parameter_recovery.{png,svg}`: per-person r² for k, λ and β by noise level and type (matching noise family),
   from the censored run if it exists, otherwise the clipped one.

Run:  uv run python scripts/plot_model_recovery.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import recover_conservatism_models as rc  # noqa: E402
from scripts.figure_style import FONTSIZE, GRAY, INK, NEUTRAL_HARMONY as NH, save_figure, style_axes  # noqa: E402

GENS = list(rc.PLAN_MODELS)
LABEL = [rc.SHORT[g] for g in GENS]
SEQ = LinearSegmentedColormap.from_list("slate", ["#ffffff", NH["slate"]])
NOISE_COLOR = dict(zip(rc.NOISE_TYPES, (NH["slate"], NH["terracotta"], NH["sage"], NH["sandy"])))
NOISE_MARK = dict(zip(rc.NOISE_TYPES, ("o", "s", "^", "D")))
GEN_COLOR = dict(zip(rc.PLUS_LAMBDA, (NH["slate"], NH["terracotta"], NH["sage"])))
SHORT_VARIANT = {"whole percent, clipped to [0.5%, 99.5%]": "whole %, clipped\n(first run)",
                 "not rounded (clipped to [10⁻⁶, 1 − 10⁻⁶])": "not rounded",
                 "whole percent, items at 5% and 95% priors dropped": "whole %, 5% and 95%\npriors dropped",
                 f"whole percent, reports within {rc.EDGE} points of 0 or 100 censored": "whole %, ends censored\n(rerun)"}


HEAPED = "Beta, rounded, 3% random"


def choice_matrix(res, heaped=False):
    """Share of datasets from each generating model (rows) in which AIC picks each model (columns), matched fits.

    Whole-percent noise types (Beta, logit-normal, rising logit-normal), or the heaped type alone."""
    _, best = rc.recovery_tables(res)
    best = best[best["matched"] & ((best["noise"] == HEAPED) == heaped)]
    m = pd.crosstab(best["generating"], best["fitted"], normalize="index")
    return m.reindex(index=GENS, columns=GENS, fill_value=0.0), best.groupby("generating").size().min()


def draw_matrix(ax, m, title):
    ax.imshow(m.to_numpy(), cmap=SEQ, vmin=0, vmax=1)
    for i in range(len(GENS)):
        for j in range(len(GENS)):
            v = m.iat[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=FONTSIZE - 3,
                        color="white" if v > 0.55 else INK, fontweight="bold" if i == j else "normal")
    ax.set_xticks(range(len(GENS)), LABEL)
    ax.set_yticks(range(len(GENS)), LABEL)
    for i in range(len(GENS)):   # outline the diagonal
        ax.add_patch(plt.Rectangle((i - 0.5, i - 0.5), 1, 1, fill=False, ec=NH["terracotta"], lw=1.5))
    style_axes(ax, xlabel="model AIC picks", ylabel="generating model", title=title)
    ax.spines[["left", "bottom"]].set_visible(False)
    ax.tick_params(length=0)


def draw_ends(ax, ends):
    variants = [v for v in rc.ENDS_VARIANTS if v in set(ends["variant"])]
    rng = np.random.default_rng(0)
    for gi, gen in enumerate(rc.PLUS_LAMBDA):
        for vi, v in enumerate(variants):
            d = ends.loc[(ends["variant"] == v) & (ends["generating"] == gen), "d_aic"].to_numpy()
            y = vi + (gi - 1) * 0.22 + rng.uniform(-0.05, 0.05, len(d))
            ax.scatter(d, y, s=40, color=GEN_COLOR[gen], edgecolor="white", linewidth=0.8, zorder=3,
                       label=rc.SHORT[gen] if vi == 0 else None)
    ax.set_xscale("symlog", linthresh=10)
    ax.axvspan(-4, 4, color=GRAY, alpha=0.15, lw=0)
    ax.axvline(0, color=GRAY, lw=1)
    ax.set_yticks(range(len(variants)), [SHORT_VARIANT[v] for v in variants])
    ax.invert_yaxis()
    ax.set_xticks([-200, -10, 0, 10], ["−200", "−10", "0", "10"])
    style_axes(ax, xlabel="AIC with λ − without\n(< 0: λ wins; gray: within ±4)",
               title="Ends of the scale: data without λ")
    ax.legend(title="generating", frameon=False, fontsize=FONTSIZE - 3, title_fontsize=FONTSIZE - 3, loc="lower left")


def fig_model_choice(runs, ends):
    panels = [(f"{name}: whole-percent answers", res, False) for name, res in runs.items()]
    panels.append((f"{list(runs)[-1]}: answers heaped\non 5 and 10 points, 3% random", list(runs.values())[-1], True))
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 13.5))
    axes = axes.ravel()
    for ax, (title, res, heaped) in zip(axes, panels):
        m, reps = choice_matrix(res, heaped)
        draw_matrix(ax, m, f"{title}\n({reps} datasets per row)")
    for ax in axes[len(panels):-1]:
        ax.set_visible(False)
    draw_ends(axes[-1], ends)
    fig.suptitle("Which model does AIC pick? 30-item §3.4 design, 200 people per dataset,\nfitted with the matching noise family",
                 fontsize=FONTSIZE + 1, y=1.01)
    fig.tight_layout()
    return fig


def fig_parameter_recovery(res, run_name):
    tr = res[(res["fitted"] == res["generating"]) & res["matched"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    x = np.arange(len(rc.LEVELS))
    for ax, n in zip(axes, ("alpha", "lam", "beta")):
        for t in rc.NOISE_TYPES:
            d = tr[tr["noise"] == t].groupby("level")[f"r2_{n}"].mean().reindex(rc.LEVELS)
            ax.plot(x, d.to_numpy(), color=NOISE_COLOR[t], marker=NOISE_MARK[t], ms=8, lw=2, label=t,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xticks(x, [f"{lv}\n(SD {rc.TARGET_SD[lv]})" for lv in rc.LEVELS])
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRAY, alpha=0.25, lw=0.8)
        style_axes(ax, xlabel="noise level", ylabel="per-person r²" if n == "alpha" else None,
                   title={"alpha": "k", "lam": "λ", "beta": "β"}[n])
    axes[0].legend(frameon=False, fontsize=FONTSIZE - 3, loc="lower left")
    fig.suptitle(f"How well each person's parameters are recovered ({run_name})\n"
                 "generating model fitted with the matching noise family; mean over the models that have the parameter",
                 fontsize=FONTSIZE, y=1.06)
    fig.tight_layout()
    return fig


def main():
    runs = {}
    if (rc.OUT / "recovery_clipped.csv").exists():
        runs["Ends clipped (first run)"] = pd.read_csv(rc.OUT / "recovery_clipped.csv")
    if (rc.OUT / "recovery.csv").exists():
        runs["Ends censored (rerun)"] = pd.read_csv(rc.OUT / "recovery.csv")
    for res in runs.values():
        if "ends" not in res:
            res["ends"] = "clipped"
    ends = pd.read_csv(rc.OUT / "ends_check.csv")
    out = []
    out += save_figure(fig_model_choice(runs, ends), rc.OUT / "model_choice")
    name = list(runs)[-1]
    out += save_figure(fig_parameter_recovery(runs[name], name.lower().replace(" (", ", ").rstrip(")")), rc.OUT / "parameter_recovery")
    for p in out:
        print("wrote", p)


if __name__ == "__main__":
    main()
