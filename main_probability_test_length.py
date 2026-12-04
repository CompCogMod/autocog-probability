"""How many items does the β test need, and how long will the study take?

Two questions for the planned individual-conservatism study (pilot list in
scripts/design_pilot_items.py):

1. Reliability of each person's β as a function of test length, 10–40 scoring
   items. Two item mixes are lengthened or shortened in proportion:
   - the pilot mix (12 items at 97%, 12 at 90%, 6 at 75%), and
   - its 12 items at 97% alone, the robust choice from main_probability_beta_test.py.
   Prediction is as in main_probability_beta_test.py: Fisher information under
   llo_strategy_mix with each study's fitted parameters and between-person
   spreads, calibrated to that study's observed split-half reliability. Two
   versions:
   - shortcuts estimated (the main result): each person's three shortcut shares
     (repeat-the-prior, evidence-only, 50%) are unknowns estimated alongside α
     and β, as in the planned per-person strategy-mixture scoring. Their
     between-person spreads come from the shortcuts-as-traits analysis
     (main_probability_reliability.py): sd = sqrt(ICC × rate × (1 − rate)).
     Without this, a 97%-only test is flattered: there the evidence-only answer
     sits close to Bayes, so evidence-only use and a high β are hard to tell apart.
   - shortcuts known (as in main_probability_beta_test.py): only α and β are
     estimated; the shares are held at the study's values. An upper bound.
   For comparison, the observed split-half reliability of β in the existing
   studies, projected to n trials by Spearman-Brown (their own items).

2. Time per item, from the studies whose response time covers the whole problem
   page (reading and answering): Augenblick et al. (2025) and Enke & Graeber
   (2023). Studies that time only the response (Hill, Dickinson, Xie & Hayes) are
   shown as a floor. Session length = items × time per item + fixed overhead.

Outputs (results/probability_updating/test_length/):
  reliability_by_length.csv   per shortcut assumption, study, mix and length: model and calibrated reliability
  shortcut_reliability.csv    per study and mix, 20 and 30 items: model reliability of each estimated parameter
  observed_by_length.csv      per study and length: Spearman-Brown projection of observed split-half
  item_time.csv               per study: per-person mean seconds per item and quantiles
  duration.csv                projected session minutes by test length
  reliability_by_length.{png,svg}
  summary.md

  uv run python main_probability_test_length.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

import main_probability_beta_test as bt  # noqa: E402
import main_probability_reliability as mr  # noqa: E402
from design_pilot_items import parameters  # noqa: E402
from figure_style import GRAY, INK, NEUTRAL_HARMONY, save_figure, style_axes  # noqa: E402
from main_probability_item_info import stimulus  # noqa: E402
from src.probability_updating.data import COMBINED, load_trials  # noqa: E402

OUT = REPO / "results" / "probability_updating" / "test_length"
REL = REPO / "results" / "probability_updating" / "reliability" / "reliability.csv"
SHORTCUTS = REPO / "results" / "probability_updating" / "reliability" / "shortcuts.csv"
LENGTHS = np.arange(10, 41)
PILOT_LENGTH = 30

# Response time covers the whole problem page (reading + answering).
PAGE_TIMED = ["enke_graeber2023/A_beliefs", "augenblick2025/1a", "augenblick2025/1b"]
# Response time covers only the answer (the problem was already on screen).
RESPONSE_TIMED = ["hill2017/exp1", "dickinson2025/study2", "xie_hayes2022/expt2"]
TRIAL_CAP_SEC = 300  # longer trials count as 5 min (away from the screen)
ANCHOR = "enke_graeber2023/A_beliefs"  # one-shot stated base rate + signal: closest to the pilot items

# Fixed parts of one session, in minutes (assumptions, not data).
OVERHEAD = {"consent and instructions": 2.0, "2 practice items": 1.0, "2 check items": 0.75,
            "debrief and demographics": 2.0}

MIXES = {"pilot mix (97/90/75%)": None, "97% items only": 0.97}
COLORS = {"pilot mix (97/90/75%)": NEUTRAL_HARMONY["slate"], "97% items only": NEUTRAL_HARMONY["terracotta"]}


# Parameters estimated per person under each assumption; β must stay second.
ESTIMATED = {"estimated": ["alpha", "beta", "rho_prior", "rho_evidence", "rho_half"],
             "known": ["alpha", "beta"]}
SHORTCUT_NAMES = {"rho_prior": "repeat", "rho_evidence": "evidence", "rho_half": "half"}
MIN_SD = 0.01


def shortcut_spreads(pops: list[dict]) -> None:
    """Add each study's between-person sd of the three shortcut shares to its population dict.

    A person's share is the probability of a 0/1 shortcut indicator, so its between-person variance is
    ICC × rate × (1 − rate). Studies without an estimate get the median over studies.
    """
    sc = pd.read_csv(SHORTCUTS)
    sc = sc[~sc["group"].isin(mr.FLAGGED)]
    sc["sd"] = np.sqrt(sc["icc"].clip(lower=0) * sc["rate"] * (1 - sc["rate"]))
    sd = sc.pivot(index="group", columns="shortcut", values="sd")
    for pop in pops:
        for par, name in SHORTCUT_NAMES.items():
            v = sd.at[pop["group"], name] if pop["group"] in sd.index else np.nan
            pop[f"tau_{par}"] = max(float(v if np.isfinite(v) else sd[name].median()), MIN_SD)


def info_tensor(pops: list[dict], stim: dict, names: list[str]) -> np.ndarray:
    """(studies, person types, items, k, k) Fisher information for `names`; other parameters known."""
    th = bt.theory()
    out = []
    for pop in pops:
        rep = bt.ReportModel(step=pop["step"], rounding=True)
        per = []
        for params in bt.person_types(pop):
            all_names, info = bt.item_fisher(th, params, stim, rep)
            idx = [all_names.index(n) for n in names]
            per.append(info[:, idx][:, :, idx])
        out.append(np.stack(per))
    return np.stack(out)


def reliability_of(info: np.ndarray, counts: np.ndarray, pops: list[dict], names: list[str]) -> np.ndarray:
    """(studies,) mean over person types of 1 − posterior var(β) / τ_β², every parameter in `names` unknown."""
    rel = np.zeros(len(pops))
    for s, pop in enumerate(pops):
        prior = np.diag([1 / pop[f"tau_{n}"] ** 2 for n in names])
        tot = np.einsum("i,piab->pab", counts.astype(float), info[s]) + prior[None]
        post = np.linalg.inv(tot)[:, 1, 1]
        rel[s] = float(np.mean(1 - post / pop["tau_beta"] ** 2))
    return rel


def calibration(pops: list[dict], trials: pd.DataFrame, names: list[str]) -> dict[str, float]:
    """As bt.calibration, but with `names` estimated: k = observed error variance / model error variance."""
    rel = pd.read_csv(REL)
    rel = rel[rel["param"] == "beta"].set_index("group")
    k = {}
    for pop in pops:
        d = trials[trials["group"] == pop["group"]]
        if d.empty or pop["group"] not in rel.index:
            continue
        sh = rel.at[pop["group"], "split_half"]
        if not np.isfinite(sh) or sh <= 0:
            continue
        key = pd.DataFrame({"prior": d["prior"].clip(0.005, 0.995).round(3), "log_lr": d["log_lr"].round(3)})
        u = key.value_counts(normalize=True).reset_index()
        info = info_tensor([pop], stimulus(u["prior"].to_numpy(), u["log_lr"].to_numpy()), names)
        counts = u["proportion"].to_numpy() * rel.at[pop["group"], "trials_per_person"]
        rf = float(reliability_of(info, counts, [pop], names)[0])
        k[pop["group"]] = ((1 - sh) / sh) / ((1 - rf) / rf)
    med = float(np.median(list(k.values())))
    return {pop["group"]: k.get(pop["group"], med) for pop in pops}


def shortcut_reliability(pops: list[dict]) -> pd.DataFrame:
    """Model-based (uncalibrated) reliability of every estimated parameter, and the posterior correlation of
    β with the evidence-only share, per study, mix and length (20 and 30 items)."""
    names = ESTIMATED["estimated"]
    items = parameters()
    score = items[items["role"] == "score"].reset_index(drop=True)
    info = info_tensor(pops, stimulus(score["prior"].to_numpy(), score["log_lr"].to_numpy()), names)
    ev = names.index("rho_evidence")
    rows = []
    for mix, acc in MIXES.items():
        mask = np.ones(len(score), bool) if acc is None else (score["accuracy"] == acc).to_numpy()
        for n in (20, 30):
            counts = mask * (n / mask.sum())
            for s, pop in enumerate(pops):
                prior = np.diag([1 / pop[f"tau_{x}"] ** 2 for x in names])
                post = np.linalg.inv(np.einsum("i,piab->pab", counts, info[s]) + prior[None])
                row = {"mix": mix, "items": n, "group": pop["group"],
                       "corr_beta_rho_evidence": float(np.mean(post[:, 1, ev] / np.sqrt(post[:, 1, 1] * post[:, ev, ev])))}
                for j, x in enumerate(names):
                    row[f"rel_{x}"] = float(np.mean(1 - post[:, j, j] * prior[j, j]))
                rows.append(row)
    return pd.DataFrame(rows)


def predicted(pops: list[dict], trials: pd.DataFrame) -> pd.DataFrame:
    items = parameters()
    score = items[items["role"] == "score"].reset_index(drop=True)
    stim = stimulus(score["prior"].to_numpy(), score["log_lr"].to_numpy())
    rows = []
    for shortcuts, names in ESTIMATED.items():
        k = calibration(pops, trials, names)
        info = info_tensor(pops, stim, names)
        for mix, acc in MIXES.items():
            mask = np.ones(len(score), bool) if acc is None else (score["accuracy"] == acc).to_numpy()
            for n in LENGTHS:
                counts = mask * (n / mask.sum())  # the same mix, lengthened or shortened in proportion
                rel = reliability_of(info, counts, pops, names)
                for pop, r in zip(pops, rel):
                    rows.append({"shortcuts": shortcuts, "mix": mix, "items": int(n), "group": pop["group"],
                                 "k": k[pop["group"]], "model": float(r),
                                 "calibrated": bt.calibrated(float(r), k[pop["group"]])})
    return pd.DataFrame(rows)


def observed() -> pd.DataFrame:
    rel = pd.read_csv(REL)
    rel = rel[(rel["param"] == "beta") & ~rel["group"].isin(mr.FLAGGED) & rel["split_half"].notna()]
    rows = []
    for r in rel.itertuples():
        s = float(np.clip(r.split_half, 1e-3, 0.999))
        for n in LENGTHS:
            m = n / r.trials_per_person
            rows.append({"group": r.group, "items": int(n), "trials_in_study": r.trials_per_person,
                         "split_half_projected": m * s / (1 + (m - 1) * s)})
    return pd.DataFrame(rows)


def item_time(trials: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for g in PAGE_TIMED + RESPONSE_TIMED:
        d = trials[(trials["group"] == g) & trials["rt_sec"].notna() & (trials["rt_sec"] > 0)].copy()
        d["sec"] = d["rt_sec"].clip(upper=TRIAL_CAP_SEC)
        d["pos"] = d.groupby("subject_id")["trial"].rank(method="first")
        pp = d.groupby("subject_id")["sec"].mean()
        early = d[d["pos"] <= 3].groupby("subject_id")["sec"].mean()
        late = d[d["pos"] > 3].groupby("subject_id")["sec"].mean()
        rows.append({"group": g, "timer": "whole page" if g in PAGE_TIMED else "response only",
                     "people": len(pp), "trials_per_person": len(d) / len(pp),
                     "sec_median": pp.median(), "sec_q75": pp.quantile(0.75), "sec_q90": pp.quantile(0.9),
                     "first3_median_person": early.median(), "later_median_person": late.median()})
    return pd.DataFrame(rows)


def duration(times: pd.DataFrame) -> pd.DataFrame:
    over = sum(OVERHEAD.values())
    rows = []
    for r in times[times["timer"] == "whole page"].itertuples():
        for n in (10, 15, 20, 25, 30, 40):
            rows.append({"group": r.group, "items": n,
                         **{f"minutes_{q}": over + n * getattr(r, f"sec_{q}") / 60 for q in ("median", "q75", "q90")}})
    return pd.DataFrame(rows)


def smallest(summ: pd.DataFrame, col: str, target: float) -> str:
    ok = summ.loc[summ[col] >= target, "items"]
    return str(int(ok.min())) if len(ok) else ">40"


def plot(pred: pd.DataFrame, obs: pd.DataFrame, sec_per_item: float, path: Path) -> None:
    over = sum(OVERHEAD.values())
    pred = pred[pred["shortcuts"] == "estimated"]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for y in (0.8, 0.9):
        ax.axhline(y, color=GRAY, lw=0.6, zorder=0)
    for mix, color in reversed(list(COLORS.items())):
        s = pred[pred["mix"] == mix].groupby("items")["calibrated"]
        med, worst = s.median(), s.min()
        ax.plot(med.index, med.values, color=color, lw=2, zorder=3, label=f"{mix}: median study")
        ax.plot(worst.index, worst.values, color=color, lw=1.5, ls="--", zorder=2, label=f"{mix}: worst study")
    o = obs.groupby("items")["split_half_projected"].median()
    ax.plot(o.index, o.values, color=GRAY, lw=2, ls=":", zorder=1, label="existing studies' own items (observed, median)")
    leg = ax.legend(loc="lower right", fontsize=10, frameon=True, framealpha=1, edgecolor="white")
    leg.set_zorder(5)
    ax.axvline(PILOT_LENGTH, color=GRAY, lw=0.6, ls="-", zorder=0)
    ax.text(PILOT_LENGTH + 0.3, 0.97, "pilot list", color=INK, fontsize=10)
    ticks = [10, 15, 20, 25, 30, 35, 40]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{n}\n≈{over + n * sec_per_item / 60:.0f} min" for n in ticks])
    ax.set_xlim(9, 40)
    ax.set_ylim(0.3, 1.0)
    style_axes(ax, xlabel="scoring items (minutes for one study, median person)", ylabel="reliability of β")
    fig.tight_layout()
    save_figure(fig, path)
    plt.close(fig)


def write_summary(pred_all, obs, times, dur, srel, path: Path) -> None:
    over = sum(OVERHEAD.values())
    pred = pred_all[pred_all["shortcuts"] == "estimated"]
    known = pred_all[pred_all["shortcuts"] == "known"].set_index(["mix", "items", "group"])["calibrated"]
    shift = (pred.set_index(["mix", "items", "group"])["calibrated"] - known).abs().max()
    anchor = times.set_index("group").loc[ANCHOR]
    at30 = pred[pred["items"] == PILOT_LENGTH]
    worst_study = ", ".join(sorted({d.loc[d["calibrated"].idxmin(), "group"] for _, d in at30.groupby("mix")}))
    L = ["# How many items, and how long?", "",
         "Reliability of each person's β by test length, and time per item from studies that recorded response times. "
         "Produced by `main_probability_test_length.py`. Tappin et al. (2020) is left out (memory confound).", "",
         "## Reliability by number of scoring items", "",
         f"Predicted under each of the {pred['group'].nunique()} study populations (fitted `llo_strategy_mix`, calibrated to each study's "
         "observed split-half reliability, as in `main_probability_beta_test.py`). Each person's α, β and three shortcut "
         "shares (repeat-the-prior, evidence-only, 50%) are all estimated, as in the planned scoring; the shares' "
         "between-person spreads come from the shortcuts-as-traits analysis. Holding the shares at the study's values "
         "instead (as `main_probability_beta_test.py` does) changes no calibrated value by more than "
         f"{shift:.2f}. Each mix keeps its proportions as "
         "it is shortened or lengthened. *Observed* is the existing studies' split-half reliability of β on their own "
         f"items, projected by Spearman-Brown (median of {obs['group'].nunique()} studies). The worst study is "
         f"{worst_study} for both mixes.", ""]
    L.append("| items | pilot mix: median | pilot mix: worst | 97% only: median | 97% only: worst | observed: median |")
    L.append("|---|---|---|---|---|---|")
    piv = pred.groupby(["mix", "items"])["calibrated"].agg(["median", "min"]).unstack(0)
    om = obs.groupby("items")["split_half_projected"].median()
    for n in (10, 12, 15, 18, 20, 25, 30, 35, 40):
        a, b = list(MIXES)
        L.append(f"| {n} | {piv[('median', a)][n]:.2f} | {piv[('min', a)][n]:.2f} | {piv[('median', b)][n]:.2f} | "
                 f"{piv[('min', b)][n]:.2f} | {om[n]:.2f} |")
    L += ["", "Fewest items to reach a target:", "",
          "| target | pilot mix | 97% only | observed (existing items) |", "|---|---|---|---|"]
    for col, label, t in (("median", "median study ≥ 0.80", 0.8), ("median", "median study ≥ 0.85", 0.85),
                          ("median", "median study ≥ 0.90", 0.9), ("min", "worst study ≥ 0.70", 0.7)):
        cells = []
        for mix in MIXES:
            s = pred[pred["mix"] == mix].groupby("items")["calibrated"].agg(col).reset_index()
            cells.append(smallest(s, "calibrated", t))
        if col == "median":
            ob = smallest(om.reset_index(), "split_half_projected", t)
        else:
            ob = smallest(obs.groupby("items")["split_half_projected"].min().reset_index(), "split_half_projected", t)
        L.append(f"| {label} | {cells[0]} | {cells[1]} | {ob} |")
    L += ["", "Per-study values: `reliability_by_length.csv`, `observed_by_length.csv`. "
          "Figure: `reliability_by_length.png`.", "",
          "## Telling evidence-only answers from a high β", "",
          "On most 97% items the evidence-only answer (the source's accuracy) is close to the Bayesian answer, so on "
          "average the two look alike. The model still separates them because a shortcut answer is an exact value "
          "while an integrated answer is spread out by noise. Model-based (uncalibrated) reliability of each estimated "
          "parameter, median and worst study, and the posterior correlation between a person's β and evidence-only share "
          "(median study, largest in absolute value):", "",
          "| mix | items | β | α | repeat-the-prior | evidence-only | 50% | corr(β, evidence-only) |",
          "|---|---|---|---|---|---|---|---|"]
    for (mix, n), d in srel.groupby(["mix", "items"], sort=False):
        cells = [f"{d[f'rel_{x}'].median():.2f} ({d[f'rel_{x}'].min():.2f})"
                 for x in ("beta", "alpha", "rho_prior", "rho_evidence", "rho_half")]
        c = d["corr_beta_rho_evidence"]
        L.append(f"| {mix} | {n} | " + " | ".join(cells) + f" | {c.median():.2f} ({c.abs().max():.2f}) |")
    L += ["", "This rests on the model's assumption that evidence-only answers are exact. If people who neglect the "
          "base rate give approximately the source's accuracy (say 95 for a 97% source), those answers look like "
          "integration with a high β, and on 97% items only S01 and S12 (strong evidence against an extreme prior) "
          "would separate them.", "",
          "## Time per item", "",
          f"Per-person mean seconds per item (trials capped at {TRIAL_CAP_SEC} s). *Whole page* timers include "
          "reading the problem; *response only* timers start after the problem is shown, so they are a floor.", "",
          "| study | timer | people | trials each | median person (s) | 75th pct (s) | 90th pct (s) | "
          "first 3 trials, median person (s) | later trials, median person (s) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in times.itertuples():
        L.append(f"| {r.group} | {r.timer} | {r.people} | {r.trials_per_person:.0f} | {r.sec_median:.0f} | "
                 f"{r.sec_q75:.0f} | {r.sec_q90:.0f} | {r.first3_median_person:.0f} | {r.later_median_person:.0f} |")
    L += ["", "## Projected session length", "",
          f"Minutes = fixed overhead ({over:g} min: " + ", ".join(f"{k} {v:g}" for k, v in OVERHEAD.items()) +
          ") + items × seconds per item. The overhead is an assumption, not data.", "",
          "| based on | items | median person | 75th pct | 90th pct |", "|---|---|---|---|---|"]
    for r in dur.itertuples():
        L.append(f"| {r.group} | {r.items} | {r.minutes_median:.0f} | {r.minutes_q75:.0f} | {r.minutes_q90:.0f} |")
    both = times.set_index("group").loc[ANCHOR]
    L += ["", "Both studies in one session (2 × 30 scoring items, 2 × 2 checks, practice once), "
          f"based on {ANCHOR}: median person {over + 0.75 + 60 * both.sec_median / 60:.0f} min, "
          f"75th pct {over + 0.75 + 60 * both.sec_q75 / 60:.0f}, 90th pct {over + 0.75 + 60 * both.sec_q90 / 60:.0f}."]
    L += ["", f"The anchor is {ANCHOR} (median {anchor.sec_median:.0f} s per item): like the pilot items, each trial "
          "states a base rate and one piece of evidence and asks for a probability. Augenblick's trials take longer "
          "(card or ball draws, more to read) and are an upper bound.", ""]
    path.write_text("\n".join(L))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pops = bt.populations(None)
    shortcut_spreads(pops)
    trials = load_trials(COMBINED)
    pred = predicted(pops, trials)
    obs = observed()
    times = item_time(trials)
    dur = duration(times)
    pred.to_csv(OUT / "reliability_by_length.csv", index=False)
    obs.to_csv(OUT / "observed_by_length.csv", index=False)
    times.to_csv(OUT / "item_time.csv", index=False)
    dur.to_csv(OUT / "duration.csv", index=False)
    sec = float(times.set_index("group").at[ANCHOR, "sec_median"])
    plot(pred, obs, sec, OUT / "reliability_by_length")
    srel = shortcut_reliability(pops)
    srel.to_csv(OUT / "shortcut_reliability.csv", index=False)
    write_summary(pred, obs, times, dur, srel, OUT / "summary.md")
    print((OUT / "summary.md").read_text())


if __name__ == "__main__":
    main()
