"""Draft an optional personal-risk block for the pilot, built from Powell (2022).

Purpose: external validity. The 30 scoring items measure β on stated base rates and stated
evidence. This block asks whether the same β predicts how people revise beliefs about their
own future, the paradigm of Powell (2022) (life events, after Sharot et al., 2011). It is
not part of the 30 items and is not used to score β.

Event choice:
  - the six 2021 events proposed as anchors for the follow-up actuarial study
    (bayesian-optimism-cogsci22, items/clean_items.R), so the two studies share items;
  - plus the only four other Powell events that meet that
    study's item rules (base rate 5-95%, with a warning above 80%; low agency) and are not near-duplicates.
Events with high agency (income, marriage, weight, press) are left out: in Powell's data
people mostly keep their first answer on them, and they tell people apart worst.

Scoring. Each person's β is scored with the strategy-mixture model, as the 30 items are, with
the base rate a latent belief (scripts/personal_risk_mixture.py): the model is fitted to all of
Powell's data, then each person's α, β and three shortcut shares are estimated together (MAP),
with the other parameters held at the population values and normal priors from the between-person
spreads, as the planned scoring of the 30 items does. Least squares
(α fixed at 1, the paper's own form) is kept alongside for comparison.

Reliability is the mean Spearman-Brown split-half over random half-splits of the block's
events in Powell's data. Time per event comes from the survey's total duration.

Outputs: results/probability_updating/pilot_items/{personal_risk_block.csv, personal_risk_block.md}

Usage:
    uv run python scripts/design_personal_risk_block.py
"""

from __future__ import annotations

import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import personal_risk_mixture as pm  # noqa: E402
from src.probability_updating.data import COMBINED, extra_field, load_trials  # noqa: E402

OUT = REPO / "results" / "probability_updating" / "pilot_items"
ITEMS = REPO / "results" / "probability_updating" / "item_discrimination" / "items.csv"

# Powell (2022) event number -> (wording, true base rate %, valence). From the paper's README.
EVENTS = {
    1: ("be a victim of a car break-in", 76, "negative"), 2: ("die before the age of 80", 41, "negative"),
    3: ("suffer heart failure", 31, "negative"), 4: ("die before the age of 70", 18, "negative"),
    5: ("suffer a stroke", 17, "negative"), 6: ("be physically assaulted by a stranger", 26, "negative"),
    7: ("be diagnosed with any kind of cancer", 40, "negative"), 8: ("become divorced", 45, "negative"),
    9: ("have cataracts", 65, "negative"), 10: ("be diagnosed with skin cancer", 3, "negative"),
    11: ("become a homeowner", 82, "positive"), 12: ("live past 90 years old", 11, "positive"),
    13: ("maintain a healthy weight", 58, "positive"), 14: ("have an achievement recognized by the press", 3, "positive"),
    15: ("have the financial security to retire comfortably at 65", 22, "positive"),
    16: ("live past 100 years old", 1, "positive"), 17: ("be in a marriage that lasts at least 10 years", 61, "positive"),
    18: ("be earning more than $75k/yr within 5 years", 16, "positive"),
    19: ("be earning more than $100k/yr within 5 years", 9, "positive"),
    20: ("make it through all of next year without catching a cold", 23, "positive"),
}
ANCHORS = [2, 4, 5, 9, 12, 20]       # the follow-up study's proposed anchors (die <80, <70, stroke, cataracts, >90, no cold)
ADDED = [6, 1, 3, 7]                 # assault, car break-in, heart failure, any cancer
BLOCK = ANCHORS + ADDED
HIGH_AGENCY = [8, 11, 13, 14, 15, 17, 18, 19]   # outcomes people largely bring about themselves
OVERHEAD_MIN = 2.5                   # Powell survey minus the 20 events: consent, LOT-R, demographics (assumed)


def reason(j: int) -> str:
    if j in ANCHORS:
        return "anchor in the follow-up actuarial study"
    if j in ADDED:
        return "added: the other Powell events that meet the follow-up study's rules"
    rate = EVENTS[j][1]
    if rate < 5:
        return f"left out: base rate {rate}%, below the follow-up study's 5% minimum"
    if rate > 80:
        return f"left out: base rate {rate}%, above the follow-up study's 80% warning level (news nearly always one-sided)"
    if j in HIGH_AGENCY:
        return "left out: high agency (many people keep their first answer)"
    return "left out: reserve"


def event_table() -> pd.DataFrame:
    it = pd.read_csv(ITEMS)
    it = it[it["group"] == "powell2022/main"].copy()
    it["event"] = it["item"].str.extract(r"event(\d+)").astype(int)
    rows = []
    for j, (text, rate, val) in EVENTS.items():
        r = it.set_index("event").loc[j]
        rows.append({"event": j, "in_block": j in BLOCK, "anchor": j in ANCHORS, "wording": text, "base_rate": rate,
                     "valence": val, "people": int(r["people"]), "discrimination": r["discrimination"],
                     "repeat_rate": r["repeat_rate"], "mean_abs_llr": r["abs_llr"], "reason": reason(j)})
    return pd.DataFrame(rows)


def split_half(t: pd.DataFrame, events: list[int], free_alpha: bool, n: int, rng) -> float:
    """Mean Spearman-Brown split-half of per-person β over random half-splits of the events."""
    def betas(d):
        if not free_alpha:                       # α = 1: logit(post) - logit(prior) = β · LLR
            g = d.assign(xy=d.x1 * (d.y - d.x0), xx=d.x1 ** 2).groupby("subject_id")[["xy", "xx"]].sum()
            return (g.xy / g.xx).where(g.xx > 1e-6)
        g = d.assign(a=d.x0 ** 2, b=d.x0 * d.x1, c=d.x1 ** 2, u=d.x0 * d.y, v=d.x1 * d.y, k=1) \
             .groupby("subject_id")[list("abcuvk")].sum()
        det = g.a * g.c - g.b ** 2
        return ((g.a * g.v - g.b * g.u) / det).where((det > 1e-6) & (g.k >= 4))
    d = t[t.event.isin(events)]
    ev, vals = np.array(sorted(events)), []
    for _ in range(n):
        a = rng.permutation(ev)[: len(ev) // 2]
        j = pd.concat([betas(d[d.event.isin(a)]), betas(d[~d.event.isin(a)])], axis=1).dropna()
        rho = j.iloc[:, 0].rank().corr(j.iloc[:, 1].rank())
        r = 2 * np.sin(np.pi * rho / 6)          # Spearman to Pearson under normality
        vals.append(2 * r / (1 + r))
    return float(np.mean(vals))


def powell_trials() -> pd.DataFrame:
    t = load_trials(COMBINED, datasets=["powell2022"])
    t["event"] = t["trial"] + 1
    for k in ("true_base_rate", "reported_average_chance"):
        t[k] = extra_field(t, k).astype(float)
    eps = 0.01
    lg = lambda p: np.log(np.clip(p, eps, 1 - eps)) - np.log1p(-np.clip(p, eps, 1 - eps))
    t["x0"], t["x1"], t["y"] = lg(t["prior"]), t["log_lr"], lg(t["response"])
    return t


START = {"alpha": 0.99, "beta": 0.74, "sigma": 0.54, "rho_prior": 0.2, "rho_evidence": 0.1, "rho_half": 0.01,
         "epsilon": 0.05, "round10": 0.07, "round5": 0.49}
VARIANTS = {"urn": "`llo_strategy_mix` as for the urn items (evidence-only = expit(LLR), average-person answer taken as the belief)",
            "face": "adopt-the-rate shortcut, average-person answer taken as the belief",
            "latent": "**adopt-the-rate shortcut, base rate a latent belief (the block's score)**"}


def scoring_models(tr: "pm.Trials") -> tuple[pd.DataFrame, dict, dict]:
    """Population fits of the three variants; grid log-likelihoods and person spreads for face and latent."""
    rows, fits, grids = [], {}, {}
    for v in VARIANTS:
        starts = [START, {**START, "beta": 1.2, "sigma": 0.8}, {**START, "beta": 0.4, "rho_evidence": 0.02}]
        if v == "urn":
            starts = [{**x, "rho_evidence": 0.0} for x in starts]
        p, nll = pm.fit_population(tr, v, starts)
        fits[v] = p
        row = {"model": v, "nll": nll, "aic": 2 * nll + 2 * len(pm.POP), **p}
        if v != "urn":
            g = pm.grid_loglik(tr, p, v)
            h = pm.fit_spread(g.sums(list(EVENTS)), p)
            grids[v] = (g, h)
            row.update({"mu_alpha": h[0], "tau_alpha": np.exp(h[1]), "mu_beta": h[2], "tau_beta": np.exp(h[3])})
        rows.append(row)
    return pd.DataFrame(rows), fits, grids


def person_prior(tr: "pm.Trials", t: pd.DataFrame, fits: dict, grids: dict) -> dict:
    """Centres and spreads for each person's (α, β, three shares): α and β from the latent model's empirical Bayes,
    the shares at the population values with spreads from their ICCs (as the planned 30-item scoring)."""
    h = grids["latent"][1]
    sd = pm.share_spreads(tr, t)
    return {"alpha": (h[0], float(np.exp(h[1]))), "beta": (h[2], float(np.exp(h[3]))),
            **{k: (fits["latent"][k], sd[k]) for k in pm.SHARES}}


def reliability_table(ev: pd.DataFrame, t: pd.DataFrame, tr: "pm.Trials", fits: dict, grids: dict, prior: dict, pool
                      ) -> tuple[pd.DataFrame, tuple[float, float, float]]:
    rng = np.random.default_rng(0)
    sets = [("all 20 Powell events", list(EVENTS)), ("the 6 anchors", ANCHORS),
            ("anchors + assault, car break-in (8)", ANCHORS + ADDED[:2]), ("**proposed block (10)**", BLOCK),
            ("the 10 best-discriminating events (chosen on these data)", ev.nlargest(10, "discrimination")["event"].tolist()),
            ("the 8 high-agency events", HIGH_AGENCY)]
    rows = []
    for name, evs in sets:
        d = t[t.event.isin(evs)]
        rows.append({"events": name, "k": len(evs),
                     "split_half_mixture": pm.split_half_shares(tr, fits["latent"], "latent", prior, evs, 160, rng, pool),
                     "split_half_pop_shares": pm.split_half(*grids["latent"], evs, 200, rng),
                     "split_half_pop_shares_face": pm.split_half(*grids["face"], evs, 200, rng),
                     "split_half_lsq": split_half(t, evs, False, 300, rng),
                     "repeat_rate": float((np.abs(d.response - d.prior) < 1e-9).mean())})
        print(rows[-1], flush=True)
    rand = [pm.split_half_shares(tr, fits["latent"], "latent", prior, list(rng.choice(list(EVENTS), 10, replace=False)),
                                 8, rng, pool) for _ in range(40)]
    return pd.DataFrame(rows), (float(np.median(rand)), *np.percentile(rand, [10, 90]))


def repeat_correlations(t: pd.DataFrame, tr: "pm.Trials", fits: dict, grids: dict, prior: dict) -> dict[str, float]:
    """Correlation of each person's β (all 20 events) with their rate of keeping the first answer."""
    rep = t.assign(k=(np.abs(t.response - t.prior) < 1e-9)).groupby("subject_id")["k"].mean()
    b = pm.scores_shares(tr, fits["latent"], "latent", prior, list(EVENTS))
    out = {"shares": float(b.corr(rep.reindex(b.index), method="spearman"))}
    g, h = grids["latent"]
    out["pop_shares"] = float(pd.Series(pm.eap_beta(g.sums(list(EVENTS)), h), g.people).corr(rep.reindex(g.people),
                                                                                             method="spearman"))
    g = t.assign(xy=t.x1 * (t.y - t.x0), xx=t.x1 ** 2).groupby("subject_id")[["xy", "xx"]].sum()
    out["lsq"] = float((g.xy / g.xx).corr(rep.reindex(g.index), method="spearman"))
    # Least squares without the trials where the first answer was kept: what is left once that trait is removed.
    out["lsq_nonrepeat_block"] = split_half(t[np.abs(t.response - t.prior) > 1e-9], BLOCK, False, 300,
                                            np.random.default_rng(1))
    return out


def minutes_per_event() -> tuple[float, float, float]:
    """Seconds per event (median, 75th, 90th pct person) from the survey's total duration."""
    raw = REPO / "data" / "raw" / "powell2022" / "life-events-large-2021-12-14.csv"
    w = pd.read_csv(raw, dtype=str, usecols=["DistributionChannel", "Progress", "check_77", "Duration (in seconds)"])
    w = w[(w["DistributionChannel"] == "anonymous") & (w["Progress"] == "100")]
    w = w[pd.to_numeric(w["check_77"], errors="coerce") == 77]
    m = pd.to_numeric(w["Duration (in seconds)"]) / 60
    return tuple(float(60 * (m.quantile(q) - OVERHEAD_MIN) / 20) for q in (0.5, 0.75, 0.9))


def n_for_r(r: float, power: float = 0.8, alpha: float = 0.05) -> int:
    """People needed to detect a correlation r (Fisher z, two-sided)."""
    from scipy.stats import norm
    return math.ceil(((norm.ppf(1 - alpha / 2) + norm.ppf(power)) / math.atanh(r)) ** 2 + 3)


def write_markdown(ev: pd.DataFrame, rel: pd.DataFrame, rand, secs, fits: pd.DataFrame, reps: dict, path: Path) -> None:
    f2 = lambda x: "–" if pd.isna(x) else f"{x:.2f}"
    neg = lambda x: f"{x:.2f}".replace("-", "−")
    get = lambda key, col="split_half_mixture": rel.loc[rel["events"].str.contains(key, regex=False), col].iat[0]
    blk, blk_lsq, eight, all20 = get("proposed"), get("proposed", "split_half_lsq"), get("(8)"), get("all 20")
    fv = fits.set_index("model")
    lat, face, urn = fv.loc["latent"], fv.loc["face"], fv.loc["urn"]
    L = ["# Optional block: updating about one's own risk (draft)", "",
         "Ten life events in the format of Powell (2022), added after the 30 scoring items. The block asks whether β "
         "measured on stated base rates and stated evidence predicts how much people revise beliefs about their own "
         "future. It is not one of the 30 scoring items. Generated by `scripts/design_personal_risk_block.py` (scoring "
         "model in `scripts/personal_risk_mixture.py`); per-event data in `personal_risk_block.csv`.", "",
         "**Names.** The paper calls the evidence weight α and the good-news/bad-news difference β. Here β is the "
         "evidence weight throughout, as in the rest of this project.", "",
         "## Procedure (per event, as in Powell 2022)", "",
         "1. Your own chance of the event (typed, 0–100).",
         "2. The average person's chance (typed, 0–100). The order of 1 and 2 is counterbalanced across people. "
         "Powell did not record which order each person had; record it here.",
         "3. The true base rate is shown.",
         "4. Your own chance again (typed, 0–100).", "",
         "Present the events in a fresh random order per person and record that order. Powell's file has neither order, "
         "so the split-halves below use random event splits.", "",
         "## Scoring", "",
         "The block's β is scored with the strategy-mixture model, as the 30 items are, adapted to this task in two ways:", "",
         "- **The base rate is a latent belief.** The evidence is logit(true rate) − logit(what the person believes the "
         "average person's chance is). The average-person answer is a noisy reading of that belief, with the same noise "
         "as the other answers (evid-reasoning's decision of 2026-12-02). Across people the belief for an event is taken "
         "as normal, so given the answer it is shrunk toward the event's mean. This removes the pull toward zero that noise in "
         "the answer would give β. How the belief varies across people is a choice made here; evid-reasoning has not settled it.",
         "- **Evidence alone means adopting the true rate.** In the urn model the evidence-only shortcut answers "
         "expit(LLR). Here, ignoring one's own first answer and taking the evidence alone means answering the stated rate; "
         "about 13% of Powell's answers equal the rate when the first answer did not.", "",
         "The other parts are as for the 30 items: on each event a person repeats their first answer, adopts the rate, says "
         "50%, or integrates (log-odds of answer 4 = α · log-odds of answer 1 + β · evidence, with Gaussian noise), with lapses "
         "and the shared rounding stage. The model is fitted to all of Powell's data. Then, as in the planned scoring of the 30 "
         "items, each person's α, β and three shortcut shares are estimated together (posterior mode), with σ, lapses and "
         "rounding at the population values. The priors are normal: for α and β, the between-person means and spreads from "
         "an empirical-Bayes fit; for each share, the population value with spread √(ICC × rate × (1 − rate)) from how "
         "consistently people use that shortcut. "
         "Answer 1 is taken at face value, as the stated prior of the urn items is.", "",
         "Population fits to Powell's 3,720 answers (9 parameters each; lower AIC is better):", "",
         "| model | AIC | β | σ | repeat | adopt rate / evidence only | 50% | lapse |", "|---|---|---|---|---|---|---|---|"]
    for v, r in fv.iterrows():
        L.append(f"| {VARIANTS[v]} | {r.aic:,.0f} | {r.beta:.2f} | {r.sigma:.2f} | {r.rho_prior:.2f} | {r.rho_evidence:.2f} | "
                 f"{r.rho_half:.2f} | {r.epsilon:.3f} |")
    L += ["", f"The adopt-the-rate shortcut is the big improvement (AIC {urn.aic - face.aic:,.0f} lower). Treating the base rate "
          f"as latent improves the fit a little more (AIC {face.aic - lat.aic:.0f} lower) and raises β from {face.beta:.2f} to "
          f"{lat.beta:.2f}. Between people, β has mean {lat.mu_beta:.2f} and SD {lat.tau_beta:.2f}; α has SD {lat.tau_alpha:.2f}, "
          f"so it is nearly the same for everyone. Between-person SDs of the shares: repeat {lat.sd_rho_prior:.2f}, adopt the rate "
          f"{lat.sd_rho_evidence:.2f}, 50% {lat.sd_rho_half:.2f}.", "",
          "## Events", "",
          "Discrimination is each event's item-rest correlation in Powell's data. *Kept first answer* is the share of people "
          "whose answer 4 equals their answer 1. |LLR| is the mean size of the evidence, with the average-person answer taken as given.", "",
          "| # | event | base rate | valence | in block | discrimination | kept first answer | mean \\|LLR\\| | why |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in ev.sort_values(["in_block", "anchor", "discrimination"], ascending=[False, False, False]).itertuples():
        L.append(f"| {r.event} | {r.wording} | {r.base_rate}% | {r.valence} | {'yes' if r.in_block else ''} | "
                 f"{r.discrimination:.2f} | {100 * r.repeat_rate:.0f}% | {r.mean_abs_llr:.2f} | {r.reason} |")
    L += ["", "Discrimination rests on about 180 people per event (standard error about 0.07). Differences between "
          "single events are therefore rough, and the block is chosen on the rules and the anchors as much as on these numbers.", "",
          "## Reliability of β from the block", "",
          "From Powell's data: the mean Spearman-Brown split-half over random half-splits of the listed events (160 splits for the "
          "block's score, 200–300 for the others). *Mixture* is the block's score, with each person's shortcut shares estimated. "
          "*Shares fixed* holds them at the population values (an earlier draft's score); *answer as belief* also takes the "
          "average-person answer at face value. *Least squares* fits each person's β with α fixed at 1 and no shortcuts. "
          "*Kept first answer* is the share of trials where answer 4 equals answer 1.", "",
          "| events | k | mixture | shares fixed | shares fixed, answer as belief | least squares | kept first answer |",
          "|---|---|---|---|---|---|---|"]
    for r in rel.itertuples():
        L.append(f"| {r.events} | {r.k} | {f2(r.split_half_mixture)} | {f2(r.split_half_pop_shares)} | {f2(r.split_half_pop_shares_face)} | "
                 f"{f2(r.split_half_lsq)} | "
                 f"{100 * r.repeat_rate:.0f}% |")
    L += ["", f"Random sets of 10 of the 20 events (mixture score, 40 sets): median {rand[0]:.2f} (10th–90th percentile "
          f"{rand[1]:.2f}–{rand[2]:.2f}). The ten events that discriminate best were chosen on these same data, so their "
          "figure is optimistic.", "",
          f"**The mixture score is less reliable than least squares ({blk:.2f} against {blk_lsq:.2f} for the block), and that "
          "is expected.** Least squares counts keeping the first answer as β = 0, and how often a person keeps their first "
          "answer is itself a stable trait, so it lends least squares reliability that is not about weighing evidence. Across "
          f"people, β correlates {neg(reps['lsq'])} with the rate of keeping the first answer under least squares, "
          f"{neg(reps['pop_shares'])} with shares fixed and {neg(reps['shares'])} with each person's shares estimated (rank "
          "correlations, all 20 events). Estimating the shares per person takes out more of the repeat trait and costs a "
          "little reliability (table). Least squares "
          f"fitted only to the answers that differ from the first answer gives {reps['lsq_nonrepeat_block']:.2f} for the block, "
          "close to the mixture score: once keeping the first answer is set aside, this is about how reliably ten events "
          "measure the weight on evidence.", "",
          "Treating the base rate as latent barely changes the reliability (shares fixed, with and without); it matters for "
          "the level of β more than for the order of people.", "",
          "## Time", "",
          f"From the survey's total duration, minus about {OVERHEAD_MIN:g} minutes for consent, the optimism scale and "
          f"demographics (an assumption): about {secs[0]:.0f} s per event for the median person, {secs[1]:.0f} s at the 75th "
          f"percentile and {secs[2]:.0f} s at the 90th. Ten events add about {10 * secs[0] / 60:.0f} minutes for the median "
          f"person and {10 * secs[2] / 60:.0f} at the 90th percentile, plus about a minute of instructions.", "",
          "## What it can show: people needed", "",
          "The observed correlation between β from the 30 items and β from the block is the true correlation times "
          "√(reliability of the 30 items × reliability of the block). Below: people needed for 80% power (two-sided, .05), "
          f"with the block at {blk:.2f} (mixture score) and the 30 items at 0.90 (median study) or 0.62 (worst study, "
          "Xie & Hayes Expt 2).", "",
          "| true correlation | observed (median study) | people needed | observed (worst study) | people needed |",
          "|---|---|---|---|---|"]
    for rho in (0.3, 0.5, 0.7):
        a, b = rho * math.sqrt(0.90 * blk), rho * math.sqrt(0.62 * blk)
        L.append(f"| {rho:.1f} | {a:.2f} | {n_for_r(a)} | {b:.2f} | {n_for_r(b)} |")
    uu = 0.5 * 0.90
    L += ["", f"For comparison, the urn-to-domain correlation of β (both at 0.90) for a true correlation of 0.5 would be "
          f"observed at {uu:.2f} and need {n_for_r(uu)} people.", "",
          "The 30 items' reliabilities come from the strategy-mixture model's information, calibrated to each study's observed "
          "split-half reliability of least-squares-type (Huber) β. If least squares overstates reliability there as it does "
          "here, the 30 items' figures are optimistic too, and more people would be needed than shown.", "",
          "## Placement", "",
          "- **After the scoring items**, at the end of the last session, so the personal-risk questions cannot affect the β "
          "measure. If the two studies run as separate sessions, it goes at the end of whichever comes second.",
          "- **Instructions:** one practice event that is not scored (e.g. a neutral event outside the list), so people see "
          "that the base rate comes after their first two answers.", "",
          "## Open choices", "",
          "- **Base rates need re-sourcing.** These are the 2021 figures (from the Shah et al., 2016 item pool). For a new "
          "study each one needs a current, cited source, and the follow-up study's item bank has the fields for this. "
          "Participants are told these are true rates, so they must be accurate.",
          "- **Valence.** Eight of the ten events are negative, because the positive events that meet the rules are few. "
          "Good and bad news still both occur within negative events, depending on whether the true rate is below or above "
          "the person's guess. The follow-up study's new items include balanced positive ones, which could replace "
          "heart failure and any cancer once their rates are sourced.",
          "- **Overlap.** Die before 70 and die before 80 are nested, as are skin cancer and any cancer (skin cancer is "
          "out anyway). The two death items are kept because both are anchors; their answers will correlate for that reason.",
          "- **Sensitive content.** Death, cancer and assault are personal topics. Powell ran them on MTurk without "
          "problems, but the consent form should say so.",
          f"- **Length.** Under the mixture score, eight events (anchors plus assault and car break-in) give {eight:.2f} against "
          f"{blk:.2f} for ten, and all 20 Powell events give {all20:.2f}. More events would help more than they did under least "
          f"squares, at about {secs[0]:.0f} seconds each for the median person; new events from the follow-up study's bank "
          "that meet its rules are the natural source. Six (anchors only) are not enough to score a person."]
    path.write_text("\n".join(L) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = event_table()
    ev.round(4).to_csv(OUT / "personal_risk_block.csv", index=False)
    t = powell_trials()
    tr = pm.Trials(t)
    fits, pop, grids = scoring_models(tr)
    prior = person_prior(tr, t, pop, grids)
    for k in pm.SHARES:
        fits.loc[fits["model"] == "latent", f"sd_{k}"] = prior[k][1]
    fits.round(4).to_csv(OUT / "personal_risk_block_fits.csv", index=False)
    with ProcessPoolExecutor(8) as pool:
        rel, rand = reliability_table(ev, t, tr, pop, grids, prior, pool)
    reps = repeat_correlations(t, tr, pop, grids, prior)
    secs = minutes_per_event()
    write_markdown(ev, rel, rand, secs, fits, reps, OUT / "personal_risk_block.md")
    print(fits.round(3).to_string(index=False))
    print(rel.round(2).to_string(index=False))
    print("random 10: median %.2f (%.2f-%.2f)" % rand, "| repeat correlations:", {k: round(v, 2) for k, v in reps.items()},
          "| seconds per event:", [round(s) for s in secs])
    print(f"wrote {OUT / 'personal_risk_block.md'}")


if __name__ == "__main__":
    main()
