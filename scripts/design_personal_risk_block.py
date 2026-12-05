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

Reliability is estimated from Powell's data alone (no model): the mean Spearman-Brown
split-half over random half-splits of the block's events, with each person's β fitted by
least squares (α fixed at 1, the paper's own form, and α free). Time per event comes from
the survey's total duration.

Outputs: results/probability_updating/pilot_items/{personal_risk_block.csv, personal_risk_block.md}

Usage:
    uv run python scripts/design_personal_risk_block.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.probability_updating.data import COMBINED, load_trials  # noqa: E402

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


def reliability_table(ev: pd.DataFrame) -> tuple[pd.DataFrame, tuple[float, float, float]]:
    t = load_trials(COMBINED, datasets=["powell2022"])
    t["event"] = t["trial"] + 1
    eps = 0.01
    lg = lambda p: np.log(np.clip(p, eps, 1 - eps)) - np.log1p(-np.clip(p, eps, 1 - eps))
    t["x0"], t["x1"], t["y"] = lg(t["prior"]), t["log_lr"], lg(t["response"])
    rng = np.random.default_rng(0)
    sets = [("all 20 Powell events", list(EVENTS)), ("the 6 anchors", ANCHORS),
            ("anchors + assault, car break-in (8)", ANCHORS + ADDED[:2]), ("**proposed block (10)**", BLOCK),
            ("the 10 best-discriminating events (chosen on these data)", ev.nlargest(10, "discrimination")["event"].tolist()),
            ("the 8 high-agency events", HIGH_AGENCY)]
    rows = []
    for name, ev in sets:
        d = t[t.event.isin(ev)]
        rows.append({"events": name, "k": len(ev),
                     "split_half_alpha1": split_half(t, ev, False, 300, rng),
                     "split_half_alpha_free": split_half(t, ev, True, 300, rng) if len(ev) >= 8 else np.nan,
                     "repeat_rate": float((np.abs(d.response - d.prior) < 1e-9).mean())})
    rand = [split_half(t, list(rng.choice(list(EVENTS), 10, replace=False)), False, 60, rng) for _ in range(200)]
    return pd.DataFrame(rows), (float(np.median(rand)), *np.percentile(rand, [10, 90]))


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


def write_markdown(ev: pd.DataFrame, rel: pd.DataFrame, rand, secs, path: Path) -> None:
    f2 = lambda x: "–" if pd.isna(x) else f"{x:.2f}"
    blk = rel.loc[rel["events"].str.contains("proposed"), "split_half_alpha1"].iat[0]
    L = ["# Optional block: updating about one's own risk (draft)", "",
         "Ten life events in the format of Powell (2022), added after the 30 scoring items. The block asks whether β "
         "measured on stated base rates and stated evidence predicts how much people revise beliefs about their own "
         "future. It does not score β. Generated by `scripts/design_personal_risk_block.py`; per-event data in "
         "`personal_risk_block.csv`.", "",
         "**Names.** The paper calls the evidence weight α and the good-news/bad-news difference β. Here β is the "
         "evidence weight throughout, as in the rest of this project.", "",
         "## Procedure (per event, as in Powell 2022)", "",
         "1. Your own chance of the event (typed, 0–100).",
         "2. The average person's chance (typed, 0–100). The order of 1 and 2 is counterbalanced across people. "
         "Powell did not record which order each person had; record it here.",
         "3. The true base rate is shown.",
         "4. Your own chance again (typed, 0–100).", "",
         "Each person's β is the weight on logit(true rate) − logit(their average-person answer) when moving from answer 1 "
         "to answer 4 (the paper's eq. 4). Present the events in a fresh random order per person and record that order. "
         "Powell's file has neither order, so the split-halves below use random event splits.", "",
         "## Events", "",
         "Discrimination is each event's item-rest correlation in Powell's data. *Kept first answer* is the share of people "
         "whose answer 4 equals their answer 1. |LLR| is the mean size of the evidence.", "",
         "| # | event | base rate | valence | in block | discrimination | kept first answer | mean \\|LLR\\| | why |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in ev.sort_values(["in_block", "anchor", "discrimination"], ascending=[False, False, False]).itertuples():
        L.append(f"| {r.event} | {r.wording} | {r.base_rate}% | {r.valence} | {'yes' if r.in_block else ''} | "
                 f"{r.discrimination:.2f} | {100 * r.repeat_rate:.0f}% | {r.mean_abs_llr:.2f} | {r.reason} |")
    L += ["", "Discrimination rests on about 180 people per event (standard error about 0.07). Differences between "
          "single events are therefore rough, and the block is chosen on the rules and the anchors as much as on these numbers.", "",
          "## Reliability of β from the block", "",
          "From Powell's data: the mean Spearman-Brown split-half over random half-splits of the listed events. Each person's "
          "β is fitted by least squares, either with α fixed at 1 (Powell's pooled α is 0.99, with little spread between people) "
          "or with α free. *Kept first answer* is the share of trials where answer 4 equals answer 1.", "",
          "| events | k | split-half (α = 1) | split-half (α free) | kept first answer |", "|---|---|---|---|---|"]
    for r in rel.itertuples():
        L.append(f"| {r.events} | {r.k} | {f2(r.split_half_alpha1)} | {f2(r.split_half_alpha_free)} | {100 * r.repeat_rate:.0f}% |")
    L += ["", f"Random sets of 10 of the 20 events: median {rand[0]:.2f} (10th–90th percentile {rand[1]:.2f}–{rand[2]:.2f}). "
          "The proposed block is above that range, though it was not chosen on these data alone. The ten events that "
          "discriminate best here do a little better, but they were chosen on these same data, so their figure is "
          "optimistic: building on the anchors costs little. With α free, five "
          "events per half are too few to separate α from β well. The 8 high-agency events do worse than 8 events of the "
          "proposed block, as expected from how often people keep their first answer on them.", "",
          "This is a floor for a new study in one respect. Part of the evidence is the person's own average-person answer, "
          "so its noise attenuates β and its reliability. Asking that question with more care (e.g. a short practice event) "
          "would help.", "",
          "## Time", "",
          f"From the survey's total duration, minus about {OVERHEAD_MIN:g} minutes for consent, the optimism scale and "
          f"demographics (an assumption): about {secs[0]:.0f} s per event for the median person, {secs[1]:.0f} s at the 75th "
          f"percentile and {secs[2]:.0f} s at the 90th. Ten events add about {10 * secs[0] / 60:.0f} minutes for the median "
          f"person and {10 * secs[2] / 60:.0f} at the 90th percentile, plus about a minute of instructions.", "",
          "## What it can show: people needed", "",
          "The observed correlation between β from the 30 items and β from the block is the true correlation times "
          "√(reliability of the 30 items × reliability of the block). Below: people needed for 80% power (two-sided, .05), "
          f"with the block at {blk:.2f} and the 30 items at 0.90 (median study) or 0.62 (worst study, Xie & Hayes Expt 2).", "",
          "| true correlation | observed (median study) | people needed | observed (worst study) | people needed |",
          "|---|---|---|---|---|"]
    for rho in (0.3, 0.5, 0.7):
        a, b = rho * math.sqrt(0.90 * blk), rho * math.sqrt(0.62 * blk)
        L.append(f"| {rho:.1f} | {a:.2f} | {n_for_r(a)} | {b:.2f} | {n_for_r(b)} |")
    uu = 0.5 * 0.90
    L += ["", f"For comparison, the urn-to-domain correlation of β (both at 0.90) for a true correlation of 0.5 would be "
          f"observed at {uu:.2f} and need {n_for_r(uu)} people.", "",
          "**Open: how to score the block.** The figures above score each person's block β by least squares with α fixed "
          "at 1, while the 30 items are scored with the strategy-mixture model. The least-squares score folds in "
          "repeat-the-prior (in Powell it correlates −0.74 with repeat-the-prior rate, against −0.26 for β from trials that "
          "were not repeats), and each person's noisy average-person answer shrinks it by a person-specific amount. So the "
          "block score is not yet β in the same sense as the 30-item score, and a low correlation between them could come "
          "from that mismatch rather than from a different skill. Options: score the block with the strategy-mixture model "
          "and the base rate as a latent belief (as evid-reasoning's Powell model does), or compare least-squares scores on "
          "both. Until then, the reliability and the people needed describe the least-squares score.", "",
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
          "- **Fewer events.** Eight events (anchors plus assault and car break-in) lose little reliability and save about "
          f"{2 * secs[0]:.0f} seconds for the median person. Six (anchors only) are not enough to score a person."]
    path.write_text("\n".join(L) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ev = event_table()
    ev.round(4).to_csv(OUT / "personal_risk_block.csv", index=False)
    rel, rand = reliability_table(ev)
    secs = minutes_per_event()
    write_markdown(ev, rel, rand, secs, OUT / "personal_risk_block.md")
    print(rel.round(2).to_string(index=False))
    print("random 10: median %.2f (%.2f-%.2f)" % rand, "| seconds per event:", [round(s) for s in secs])
    print(f"wrote {OUT / 'personal_risk_block.md'}")


if __name__ == "__main__":
    main()
