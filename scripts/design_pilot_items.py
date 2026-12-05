"""Draft item list for the pilot: 30 scoring items for each person's evidence weight β.

The same 30 (prior, signal accuracy, direction) items are used twice, with the same
evidence wording, the same stated priors and the same 0-100 scale:
  - study 1, abstract: two bags of red and blue balls;
  - study 2, varied domains: the 30 items spread over six everyday domains, 5 each.
Only the content differs between studies, as the cross-domain analysis recommends.

Item parameters (from the reliability, item-discrimination, β-test and cross-domain
analyses; lab journal 2026-12-03):
  - priors 20, 30, 40, 60, 70, 80% (no 50%: there the evidence-only answer equals Bayes);
  - each prior with evidence for and against the hypothesis H;
  - signal accuracy 97% and 90% on all 12 prior x direction cells, and 75% on 6 of them
    (one per prior, half for and half against H, half with and half against the prior),
    so β can also be compared across evidence strengths.
Two unscored check items (a source that is right 50 times in 100, so the Bayesian answer
is the prior) test understanding and give a baseline repeat-the-prior rate.

For each item the file lists the four answers a shortcut or Bayes would give (prior,
evidence alone, 50%, Bayes) and flags items where two of them are within 5 points, so
shortcut answers can't be told apart there. It also predicts the test's reliability for β
under each study's fitted strategy-mixture population (main_probability_beta_test.py),
calibrated to observed split-half reliability, overall and for the 97% and 90% halves.

Outputs: results/probability_updating/pilot_items/{items.csv, items.md}

Usage:
    uv run python scripts/design_pilot_items.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import main_probability_beta_test as bt  # noqa: E402
from main_probability_item_info import stimulus  # noqa: E402
from src.probability_updating.data import COMBINED, load_trials  # noqa: E402

OUT = REPO / "results" / "probability_updating" / "pilot_items"
PRIORS = [0.2, 0.3, 0.4, 0.6, 0.7, 0.8]
# 75% items: one per prior; for H at 20/40/60%, against H at 30/70/80%
# -> against the prior at 20, 40, 70% and with it at 30, 60, 80%.
WEAK = {0.2: +1, 0.3: -1, 0.4: +1, 0.6: +1, 0.7: -1, 0.8: -1}
SEPARATION = 0.05

DOMAINS = {
    "medical": {
        "base": "Among patients referred to a clinic with these symptoms, {p} in 100 have condition M.",
        "source": "A test for M that gives the right result {q} times in 100 comes back {say}.",
        "say": ("positive", "negative"),
        "question": "What is the chance (0-100) that this patient has condition M?",
    },
    "weather": {
        "base": "In this town at this time of year, it rains on {p} of every 100 days.",
        "source": "A forecaster who is right {q} times in 100 says it {say} tomorrow.",
        "say": ("will rain", "will not rain"),
        "question": "What is the chance (0-100) that it rains tomorrow?",
    },
    "eyewitness": {
        "base": "In a city, {p} in 100 taxis are blue and the rest are green. A taxi was in a minor accident at night.",
        "source": "A witness who identifies taxi colours correctly {q} times in 100 under these conditions says it was {say}.",
        "say": ("blue", "green"),
        "question": "What is the chance (0-100) that the taxi was blue?",
    },
    "sports": {
        "base": "Against opponents like this one, the team has won {p} of its last 100 matches.",
        "source": "A pundit whose match predictions are right {q} times in 100 predicts that the team will {say}.",
        "say": ("win", "lose"),
        "question": "What is the chance (0-100) that the team wins this match?",
    },
    "hiring": {
        "base": "At a company, {p} in 100 new hires in this role are still rated successful after a year.",
        "source": "An assessment that is right {q} times in 100 about who will succeed predicts that this applicant will {say}.",
        "say": ("succeed", "not succeed"),
        "question": "What is the chance (0-100) that this applicant succeeds?",
    },
    "quiz fact": {
        "base": "In a trivia quiz, {p} in 100 of the statements are true. Here is one of them (you have not seen it).",
        "source": "A fact-checker who is right {q} times in 100 says the statement is {say}.",
        "say": ("true", "false"),
        "question": "What is the chance (0-100) that the statement is true?",
    },
}
URN = {
    "base": ("There are two bags. Bag A has {q} red and {r} blue balls; Bag B has {r} red and {q} blue balls. "
             "A computer picked Bag A with chance {p} in 100, and otherwise Bag B."),
    "source": "One ball is drawn from the picked bag: it is {say}. A ball's colour points to the right bag {q} times in 100.",
    "say": ("red", "blue"),
    "question": "What is the chance (0-100) that the picked bag is Bag A?",
}


def parameters() -> pd.DataFrame:
    rows = []
    for q in (0.97, 0.90):
        for p in PRIORS:
            for d in (+1, -1):
                rows.append({"prior": p, "accuracy": q, "direction": d})
    for p, d in WEAK.items():
        rows.append({"prior": p, "accuracy": 0.75, "direction": d})
    items = pd.DataFrame(rows)
    items["role"] = "score"
    checks = pd.DataFrame([{"prior": 0.3, "accuracy": 0.5, "direction": +1, "role": "check"},
                           {"prior": 0.7, "accuracy": 0.5, "direction": -1, "role": "check"}])
    items = pd.concat([items, checks], ignore_index=True)
    items["log_lr"] = items["direction"] * np.log(items["accuracy"] / (1 - items["accuracy"]))
    lo = np.log(items["prior"] / (1 - items["prior"]))
    items["bayes"] = 1 / (1 + np.exp(-(lo + items["log_lr"])))
    items["evidence_only"] = np.where(items["direction"] > 0, items["accuracy"], 1 - items["accuracy"])
    items["evidence_vs_prior"] = np.where(np.sign(lo) == items["direction"], "with prior", "against prior")
    ans = items[["prior", "evidence_only", "bayes"]].assign(half=0.5).to_numpy()
    names = ["prior", "evidence only", "Bayes", "50%"]
    close = []
    for row in ans:
        c = [f"{names[i]} ≈ {names[j]}" for i in range(4) for j in range(i + 1, 4)
             if abs(row[i] - row[j]) < SEPARATION]
        close.append("; ".join(c))
    items["answers_too_close"] = close
    items.loc[items["role"] == "check", "answers_too_close"] = "(check item: Bayes = prior by design)"
    return items


def assign_domains(items: pd.DataFrame) -> pd.Series:
    """Five scoring items per domain, spread over strengths, priors and directions."""
    domains = list(DOMAINS)
    out = pd.Series("", index=items.index, dtype=object)
    for q, offset in ((0.97, 0), (0.90, 3), (0.75, 1)):
        idx = items.index[(items["accuracy"] == q) & (items["role"] == "score")]
        idx = items.loc[idx].sort_values(["prior", "direction"], ascending=[True, False]).index
        for i, j in enumerate(idx):
            out[j] = domains[(i + offset) % len(domains)]
    checks = items.index[items["role"] == "check"]
    out[checks[0]], out[checks[1]] = "weather", "quiz fact"
    return out


def wording(template: dict, p: float, q: float, d: int) -> str:
    pct = lambda x: int(round(100 * x))
    say = template["say"][0 if d > 0 else 1]
    base = template["base"].format(p=pct(p), q=pct(q), r=100 - pct(q))
    source = template["source"].format(q=pct(q), say=say)
    return f"{base} {source} {template['question']}"


def predicted_reliability(items: pd.DataFrame) -> pd.DataFrame:
    """Calibrated reliability of β for subsets of the scoring items, per study population."""
    pops = bt.populations(None)
    trials = load_trials(COMBINED)
    k = bt.calibration(pops, trials)
    score = items[items["role"] == "score"]
    stim = stimulus(score["prior"].to_numpy(), score["log_lr"].to_numpy())
    info = bt.info_tensor(pops, stim)
    rows = []
    for name, mask in [("all 30", np.ones(len(score), bool)),
                       ("the 12 items at 97%", (score["accuracy"] == 0.97).to_numpy()),
                       ("the 12 items at 90%", (score["accuracy"] == 0.90).to_numpy())]:
        rel = bt.reliability_of(info, mask.astype(float), pops)
        for pop, r in zip(pops, rel):
            rows.append({"items": name, "group": pop["group"], "model": r, "calibrated": bt.calibrated(r, k[pop["group"]])})
    return pd.DataFrame(rows)


def write_markdown(items: pd.DataFrame, rel: pd.DataFrame, path: Path) -> None:
    pct = lambda x: f"{100 * x:.0f}"
    L = ["# Pilot item list (draft)", "",
         "Thirty scoring items, used twice: study 1 with two bags of balls, study 2 spread over six everyday "
         "domains (5 each). Both studies use the same stated priors, the same evidence wording (a source that "
         "is right *q* times in 100) and the same 0–100 answer scale; only the content differs. Two more items "
         "(a source right 50 times in 100) are unscored checks. Present items in a fresh random order per person, "
         "and counterbalance which study comes first. An optional block on updating about one's own risk (10 life "
         "events from Powell, 2022) is drafted in `personal_risk_block.md`; it comes after the scoring items and does "
         "not score β.", "",
         "Generated by `scripts/design_pilot_items.py`; parameters in `items.csv`.", "",
         "## Design", "",
         "- **Priors:** 20, 30, 40, 60, 70, 80% (no 50%, where the evidence-only answer equals the Bayesian one).",
         "- **Evidence:** a single report, for or against the hypothesis, from a source right 97 or 90 times in 100 "
         "(all 12 prior × direction cells each), or 75 times in 100 (6 cells: one per prior, half for and half "
         "against the hypothesis, half with and half against the prior).",
         f"- **Balance:** {(items.query('role == \"score\"')['direction'] > 0).sum()} items for the hypothesis, "
         f"{(items.query('role == \"score\"')['direction'] < 0).sum()} against; "
         f"{(items.query('role == \"score\"')['evidence_vs_prior'] == 'against prior').sum()} against the prior, "
         f"{(items.query('role == \"score\"')['evidence_vs_prior'] == 'with prior').sum()} with it.",
         "- **Shortcuts:** on each item the prior, the evidence-alone answer, 50% and Bayes are listed; "
         f"{(items.query('role == \"score\"')['answers_too_close'] != '').sum()} of 30 items have two of these within "
         "5 points (mostly strong evidence that agrees with the prior, where evidence alone and Bayes are both near 0 or 100). "
         "The other items identify which answer a person gave.", ""]
    summ = rel.groupby("items", sort=False)["calibrated"].agg(["min", "median"])
    L += ["## Predicted reliability of β", "",
          f"Under each study's fitted strategy-mixture population ({rel['group'].nunique()} studies), calibrated to observed split-half "
          "reliability (see `main_probability_beta_test.py`). The 97% and 90% halves are what a comparison of β "
          "across evidence strengths would rest on.", "",
          "| items | worst study | median study |", "|---|---|---|"]
    L += [f"| {i} | {r['min']:.2f} | {r['median']:.2f} |" for i, r in summ.iterrows()]
    L += ["", "## Study 1: bags of balls", "",
          "| # | prior (Bag A) | ball points to Bag A right… | ball says | Bayes | evidence alone | close answers |",
          "|---|---|---|---|---|---|---|"]
    for r in items.itertuples():
        L.append(f"| {r.item} | {pct(r.prior)} | {pct(r.accuracy)} in 100 | {'Bag A (red)' if r.direction > 0 else 'Bag B (blue)'} | "
                 f"{pct(r.bayes)} | {pct(r.evidence_only)} | {r.answers_too_close or '–'} |")
    ex = items.iloc[0]
    L += ["", f"Wording, e.g. item {ex['item']}: “{ex['urn_text']}”", "",
          "## Study 2: everyday domains", "",
          "| # | domain | prior | source right… | source says | Bayes | wording |", "|---|---|---|---|---|---|---|"]
    for r in items.sort_values(["domain", "item"]).itertuples():
        say = DOMAINS[r.domain]["say"][0 if r.direction > 0 else 1]
        L.append(f"| {r.item} | {r.domain} | {pct(r.prior)} | {pct(r.accuracy)} in 100 | {say} | {pct(r.bayes)} | {r.domain_text} |")
    L += ["", "## Open choices", "",
          "- **Bag wording.** The bags show the evidence as ball counts and then restate it as “points to the right bag *q* "
          "times in 100”, so both studies carry the same accuracy sentence. Dropping the counts would match study 2 more "
          "closely but make the urn task less concrete.",
          "- **Very strong evidence.** Twelve items use a source right 97 times in 100. The model predicts these are the most "
          "informative, but that rests on people treating them like weaker evidence; the pilot checks this by comparing β "
          "on the 97% and 90% items.",
          "- **Realism.** Some domain sources (a 97%-accurate forecaster or pundit) are better than real ones. Stated accuracy is "
          "what is being tested, but participants may discount sources they find implausible; a short debrief question would show this.",
          "- **Evidence-only answers on strong items.** Where strong evidence agrees with the prior, the evidence-alone answer "
          "is within a few points of Bayes, so a person who reports the source's accuracy there looks Bayesian. The 90% and 75% "
          "items and the 97% items against an extreme prior (S01, S12) separate the two; scoring with the strategy-mixture "
          "model uses all of them.",
          "- **One story per domain.** Each domain repeats one scenario with different numbers (e.g. the taxi story five times). "
          "That keeps the evidence format fixed, but people may anchor on their earlier answer; varying the surface story "
          "(another city, another condition) would reduce that at little cost.",
          "- **How answers were reached.** On a few items, ask whether the answer was based mostly on the base rate, mostly on "
          "the report, or both, as a check on the fitted shortcut rates."]
    path.write_text("\n".join(L) + "\n")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items = parameters()
    items["domain"] = assign_domains(items)
    items = items.sort_values(["role", "accuracy", "prior", "direction"], ascending=[False, False, True, False])
    items.insert(0, "item", [f"S{i + 1:02d}" if r == "score" else f"C{i - 29:d}" for i, r in enumerate(items["role"])])
    items["urn_text"] = [wording(URN, r.prior, r.accuracy, r.direction) for r in items.itertuples()]
    items["domain_text"] = [wording(DOMAINS[r.domain], r.prior, r.accuracy, r.direction) for r in items.itertuples()]
    cols = ["item", "role", "prior", "accuracy", "direction", "log_lr", "bayes", "evidence_only", "evidence_vs_prior",
            "answers_too_close", "domain", "urn_text", "domain_text"]
    items = items[cols].reset_index(drop=True)
    items.round(4).to_csv(OUT / "items.csv", index=False)
    rel = predicted_reliability(items)
    rel.to_csv(OUT / "predicted_reliability.csv", index=False)
    write_markdown(items, rel, OUT / "items.md")
    bal = items[items["role"] == "score"].groupby("domain").agg(
        n=("item", "size"), strengths=("accuracy", lambda s: ",".join(f"{x:g}" for x in sorted(s))),
        priors=("prior", lambda s: ",".join(f"{x:g}" for x in sorted(s))), for_H=("direction", lambda s: int((s > 0).sum())))
    print(bal.to_string())
    print(rel.groupby("items", sort=False)["calibrated"].agg(["min", "median"]).round(2))
    print(f"wrote {OUT / 'items.md'}")


if __name__ == "__main__":
    main()
