"""Is a person's conservatism the same across domains, tasks and formats?

The planned study measures each person's updating conservatism twice, once with
abstract urn problems and once with problems from varied domains, to see whether it
is stable. This asks what existing data say. Several studies have the same people
update in more than one context:

  hill2017/exp1         own IQ (ego) vs political facts (and political vs political)
  hill2017/exp2         an abstract fact (Doha day length) vs political facts
  dickinson2025         a neutral practice fact (Mars) vs political facts (and political vs political)
  buser2018/main        three ability tasks (anagrams, matrices, Raven), all ego-relevant
  augenblick2025/1a     four urn formats; 1b: two, three or four decks
  augenblick2025/2      the same task in the first and second half of the session (a test-retest benchmark)
  enke_graeber2023/A    plain vs complex numbers (the 235 people who did both)
  xie_hayes2022/expt3   independent vs sequential informants

Method. For each person, one Huber regression of reported log-odds on prior log-odds
(one α shared across contexts, where priors vary) and log LR interacted with context:
β_c is the person's evidence weight in context c. Across people, the rank correlation
of β_c1 with β_c2 (converted to Pearson's, partialling out α̂, whose estimation error
the β's share) is the cross-context correlation. Each context's own reliability comes
from the same regression with odd and even trials of the context as separate columns
(Spearman-Brown corrected). The disattenuated correlation r / sqrt(rel_1 rel_2) is the
correlation of the true weights: 1 = the same trait, below 1 = context-specific parts.
Pairs of the same kind (two political facts, two quarters) give a benchmark for pairs
that differ in domain. The median paired difference in β shows whether a context
shifts conservatism on average, and the same correlations are computed for each
person's rate of repeating the prior.

Outputs: results/probability_updating/cross_domain/{contexts.csv, pairs.csv, same_vs_different.csv, summary.md}

Usage:
    uv run python main_probability_cross_domain.py
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import main_probability_reliability as mr
from main_probability_item_discrimination import spearman
from src.probability_updating.data import COMBINED, load_trials

REPO = Path(__file__).resolve().parent
OUT = REPO / "results" / "probability_updating" / "cross_domain"


def _hill1(d):
    ego = d["item_id"].eq("iq_top_half")
    return d["item_id"].where(~ego, "own IQ"), np.where(ego, "ego", "political")


def _hill2(d):
    abstract = d["item_id"].str.startswith("doha")
    return d["item_id"].where(~abstract, "Doha day length"), np.where(abstract, "abstract", "political")


def _dickinson(d):
    practice = d["study"].eq("study2_practice")
    return d["item_id"].where(~practice, "Mars (practice)"), np.where(practice, "neutral practice", "political")


def _buser(d):
    return d["item_id"], np.full(len(d), "ego task")


def _condition(d):
    return d["condition"], np.full(len(d), "format")


def _session_halves(d):
    # Quarters hold 1-4 weak-evidence trials each, too few for a per-quarter weight; halves hold about 8.
    first = d["condition"].isin(["quarter1", "quarter2"])
    return pd.Series(np.where(first, "first half", "second half"), index=d.index), np.full(len(d), "session half")


def _enke_a(d):
    return d["condition"], np.full(len(d), "number format")


def _xie3(d):
    c = d["condition"].str.split("|").str[0]
    return c.where(~c.eq("practice")), np.full(len(d), "informant format")


# group(s) -> context function; the label is the study name in the output
STUDIES = {
    "hill2017/exp1": (["hill2017/exp1"], _hill1),
    "hill2017/exp2": (["hill2017/exp2"], _hill2),
    "dickinson2025": (["dickinson2025/study2", "dickinson2025/study2_practice"], _dickinson),
    "buser2018/main": (["buser2018/main"], _buser),
    "augenblick2025/1a": (["augenblick2025/1a"], _condition),
    "augenblick2025/1b": (["augenblick2025/1b"], _condition),
    "augenblick2025/2": (["augenblick2025/2"], _session_halves),
    "enke_graeber2023/A_beliefs": (["enke_graeber2023/A_beliefs"], _enke_a),
    "xie_hayes2022/expt3": (["xie_hayes2022/expt3"], _xie3),
}


def person_context_weights(g: pd.DataFrame, use_alpha: bool, columns: str) -> dict:
    """β per context (columns='context') or per context half ('half') for one person, plus α̂."""
    keys = sorted(g[columns].unique())
    X = [mr.logit(g["prior"])] if use_alpha else []
    for k in keys:
        X.append(np.where(g[columns] == k, g["log_lr"], 0.0))
    X = np.column_stack(X)
    y = mr.logit(g["response"])
    if len(y) < X.shape[1] + 1 or np.linalg.matrix_rank(X) < X.shape[1]:
        return {}
    b = mr.huber_fit(X, y)[0] if len(y) >= X.shape[1] + 3 else np.linalg.lstsq(X, y, rcond=None)[0]
    out = dict(zip(keys, b[1:] if use_alpha else b))
    if use_alpha:
        out["_alpha"] = b[0]
    return out


def fit_all(d: pd.DataFrame, use_alpha: bool, columns: str) -> pd.DataFrame:
    rows = []
    for s, g in d.groupby("person"):
        r = person_context_weights(g, use_alpha, columns)
        if r:
            rows.append({"person": s, **r})
    return pd.DataFrame(rows).set_index("person")


def to_pearson(rho: float) -> float:
    return 2 * np.sin(np.pi * rho / 6) if np.isfinite(rho) else np.nan


def analyse(name: str, d: pd.DataFrame, ctx_fn, min_people: int) -> tuple[list[dict], list[dict]]:
    d = d.copy()
    ctx, kind = ctx_fn(d)
    d["context"], d["kind"] = ctx, kind
    d = d[d["context"].notna() & (d["log_lr"].abs() > 0.1)].copy()
    d["person"] = d["subject_id"].str.split(":").str[-1]          # one person across a dataset's studies
    kinds = d.groupby("context")["kind"].first()
    use_alpha = bool(d.groupby("person")["prior"].apply(lambda p: mr.logit(p).std()).median() > 0.1)
    order = d.sort_values(["person", "trial", "round"]).groupby(["person", "context"]).cumcount()
    d["half"] = d["context"] + np.where(order % 2 == 0, "|odd", "|even")
    full = fit_all(d, use_alpha, "context")
    halves = fit_all(d, use_alpha, "half")
    a_full = full["_alpha"].to_numpy() if use_alpha else None
    a_half = halves["_alpha"] if use_alpha else None
    d["repeat"] = (d["response"] - d["prior"]).abs() < mr.EXACT
    rep = d.groupby(["person", "context"])["repeat"].mean().unstack()
    rep_half = d.groupby(["person", "half"])["repeat"].mean().unstack()

    ctx_rows, rel = [], {}
    for c in kinds.index:
        if c not in full:
            continue
        b = full[c]
        r_half = np.nan
        if f"{c}|odd" in halves and f"{c}|even" in halves:
            ok = halves[[f"{c}|odd", f"{c}|even"]].dropna()
            if len(ok) >= min_people:
                ctrl = a_half.loc[ok.index].to_numpy() if use_alpha else None
                r = to_pearson(spearman(ok[f"{c}|odd"].to_numpy(), ok[f"{c}|even"].to_numpy(), ctrl))
                r_half = 2 * r / (1 + r) if r > -1 else np.nan
        rr = np.nan
        if f"{c}|odd" in rep_half and f"{c}|even" in rep_half:
            r = to_pearson(spearman(rep_half[f"{c}|odd"].to_numpy(), rep_half[f"{c}|even"].to_numpy()))
            rr = 2 * r / (1 + r) if r > -1 else np.nan
        rel[c] = (r_half, rr)
        ctx_rows.append({"study": name, "context": c, "kind": kinds[c], "people": int(b.notna().sum()),
                         "trials_per_person": float(d[d["context"] == c].groupby("person").size().median()),
                         "median_beta": float(b.median()), "reliability": r_half,
                         "repeat_rate": float(rep[c].mean()), "repeat_reliability": rr})

    pair_rows = []
    pair_list = []
    for c1, c2 in itertools.combinations([c for c in kinds.index if c in full], 2):
        ok = full[[c1, c2]].dropna()
        if len(ok) < min_people:
            continue
        ctrl = full.loc[ok.index, "_alpha"].to_numpy() if use_alpha else None
        r = to_pearson(spearman(ok[c1].to_numpy(), ok[c2].to_numpy(), ctrl))
        r1, r2 = rel[c1][0], rel[c2][0]
        dis = r / np.sqrt(r1 * r2) if np.isfinite(r1) and np.isfinite(r2) and r1 > 0 and r2 > 0 else np.nan
        rp = rep[[c1, c2]].dropna()
        r_rep = to_pearson(spearman(rp[c1].to_numpy(), rp[c2].to_numpy()))
        q1, q2 = rel[c1][1], rel[c2][1]
        dis_rep = r_rep / np.sqrt(q1 * q2) if np.isfinite(q1) and np.isfinite(q2) and q1 > 0 and q2 > 0 else np.nan
        k1, k2 = sorted([kinds[c1], kinds[c2]])
        pair_list.append((c1, c2, k1 == k2))
        pair_rows.append({"study": name, "context_1": c1, "context_2": c2,
                          "pair_kind": k1 if k1 == k2 else f"{k1} vs {k2}", "same_kind": k1 == k2,
                          "people": len(ok), "r": r, "reliability_1": r1, "reliability_2": r2, "disattenuated": dis,
                          "median_difference": float((ok[c2] - ok[c1]).median()),
                          "r_repeat": r_rep, "disattenuated_repeat": dis_rep})
    comparison = compare_kinds(name, full, use_alpha, pair_list, min_people)
    return ctx_rows, pair_rows, comparison


def z_mean(x, w) -> float:
    """Fisher-z average of correlations, weighted."""
    x, w = np.asarray(x, float), np.asarray(w, float)
    ok = np.isfinite(x)
    return float(np.tanh(np.average(np.arctanh(np.clip(x[ok], -0.99, 0.99)), weights=w[ok]))) if ok.any() else np.nan


def compare_kinds(name: str, full: pd.DataFrame, use_alpha: bool, pairs: list[tuple], min_people: int,
                  n_boot: int = 300, seed: int = 0) -> dict | None:
    """Same-kind vs cross-kind pairs: averaged r in each, and a bootstrap-over-people interval for the gap."""
    if not any(s for *_, s in pairs) or all(s for *_, s in pairs):
        return None

    def averaged(F: pd.DataFrame) -> tuple[float, float]:
        out = {True: ([], []), False: ([], [])}
        for c1, c2, same in pairs:
            ok = F[[c1, c2]].dropna()
            if len(ok) < min_people:
                continue
            ctrl = F.loc[ok.index, "_alpha"].to_numpy() if use_alpha else None
            out[same][0].append(to_pearson(spearman(ok[c1].to_numpy(), ok[c2].to_numpy(), ctrl)))
            out[same][1].append(len(ok))
        return z_mean(*out[True]), z_mean(*out[False])
    same, cross = averaged(full)
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n_boot):
        F = full.iloc[rng.integers(0, len(full), len(full))].reset_index(drop=True)
        s, c = averaged(F)
        gaps.append(s - c)
    lo, hi = np.nanpercentile(gaps, [2.5, 97.5])
    return {"study": name, "r_same_kind": same, "r_cross_kind": cross, "gap": same - cross, "gap_lo": lo, "gap_hi": hi}


def write_summary(out: Path, ctx: pd.DataFrame, pairs: pd.DataFrame, comp: pd.DataFrame) -> None:
    f = lambda v: "–" if not np.isfinite(v) else f"{v:.2f}"
    L = ["# Is conservatism stable across contexts?", "",
         "Per person, one Huber regression of reported log-odds on prior log-odds (α shared across contexts where "
         "priors vary) and log LR × context: β_c. *r*: rank correlation across people of β in two contexts, "
         "converted to Pearson's, with α̂ partialled out. *Reliability*: odd vs even trials of the context in the same "
         "regression, Spearman-Brown corrected. *Disattenuated*: r / √(rel₁ rel₂), the correlation of true weights "
         "(noisy when reliabilities are low; values above 1 are sampling error). *Δβ*: median paired difference "
         "(context 2 − context 1). Repeat-the-prior rates get the same treatment.", "",
         "## Summary by kind of pair", "",
         "Fisher-z averages weighted by people.", "",
         "| study | pair kind | pairs | people | r | disattenuated | r, repeat rate | disattenuated, repeat |",
         "|---|---|---|---|---|---|---|---|"]
    for (s, k), g in pairs.groupby(["study", "pair_kind"], sort=False):
        L.append(f"| {s} | {k} | {len(g)} | {g['people'].median():.0f} | {f(z_mean(g['r'], g['people']))} | "
                 f"{f(z_mean(g['disattenuated'], g['people']))} | {f(z_mean(g['r_repeat'], g['people']))} | "
                 f"{f(z_mean(g['disattenuated_repeat'], g['people']))} |")
    if not comp.empty:
        L += ["", "## Same kind vs different kind, matched trial counts", "",
              "Averaged r (Fisher z, weighted by people) for pairs of the same kind (e.g. two political facts) and of "
              "different kinds (e.g. own IQ vs a political fact). Gap = same − different; 95% interval from a bootstrap "
              "over people. A gap near 0 means a change of domain costs no more consistency than a change of item.", "",
              "| study | r, same kind | r, different kind | gap | 95% interval |", "|---|---|---|---|---|"]
        for r in comp.itertuples():
            L.append(f"| {r.study} | {f(r.r_same_kind)} | {f(r.r_cross_kind)} | {r.gap:+.2f} | {r.gap_lo:+.2f} to {r.gap_hi:+.2f} |")
    L += ["", "## Contexts", "", "| study | context | kind | people | trials/person | median β | reliability | repeat rate | repeat reliability |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in ctx.itertuples():
        L.append(f"| {r.study} | {r.context} | {r.kind} | {r.people} | {r.trials_per_person:.0f} | {f(r.median_beta)} | "
                 f"{f(r.reliability)} | {r.repeat_rate:.2f} | {f(r.repeat_reliability)} |")
    L += ["", "## Pairs", "", "| study | context 1 | context 2 | people | r | rel 1 | rel 2 | disattenuated | Δβ | r, repeat |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in pairs.itertuples():
        L.append(f"| {r.study} | {r.context_1} | {r.context_2} | {r.people} | {f(r.r)} | {f(r.reliability_1)} | "
                 f"{f(r.reliability_2)} | {f(r.disattenuated)} | {r.median_difference:+.2f} | {f(r.r_repeat)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=COMBINED)
    ap.add_argument("--min_people", type=int, default=30)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    trials = load_trials(args.data)
    ctx, pairs, comp = [], [], []
    for name, (groups, fn) in STUDIES.items():
        d = trials[trials["group"].isin(groups)]
        if d.empty:
            continue
        c, p, k = analyse(name, d, fn, args.min_people)
        ctx += c
        pairs += p
        if k:
            comp.append(k)
        print(f"{name}: {len(c)} contexts, {len(p)} pairs", flush=True)
    ctx, pairs, comp = pd.DataFrame(ctx), pd.DataFrame(pairs), pd.DataFrame(comp)
    ctx.to_csv(args.out_dir / "contexts.csv", index=False)
    pairs.to_csv(args.out_dir / "pairs.csv", index=False)
    comp.to_csv(args.out_dir / "same_vs_different.csv", index=False)
    write_summary(args.out_dir, ctx, pairs, comp)
    print((args.out_dir / "summary.md").read_text().split("## Contexts")[0])


if __name__ == "__main__":
    main()
