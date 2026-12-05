"""Which items tell people apart on conservatism? Item discrimination for the evidence weight β.

For the new study (a test of 30 or fewer items measuring each person's updating
conservatism), this asks which kinds of item carry the most information about a
person's β, the weight on the evidence's log likelihood ratio (1 = Bayes, < 1 =
conservative). Two views:

1. Empirical item-rest discrimination. For each person, α and β are refitted
   leaving out one trial at a time (Huber regression of reported log-odds on prior
   log-odds and log LR, as in main_probability_reliability.py). On that trial the
   person's signed update, sign(log LR) x (reported log-odds - α_rest x prior
   log-odds), is a one-item measure of β. An item's discrimination is the rank
   correlation across people between that measure and β_rest, partialling out
   α_rest (estimated from the same trials, so its error is correlated with β_rest's). Items are the
   dataset's item (or its prior and evidence), the round, and the log LR; only
   items with at least --min_people answers count.
2. Model-based information. The Fisher information about β of one answer to the
   item, under the study's fitted llo_strategy_mix (log-odds weighting with
   repeat-the-prior, evidence-only and 50% shortcuts, a lapse rate and the report
   rounding stage). Shortcut answers carry no information about β, so items where
   people take shortcuts often are worth less; answers near 0 or 100% carry little
   because the response scale squashes log-odds there.

The two are compared item by item, and item features (evidence strength, prior
extremity, whether the evidence agrees with the prior, how extreme the Bayesian
answer is) are related to discrimination. Finally the model scores a grid of
candidate items for each study, as a first look at what a short test should use.

Outputs: results/probability_updating/item_discrimination/{items.csv, grid.csv, summary.md}

Usage:
    uv run python main_probability_item_discrimination.py [--groups ...] [--min_people 30]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import main_probability_reliability as mr
from main_probability_item_info import item_fisher, stimulus
from main_probability_rt import item_key
from src.probability_updating.data import COMBINED, load_trials, stimulus_from_frame
from src.probability_updating.fit import ROUNDING_BOUNDS, ReportModel
from src.theory import Theory

REPO = Path(__file__).resolve().parent
OUT = REPO / "results" / "probability_updating" / "item_discrimination"
FITS = REPO / "results" / "probability_updating" / "comparison" / "fits.csv"
# Datasets whose log LR is built from a person's own report, so it differs between people on the same item.
PERSON_SPECIFIC_EVIDENCE = {"powell2022"}
THEORY = "llo_strategy_mix"
GRID_PRIORS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
GRID_LLR = [0.2, 0.4, 0.69, 1.1, 1.39, 1.79, 2.2, 2.77, 3.4]      # accuracy 0.55 ... 0.97, one signal


# ----------------------------------------------------------------------------- empirical

def leave_one_out(d: pd.DataFrame, use_alpha: bool) -> pd.DataFrame:
    """Per trial: the person's α and β from their other trials (Huber)."""
    X_all, y_all = mr.design(d, use_alpha), mr.logit(d["response"])
    k = X_all.shape[1]
    beta = np.full(len(d), np.nan)
    alpha = np.full(len(d), np.nan)
    for _, idx in d.groupby("subject_id").indices.items():
        if len(idx) < k + 3:
            continue
        for j in range(len(idx)):
            rest = np.delete(idx, j)
            X, y = X_all[rest], y_all[rest]
            if np.linalg.matrix_rank(X) < k:
                continue
            b, _ = mr.huber_fit(X, y)
            beta[idx[j]] = b[-1]
            if use_alpha:
                alpha[idx[j]] = b[0]
    return pd.DataFrame({"beta_rest": beta, "alpha_rest": alpha}, index=d.index)


def spearman(a: np.ndarray, b: np.ndarray, control: np.ndarray | None = None) -> float:
    """Rank correlation of a and b, partialling out `control` (also ranked) when given."""
    ok = np.isfinite(a) & np.isfinite(b)
    if control is not None:
        ok &= np.isfinite(control)
    if ok.sum() < 10:
        return np.nan
    ra, rb = pd.Series(a[ok]).rank().to_numpy(), pd.Series(b[ok]).rank().to_numpy()
    if control is not None and np.ptp(control[ok]) > 0:
        Z = np.column_stack([np.ones(ok.sum()), pd.Series(control[ok]).rank().to_numpy()])
        ra = ra - Z @ np.linalg.lstsq(Z, ra, rcond=None)[0]
        rb = rb - Z @ np.linalg.lstsq(Z, rb, rcond=None)[0]
    return float(np.corrcoef(ra, rb)[0, 1])


def empirical_items(d: pd.DataFrame, use_alpha: bool, min_people: int) -> pd.DataFrame:
    d = d.copy()
    d[["beta_rest", "alpha_rest"]] = leave_one_out(d, use_alpha)
    a = d["alpha_rest"].to_numpy() if use_alpha else np.ones(len(d))
    lp = mr.logit(d["prior"])
    d["signed_update"] = np.sign(d["log_lr"]) * (mr.logit(d["response"]) - a * lp)
    d["repeat"] = (d["response"] - d["prior"]).abs() < mr.EXACT
    d["confirms"] = np.sign(lp) * np.sign(d["log_lr"])            # +1 agrees with the prior, -1 against, 0 prior 50%
    d["item"] = item_key(d) + "|r" + d["round"].astype(int).astype(str) + "|llr" + d["log_lr"].round(2).astype(str)
    # Where the evidence is computed from the person's own report (powell2022: true base rate against their
    # estimate of it), no two people share a log LR, so the item is the event; its strength is the mean |log LR|.
    own = d["dataset"].isin(PERSON_SPECIFIC_EVIDENCE) if "dataset" in d else pd.Series(False, index=d.index)
    d.loc[own, "item"] = item_key(d[own]) + "|r" + d.loc[own, "round"].astype(int).astype(str)
    d = d[d["log_lr"].abs() > 0.1]                                # uninformative evidence says nothing about β
    rows = []
    for item, g in d.groupby("item"):
        if g["subject_id"].nunique() < min_people:
            continue
        rows.append({
            "item": item, "people": g["subject_id"].nunique(), "abs_llr": float(g["log_lr"].abs().mean()),
            "prior_extremity": float(np.median(np.abs(mr.logit(g["prior"])))),
            "confirms": float(g["confirms"].mean()), "bayes_extremity": float(np.median(np.abs(mr.logit(g["bayes"])))),
            "repeat_rate": float(g["repeat"].mean()),
            # α_rest and β_rest come from the same trials, so their estimation errors are correlated;
            # partialling α_rest out keeps that from posing as discrimination (or hiding it).
            "discrimination": spearman(g["signed_update"].to_numpy(), g["beta_rest"].to_numpy(),
                                       g["alpha_rest"].to_numpy() if use_alpha else None),
            "_rows": g.index.to_numpy(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------- model-based

def load_fit(group: str) -> tuple[Theory, dict, ReportModel] | None:
    fits = pd.read_csv(FITS)
    r = fits[(fits["group"] == group) & (fits["theory"] == THEORY)]
    if r.empty:
        return None
    r = r.iloc[0]
    params = json.loads(r["params"])
    rates = fits[fits["theory"] == THEORY]["params"].map(json.loads).apply(pd.Series)[list(ROUNDING_BOUNDS)].median()
    for k in ROUNDING_BOUNDS:
        params.setdefault(k, float(rates[k]))
    th = Theory.from_yaml(REPO / "theories" / "probability_updating" / f"{THEORY}.yaml")
    return th, params, ReportModel(step=int(r["response_step"]), rounding=True)


def beta_information(th: Theory, params: dict, stim: dict, report: ReportModel) -> np.ndarray:
    names, info = item_fisher(th, params, stim, report)
    return info[:, names.index("beta"), names.index("beta")]


# ----------------------------------------------------------------------------------- report

def binned(items: pd.DataFrame, col: str, edges: list[float], labels: list[str]) -> pd.DataFrame:
    x = items.assign(bin=pd.cut(items[col], edges, labels=labels, include_lowest=True)).dropna(subset=["rel_info"])
    # Each study's people-weighted mean per bin, then the median over studies (so big studies don't dominate).
    per = x.groupby(["group", "bin"], observed=True).apply(
        lambda g: pd.Series({"disc": np.average(g["discrimination"], weights=g["people"]),
                             "info": np.average(g["rel_info"], weights=g["people"]),
                             "items": len(g)}), include_groups=False).reset_index()
    return per.groupby("bin", observed=True).agg(studies=("group", "nunique"), items=("items", "sum"),
                                                  discrimination=("disc", "median"), model_info=("info", "median"))


def write_summary(out: Path, items: pd.DataFrame, per_study: pd.DataFrame, grid: pd.DataFrame, args) -> None:
    f = lambda v, d=2: "–" if not np.isfinite(v) else f"{v:.{d}f}"
    L = ["# Item discrimination for the evidence weight β", "",
         f"Items answered by at least {args.min_people} people, with informative evidence (|log LR| > 0.1). "
         "*Discrimination*: rank correlation across people between the signed update on the item, "
         "sign(log LR) × (reported log-odds − α_rest × prior log-odds), and β from the person's other trials, "
         "with α_rest partialled out where α is fitted (α_rest and β_rest share estimation error). "
         f"*Model info*: Fisher information about β in one answer, under the study's fitted `{THEORY}` "
         "(shortcuts and lapses carry none); in the tables below, relative to the study's most informative item. Studies marked † are not used for conclusions.", "",
         "## By study", "",
         "| study | items | people/item | median discrimination | IQR | model info vs discrimination (rank r) |",
         "|---|---|---|---|---|---|"]
    for r in per_study.itertuples():
        mark = "†" if r.group in mr.FLAGGED else ""
        L.append(f"| {r.group}{mark} | {r.items} | {r.people:.0f} | {f(r.median)} | {f(r.q25)}–{f(r.q75)} | {f(r.r_model)} |")
    use = items[~items["group"].isin(mr.FLAGGED) & items["discrimination"].notna()].copy()
    use["rel_info"] = use["model_info"] / use.groupby("group")["model_info"].transform("max")
    for title, col, edges, labels in [
        ("Evidence strength |log LR|", "abs_llr", [0, 0.5, 1.0, 1.5, 2.2, 10], ["< 0.5", "0.5–1", "1–1.5", "1.5–2.2", "> 2.2"]),
        ("Prior extremity |prior log-odds|", "prior_extremity", [-0.01, 0.05, 0.85, 1.75, 10],
         ["50%", "about 30–70%", "about 15–30% / 70–85%", "beyond 15% / 85%"]),
        ("Evidence against or with the prior (share of answers where it agrees)", "confirms", [-1.01, -0.5, 0.5, 1.01],
         ["mostly against", "mixed / prior 50%", "mostly with"]),
        ("Extremity of the Bayesian answer |log-odds|", "bayes_extremity", [-0.01, 1.0, 2.0, 3.0, 20],
         ["within 27–73%", "12–27% / 73–88%", "5–12% / 88–95%", "beyond 5% / 95%"]),
        ("Repeat-the-prior rate on the item", "repeat_rate", [-0.01, 0.05, 0.15, 0.35, 1.01],
         ["< 5%", "5–15%", "15–35%", "> 35%"]),
    ]:
        b = binned(use, col, edges, labels)
        L += ["", f"## {title}", "", "Median over studies of each study's people-weighted mean.", "",
              "| bin | studies | items | discrimination | model info |", "|---|---|---|---|---|"]
        L += [f"| {i} | {r['studies']:.0f} | {r['items']:.0f} | {f(r['discrimination'])} | {f(r['model_info'])} |"
              for i, r in b.iterrows()]
    # Pooled regression with study fixed effects (people-weighted).
    feats = ["abs_llr", "prior_extremity", "confirms", "bayes_extremity", "repeat_rate"]
    z = use.dropna(subset=feats + ["discrimination"]).copy()
    Xd = z[feats] - z.groupby("group")[feats].transform("mean")
    yd = z["discrimination"] - z.groupby("group")["discrimination"].transform("mean")
    Xs = (Xd - Xd.mean()) / Xd.std()
    w = np.sqrt(z["people"].to_numpy())
    coef = np.linalg.lstsq(Xs.to_numpy() * w[:, None], yd.to_numpy() * w, rcond=None)[0]
    rng = np.random.default_rng(0)
    groups = z["group"].unique()
    boots = []
    for _ in range(500):                                     # bootstrap over studies
        pick = rng.choice(groups, len(groups))
        zz = pd.concat([z.index.to_series()[z["group"] == g] for g in pick]).to_numpy()
        Xb, yb, wb = Xs.loc[zz].to_numpy(), yd.loc[zz].to_numpy(), np.sqrt(z.loc[zz, "people"].to_numpy())
        boots.append(np.linalg.lstsq(Xb * wb[:, None], yb * wb, rcond=None)[0])
    lo, hi = np.percentile(np.array(boots), [2.5, 97.5], axis=0)
    L += ["", "## Features together", "",
          f"Discrimination regressed on the item features, within study (study means removed), weighted by people; "
          f"{len(z)} items from {len(groups)} studies. Coefficients per SD of the feature; 95% interval from a bootstrap over studies.", "",
          "| feature | coefficient | 95% interval |", "|---|---|---|"]
    L += [f"| {n} | {c:+.3f} | {l:+.3f} to {h:+.3f} |" for n, c, l, h in zip(feats, coef, lo, hi)]
    # Model grid.
    g = grid[~grid["group"].isin(mr.FLAGGED)]
    g = g.assign(rel=g["info"] / g.groupby("group")["info"].transform("max"))
    tab = g.groupby(["prior", "log_lr"])["rel"].agg(["median", "min"]).reset_index()
    best = tab.sort_values("median", ascending=False).head(12)
    L += ["", "## Model view of candidate items", "",
          f"Each study's fitted `{THEORY}` scores a grid of items (prior × one signal; negative log LR = evidence against H). "
          "Information about β relative to the study's best grid item; median and minimum over studies.", "",
          "| prior | log LR | accuracy | median relative info | worst study |", "|---|---|---|---|---|"]
    for r in best.itertuples():
        acc = 1 / (1 + math.exp(-abs(r.log_lr)))
        L.append(f"| {r.prior:.1f} | {r.log_lr:+.2f} | {acc:.2f} | {r.median:.2f} | {r.min:.2f} |")
    by_llr = g.groupby("abs_llr")["rel"].median()
    L += ["", "Median relative information by evidence strength (over priors and studies): "
          + ", ".join(f"|log LR| {k:.2f}: {v:.2f}" for k, v in by_llr.items()) + "."]
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=COMBINED)
    ap.add_argument("--groups", nargs="*")
    ap.add_argument("--min_people", type=int, default=30)
    ap.add_argument("--min_trials", type=float, default=6)
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    trials = load_trials(args.data)
    per = trials.groupby("group").apply(lambda d: d.groupby("subject_id").size().median())
    groups = args.groups or sorted(per[per >= args.min_trials].index)
    all_items, per_study, grid = [], [], []
    for gname in groups:
        d = trials[trials.group == gname].copy()
        if d["log_lr"].abs().max() < 0.1:
            continue
        fit = load_fit(gname)
        use_alpha = bool(d.groupby("subject_id")["prior"].apply(lambda p: mr.logit(p).std()).median() > 0.1)
        it = empirical_items(d, use_alpha, args.min_people)
        if it.empty:
            continue
        if fit:
            th, params, report = fit
            info = beta_information(th, params, stimulus_from_frame(d), report)
            pos = pd.Series(np.arange(len(d)), index=d.index)
            it["model_info"] = [float(info[pos[rows].to_numpy()].mean()) for rows in it["_rows"]]
            pr, ll = np.meshgrid(GRID_PRIORS, [s * x for x in GRID_LLR for s in (1, -1)])
            stim = stimulus(pr.ravel(), ll.ravel(), objective=True)
            gi = beta_information(th, params, stim, report)
            grid.append(pd.DataFrame({"group": gname, "prior": pr.ravel(), "log_lr": ll.ravel(),
                                      "abs_llr": np.abs(ll.ravel()), "info": gi}))
        else:
            it["model_info"] = np.nan
        it.insert(0, "group", gname)
        it = it.drop(columns="_rows")
        all_items.append(it)
        r_model = spearman(it["model_info"].to_numpy(), it["discrimination"].to_numpy())
        per_study.append({"group": gname, "items": len(it), "people": it["people"].median(),
                          "median": it["discrimination"].median(), "q25": it["discrimination"].quantile(0.25),
                          "q75": it["discrimination"].quantile(0.75), "r_model": r_model})
        print(f"{gname}: {len(it)} items, median discrimination {it['discrimination'].median():.2f}, "
              f"model vs data r = {r_model:.2f}", flush=True)
    items = pd.concat(all_items, ignore_index=True)
    items.to_csv(args.out_dir / "items.csv", index=False)
    grid = pd.concat(grid, ignore_index=True)
    grid.to_csv(args.out_dir / "grid.csv", index=False)
    write_summary(args.out_dir, items, pd.DataFrame(per_study), grid, args)
    print(f"wrote {args.out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
