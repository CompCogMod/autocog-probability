"""How reliably can a short test measure a person's updating conservatism?

A preliminary, model-light answer from the existing data, for designing a test of
about 30 items that measures each person's evidence weight. The full Bayesian
version is Aim 2 of evid-reasoning's analysis plan
(`docs/conservatism-v-distortion-analysis-plan.md`, section 6); this script uses
its definition of reliability so the numbers can be compared.

1. Each person's weights. Reported log-odds regressed on prior log-odds and log
   LR, no intercept (Grether 1980; as in Hill 2017 and Dickinson 2025): beta is
   the evidence weight (1 = Bayes, < 1 = conservative), alpha the prior weight,
   left out when the person's priors don't vary. Reports and priors are clipped
   to 1-99% before the logit. Fitted by Huber regression (robust to the
   occasional flipped or random answer), with ordinary least squares alongside.
   Standard errors use each person's residual scale, shrunk toward the study's.
2. Reliability of beta (and alpha). Between-person variance tau^2 by the
   Paule-Mandel random-effects estimator (people weighted by 1/(se^2 + tau^2),
   so poorly identified fits count little). Then, as
   in evid-reasoning, reliability = 1 - mean posterior variance / tau^2, where a
   person's posterior variance is 1 / (1/tau^2 + 1/se^2); the classical
   tau^2 / (tau^2 + median se^2) alongside. Split-half check: weights from odd and
   even trials, correlated across people and stepped up by Spearman-Brown.
   Projection: the number of trials like this study's needed for reliability .7
   and .8, and the reliability at 20 and 30 trials, assuming SE^2 shrinks as 1/n.
3. Shortcuts as traits. For each shortcut (repeat the prior; evidence only, the
   answer expit(log LR); fifty-fifty), on trials where its answer differs from
   the others: overall rate, intraclass correlation of the 0/1 indicator
   within people (ANOVA estimator), split-half reliability of each person's
   rate, and the correlation of a person's rate with their beta from all trials
   and from trials without that shortcut.

Outputs (under --out_dir, default results/probability_updating/reliability/):
  person_weights.csv  person: alpha, beta (Huber and OLS), SEs, shortcut rates
  reliability.csv     study x parameter: tau, SE, reliabilities, projections
  shortcuts.csv       study x shortcut: rate, ICC, split-half, correlations with beta
  summary.md

Usage:
  uv run python main_probability_reliability.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.probability_updating.data import COMBINED, load_trials

REPO = Path(__file__).resolve().parent
OUT = REPO / "results" / "probability_updating" / "reliability"
# Second report made in a later block with no reminder of the signal: evidence weight is mixed
# with memory of it (evid-reasoning decision 2026-11-30--12-01-07--tappin-dropped).
FLAGGED = {"tappin2020/S1": "memory confound", "tappin2020/S2": "memory confound",
           "tappin2020/control": "no evidence; memory confound"}
EXACT = 0.005           # an answer within half a point counts as a shortcut answer
PRIOR_DF = 5            # trials' worth of weight on the pooled residual scale
UNIDENTIFIED = 5        # a person's SE above this multiple of the study median: weight not identified


def logit(p, eps=0.01):
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def huber_fit(X: np.ndarray, y: np.ndarray, c: float = 1.345, n_iter: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """Huber M-estimate by IRLS; returns coefficients and final weights."""
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    w = np.ones_like(y)
    for _ in range(n_iter):
        r = y - X @ b
        s = max(np.median(np.abs(r - np.median(r))) / 0.6745, 1e-6)
        u = np.abs(r) / (c * s)
        w = np.where(u <= 1, 1.0, 1.0 / np.maximum(u, 1e-12))
        sw = np.sqrt(w)
        b_new = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
        if np.allclose(b_new, b, atol=1e-8):
            b = b_new
            break
        b = b_new
    return b, w


def design(d: pd.DataFrame, use_alpha: bool) -> np.ndarray:
    cols = ([logit(d["prior"])] if use_alpha else []) + [d["log_lr"].to_numpy(float)]
    return np.column_stack(cols)


def person_weights(d: pd.DataFrame, use_alpha: bool, robust: bool) -> dict:
    """alpha, beta and the unscaled covariance diagonal for one person's trials."""
    X, y = design(d, use_alpha), logit(d["response"])
    k = X.shape[1]
    if len(y) < k + 2 or np.linalg.matrix_rank(X) < k:
        return {}
    if robust:
        b, w = huber_fit(X, y)
    else:
        b, w = np.linalg.lstsq(X, y, rcond=None)[0], np.ones_like(y)
    XtWX = (X * w[:, None]).T @ X
    try:
        v = np.diag(np.linalg.inv(XtWX))
    except np.linalg.LinAlgError:
        return {}
    resid = y - X @ b
    out = {"beta": b[-1], "v_beta": v[-1], "rss": float((w * resid ** 2).sum()), "df": len(y) - k, "n": len(y)}
    if use_alpha:
        out.update(alpha=b[0], v_alpha=v[0])
    return out


def fit_people(d: pd.DataFrame, use_alpha: bool, robust: bool) -> pd.DataFrame:
    rows = []
    for s, g in d.groupby("subject_id"):
        r = person_weights(g, use_alpha, robust)
        if r:
            rows.append({"subject_id": s, **r})
    P = pd.DataFrame(rows)
    if P.empty:
        return P
    # Each person's residual scale, shrunk toward the study's pooled scale (worth PRIOR_DF trials),
    # so a noisy person gets a larger SE without a 6-trial variance estimate deciding it alone.
    sigma2 = P["rss"].sum() / max(P["df"].sum(), 1)
    s2 = (P["rss"] + PRIOR_DF * sigma2) / (P["df"] + PRIOR_DF)
    P["se_beta"] = np.sqrt(P["v_beta"] * s2)
    if use_alpha:
        P["se_alpha"] = np.sqrt(P["v_alpha"] * s2)
    return P


def paule_mandel(est: np.ndarray, se: np.ndarray) -> float:
    """Between-person variance tau^2 by the Paule-Mandel random-effects estimator.

    Solves sum w_i (est_i - mu_w)^2 = n - 1 with w_i = 1 / (se_i^2 + tau^2). People with large SEs get
    little weight, so a few poorly identified, wild per-person fits barely move tau; with equal SEs it
    reduces to the variance of the estimates minus the squared SE.
    """
    def excess(t2):
        w = 1.0 / (se ** 2 + t2)
        mu = np.sum(w * est) / np.sum(w)
        return float(np.sum(w * (est - mu) ** 2)) - (len(est) - 1)
    if excess(0.0) <= 0:
        return 0.0
    hi = max(float(np.var(est)), 1e-6)
    while excess(hi) > 0:
        hi *= 4
    from scipy.optimize import brentq
    return float(brentq(excess, 0.0, hi, xtol=1e-10))


def reliability(est: np.ndarray, se: np.ndarray, n_trials: float) -> dict:
    """Between-person spread and reliability from estimates and their SEs (random-effects model)."""
    keep = np.isfinite(est) & np.isfinite(se)
    unidentified = keep & (se > UNIDENTIFIED * np.median(se[keep]))   # near-collinear designs
    keep &= ~unidentified
    est, se = est[keep], se[keep]
    tau2 = paule_mandel(est, se)
    if tau2 > 0:
        rel = float(np.mean(tau2 / (tau2 + se ** 2)))     # = 1 - mean posterior variance / tau^2
    else:
        rel = 0.0
    err2 = float(np.median(se ** 2))                      # a typical person's squared SE
    classical = tau2 / (tau2 + err2) if tau2 > 0 else 0.0

    def at(n):                                            # classical reliability with n trials
        return tau2 / (tau2 + err2 * n_trials / n) if tau2 > 0 else 0.0

    def need(r):
        return n_trials * err2 * r / (tau2 * (1 - r)) if tau2 > 0 else np.inf

    return {"people": int(keep.sum()), "unidentified": int(unidentified.sum()), "mean": float(np.mean(est)), "tau": float(np.sqrt(tau2)),
            "typical_se": float(np.sqrt(err2)), "reliability": rel, "classical": classical,
            "rel_at_20": at(20), "rel_at_30": at(30), "trials_for_70": need(0.7), "trials_for_80": need(0.8)}


def split_half(d: pd.DataFrame, use_alpha: bool, robust: bool, param: str) -> float:
    """Spearman-Brown stepped-up correlation of the weight from odd and even trials."""
    d = d.sort_values(["subject_id", "trial", "round"])
    half = d.groupby("subject_id").cumcount() % 2
    A, B = fit_people(d[half == 0], use_alpha, robust), fit_people(d[half == 1], use_alpha, robust)
    if A.empty or B.empty:                               # too few trials per half to fit
        return np.nan
    A, B = A.set_index("subject_id"), B.set_index("subject_id")
    j = A.join(B, lsuffix="_a", rsuffix="_b", how="inner")
    if len(j) < 20 or f"{param}_a" not in j:
        return np.nan
    # Spearman's rank correlation, converted to Pearson's under normality: robust to wild fits.
    rho = float(j[f"{param}_a"].rank().corr(j[f"{param}_b"].rank()))
    r = 2 * np.sin(np.pi * rho / 6)
    return 2 * r / (1 + r) if r > -1 else np.nan


def shortcut_flags(d: pd.DataFrame) -> pd.DataFrame:
    """Per trial: is each shortcut answerable here (its answer differs from the others), and taken?"""
    prior, resp, bayes = d["prior"].to_numpy(), d["response"].to_numpy(), d["bayes"].to_numpy()
    ev = 1 / (1 + np.exp(-d["log_lr"].to_numpy()))
    informative = np.abs(d["log_lr"].to_numpy()) > 0.1
    far = lambda a, b: np.abs(a - b) > 0.05
    out = pd.DataFrame(index=d.index)
    out["repeat_ok"] = informative & far(prior, ev) & far(prior, 0.5)
    out["repeat"] = np.abs(resp - prior) <= EXACT
    out["evidence_ok"] = informative & far(ev, prior) & far(ev, 0.5) & far(ev, bayes)
    out["evidence"] = np.abs(resp - ev) <= EXACT
    out["half_ok"] = far(bayes, 0.5) & far(prior, 0.5) & far(ev, 0.5)
    out["half"] = np.abs(resp - 0.5) <= EXACT
    return out


def icc_binary(x: pd.Series, groups: pd.Series) -> float:
    """ANOVA intraclass correlation of a 0/1 indicator within groups."""
    df = pd.DataFrame({"x": x.astype(float), "g": groups})
    sizes = df.groupby("g").size()
    df = df[df["g"].isin(sizes[sizes >= 2].index)]
    k, N = df["g"].nunique(), len(df)
    if k < 10:
        return np.nan
    gm = df.groupby("g")["x"].agg(["mean", "size"])
    grand = df["x"].mean()
    msb = float((gm["size"] * (gm["mean"] - grand) ** 2).sum() / (k - 1))
    msw = float(((df["x"] - df["g"].map(gm["mean"])) ** 2).sum() / (N - k))
    n0 = (N - (gm["size"] ** 2).sum() / N) / (k - 1)
    return (msb - msw) / (msb + (n0 - 1) * msw) if (msb + (n0 - 1) * msw) > 0 else np.nan


def shortcut_trait(d: pd.DataFrame, flags: pd.DataFrame, name: str, P_all: pd.DataFrame,
                   use_alpha: bool, robust: bool) -> dict:
    ok = flags[f"{name}_ok"]
    if ok.sum() < 50:
        return {}
    x, g = flags.loc[ok, name], d.loc[ok, "subject_id"]
    rate = x.groupby(g).mean()
    # split-half reliability of each person's rate
    idx = d.loc[ok].sort_values(["subject_id", "trial", "round"]).index
    half = d.loc[idx].groupby("subject_id").cumcount() % 2
    r = pd.DataFrame({"x": x.loc[idx].astype(float), "g": g.loc[idx], "h": half})
    h = r.groupby(["g", "h"])["x"].mean().unstack()
    h = h.dropna()
    sh = np.nan
    if len(h) >= 20 and h[0].std() > 0 and h[1].std() > 0:
        c = float(np.corrcoef(h[0], h[1])[0, 1])
        sh = 2 * c / (1 + c) if c > -1 else np.nan
    # relation to beta: from all trials, and from trials without this shortcut
    P_wo = fit_people(d[~(ok & flags[name])], use_alpha, robust)
    P_wo = P_wo.set_index("subject_id") if not P_wo.empty else pd.DataFrame({"beta": []})
    j = pd.DataFrame({"rate": rate}).join(P_all.set_index("subject_id")["beta"].rename("beta_all")) \
        .join(P_wo["beta"].rename("beta_without")).dropna()
    clip = lambda s: s.clip(*s.quantile([0.025, 0.975]))
    corr = lambda a, b: float(np.corrcoef(clip(a), clip(b))[0, 1]) if len(a) > 20 and a.std() > 0 else np.nan
    return {"shortcut": name, "trials": int(ok.sum()), "rate": float(x.mean()),
            "people_ever": float((rate > 0).mean()), "icc": icc_binary(x, g), "split_half": sh,
            "r_beta_all": corr(j["rate"], j["beta_all"]), "r_beta_without": corr(j["rate"], j["beta_without"])}


def write_summary(out: Path, rel: pd.DataFrame, sc: pd.DataFrame) -> None:
    f = lambda v, d=2: "–" if not np.isfinite(v) else f"{v:.{d}f}"
    L = ["# Reliability of individual updating weights", "",
         "Per-person weights from regressing reported log-odds on prior log-odds and log LR (no intercept; "
         "Huber regression; reports clipped to 1–99%). β = evidence weight (1 = Bayes, < 1 = conservative), "
         "α = prior weight. τ = between-person SD (Paule-Mandel random-effects estimate, which gives poorly identified people little weight); "
         "SE = a typical person's standard error (median). *Reliability* follows evid-reasoning's "
         "definition, 1 − mean posterior variance / τ²; *split-half* is the Spearman-Brown corrected correlation "
         "of odd- and even-trial estimates (rank correlation converted to Pearson's), and *split-half at 30* steps it up to 30 trials. The model-based figure "
         "assumes the linear fit is right; split-half also counts item differences between halves (different statements, "
         "evidence strengths), so the truth for a new test is probably between the two. Each person's residual scale is shrunk toward the study's (5 trials' worth); "
         "people whose SE is over 5× the study median (near-collinear designs) are left out and counted. Projections assume more trials of the same kind, with SE² ∝ 1/n. "
         "Studies marked † are not used for conclusions (see the note column).", "",
         "## Evidence weight β", "",
         "| study | people | not identified | trials/person | mean β | τ | SE | reliability | split-half | rel. at 20 | rel. at 30 | split-half at 30 | trials for .8 | note |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rel[rel.param == "beta"].itertuples():
        mark = "†" if r.note else ""
        L.append(f"| {r.group}{mark} | {r.people} | {r.unidentified} | {r.trials_per_person:.0f} | {f(r.mean)} | {f(r.tau)} | {f(r.typical_se)} | "
                 f"{f(r.reliability)} | {f(r.split_half)} | {f(r.rel_at_20)} | {f(r.rel_at_30)} | {f(r.split_half_at_30)} | "
                 f"{f(r.trials_for_80, 0)} | {r.note} |")
    L += ["", "## Prior weight α (studies where priors vary within a person)", "",
          "| study | people | mean α | τ | SE | reliability | split-half | rel. at 30 | split-half at 30 | trials for .8 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rel[rel.param == "alpha"].itertuples():
        mark = "†" if r.note else ""
        L.append(f"| {r.group}{mark} | {r.people} | {f(r.mean)} | {f(r.tau)} | {f(r.typical_se)} | {f(r.reliability)} | "
                 f"{f(r.split_half)} | {f(r.rel_at_30)} | {f(r.split_half_at_30)} | {f(r.trials_for_80, 0)} |")
    L += ["", "## Shortcuts as traits", "",
          "On trials where the shortcut's answer differs from the other strategies' answers by more than 5 points. "
          "*ICC*: intraclass correlation of the 0/1 shortcut indicator within people (0 = everyone equally likely). "
          "*r with β*: correlation across people between their shortcut rate and their β from all trials, and from "
          "trials without that shortcut.", "",
          "| study | shortcut | trials | rate | people who ever use it | ICC | split-half | r with β (all trials) | r with β (without it) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in sc.itertuples():
        mark = "†" if r.group in FLAGGED else ""
        L.append(f"| {r.group}{mark} | {r.shortcut} | {r.trials} | {f(r.rate, 3)} | {f(r.people_ever)} | {f(r.icc)} | "
                 f"{f(r.split_half)} | {f(r.r_beta_all)} | {f(r.r_beta_without)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=COMBINED)
    ap.add_argument("--groups", nargs="*")
    ap.add_argument("--min_trials", type=float, default=6, help="median trials per person a study needs")
    ap.add_argument("--ols", action="store_true", help="least squares instead of Huber for the main results")
    ap.add_argument("--out_dir", type=Path, default=OUT)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    robust = not args.ols

    trials = load_trials(args.data)
    per = trials.groupby("group").apply(lambda d: d.groupby("subject_id").size().median())
    groups = args.groups or sorted(per[per >= args.min_trials].index)

    rel_rows, sc_rows, people = [], [], []
    for gname in groups:
        d = trials[trials.group == gname].copy()
        if d["log_lr"].abs().max() < 0.1:
            continue
        use_alpha = bool(d.groupby("subject_id")["prior"].apply(lambda p: logit(p).std()).median() > 0.1)
        P = fit_people(d, use_alpha, robust)
        P_ols = fit_people(d, use_alpha, False) if robust else P
        if len(P) < 30:
            continue
        tpp = float(P["n"].median())
        note = FLAGGED.get(gname, "")
        for param in (["alpha"] if use_alpha else []) + ["beta"]:
            r = reliability(P[param].to_numpy(), P[f"se_{param}"].to_numpy(), tpp)
            sh = split_half(d, use_alpha, robust, param)
            k30 = 30 / tpp                                   # Spearman-Brown to 30 trials
            rel_rows.append({"group": gname, "param": param, "trials_per_person": tpp, **r,
                             "split_half": sh, "split_half_at_30": k30 * sh / (1 + (k30 - 1) * sh),
                             "mean_ols": float(P_ols[param].median()), "note": note})
        flags = shortcut_flags(d)
        for name in ("repeat", "evidence", "half"):
            s = shortcut_trait(d, flags, name, P, use_alpha, robust)
            if s:
                sc_rows.append({"group": gname, **s})
        rates = pd.DataFrame({n: flags.loc[flags[f"{n}_ok"], n].groupby(d["subject_id"]).mean()
                              for n in ("repeat", "evidence", "half")})
        P = P.set_index("subject_id").join(P_ols.set_index("subject_id")[["beta"]].rename(columns={"beta": "beta_ols"}))
        people.append(P.join(rates.add_prefix("rate_")).reset_index().assign(group=gname))
        print(f"{gname}: {len(P)} people, {tpp:.0f} trials each")

    rel, sc = pd.DataFrame(rel_rows), pd.DataFrame(sc_rows)
    rel.to_csv(args.out_dir / "reliability.csv", index=False)
    sc.to_csv(args.out_dir / "shortcuts.csv", index=False)
    pd.concat(people, ignore_index=True).to_csv(args.out_dir / "person_weights.csv", index=False)
    write_summary(args.out_dir, rel, sc)
    print((args.out_dir / "summary.md").read_text())


if __name__ == "__main__":
    main()
