"""Which response-noise family fits people's repeated answers? A held-out repeat test.

Several studies show a person the same prior and the same evidence more than once. Each such (person, prior, evidence)
cell has one true mean answer mu, whatever the updating model, so the cells can be used to compare noise families
without assuming M1-M6: mu is free per cell, integrated over a population distribution on a grid that is estimated
without a shape (nonparametric maximum likelihood, by EM).

Noise families for a fresh answer, given the cell's mean mu and the evidence strength S = |log LR|:
  probnorm   normal on the probability scale, truncated to [0, 1], constant SD      variance ~ [mu(1-mu)]^0
  beta       Beta with constant precision                                           variance ~ [mu(1-mu)]^1
  logitnorm  normal on the log-odds scale, constant SD                              variance ~ [mu(1-mu)]^2
  general    Beta with precision phi0 [mu(1-mu)]^(1-a): variance about [mu(1-mu)]^a / phi0, a fitted
  general+S  as general, with the SD multiplied by exp(c S): noise rising (c > 0) or falling with strength

Every family gets the same answer process around it:
  - copy: with probability rho an answer repeats the person's previous answer to that cell exactly;
  - heaping: each answer is the interval it was rounded to, at a grain of 1, 5 or 10 points with fitted shares
    (a fixed grain of 10 for an 11-point slider);
  - lapse: with probability eps the answer is uniform over 0..100.

The test: people are split into 5 folds. Each family is fitted (noise parameters and the distribution of mu) to the
other 4 folds; in the held-out people, each answer in a repeated cell is predicted from the other answers in its cell,
log p(y_j | y_-j) = log p(cell) - log p(cell without j). Scores are summed per person, so differences between families
get a paired SE over people. `--check` reruns the test on answers simulated from each named family's fit, with the
same people, cells and strengths, to see whether the test picks the family that generated them.

Run:
    uv run python -I scripts/noise_family_repeats.py            (all studies; a few minutes on 12 workers)
    uv run python -I scripts/noise_family_repeats.py --check    (adds the simulation check)
    uv run python -I scripts/noise_family_repeats.py --report   (rewrite summary.md from the saved CSVs)
Output: results/probability_updating/noise_family/
"""

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betainc, expit, logit, logsumexp, ndtr

DATA = Path("data/processed/all_datasets.csv.gz")
OUT = Path("results/probability_updating/noise_family")

# study -> (label, fixed grain or None for heaped whole-percent answers)
STUDIES = {
    ("augenblick2025", "1a"): ("Augenblick 1a", None),
    ("augenblick2025", "1b"): ("Augenblick 1b", None),
    ("enke_graeber2023", "A_beliefs"): ("Enke & Graeber A", None),
    ("enke_graeber2023", "B_beliefs"): ("Enke & Graeber B", None),
    ("xie_hayes2022", "expt3"): ("Xie & Hayes 3 (11-point slider)", 10),
}
FAMILIES = ["probnorm", "beta", "logitnorm", "general", "general+S"]
NAMED = FAMILIES[:3]
EXPONENT = {"probnorm": 0.0, "beta": 1.0, "logitnorm": 2.0}
GRAINS = (1, 5, 10)
N_FOLDS = 5
MU = expit(np.linspace(logit(0.003), logit(0.997), 120))   # grid for a cell's mean answer
VALUES = np.arange(101)
MAX_STRENGTHS = 12
A_LO, A_HI = -1.0, 5.0   # range of the fitted variance exponent a


# ---------------------------------------------------------------------------------------------------- data

class Cells:
    """Repeated cells of one study: answers (whole percent) in trial order, padded to the longest cell."""

    def __init__(self, y, s_idx, n, person, strengths, grain):
        self.y, self.s_idx, self.n, self.person = y, s_idx, n, person
        self.strengths, self.grain = strengths, grain

    def subset(self, keep):
        return Cells(self.y[keep], self.s_idx[keep], self.n[keep], self.person[keep], self.strengths, self.grain)


def load(study, grain):
    d = pd.read_csv(DATA, usecols=["dataset", "study", "subject_id", "trial", "round", "prior_objective", "log_lr",
                                   "posterior_reported"])
    d = d[(d["dataset"] == study[0]) & (d["study"] == study[1]) & (d["round"] == 0)]
    d = d.dropna(subset=["prior_objective", "log_lr", "posterior_reported"])
    d = d[np.isfinite(d["log_lr"])]
    return cells_from_frame(d, grain)


def cells_from_frame(d, grain):
    d = d.assign(p=d["prior_objective"].round(3), s=d["log_lr"].abs().round(3), l=d["log_lr"].round(3),
                 v=(d["posterior_reported"].clip(0, 1) * 100).round().astype(int))
    if grain:
        d["v"] = (d["v"] / grain).round().astype(int) * grain
    if d["s"].nunique() > MAX_STRENGTHS:   # the strength model is evaluated at bin medians, for speed
        bins = pd.qcut(d["s"], MAX_STRENGTHS, duplicates="drop")
        d["s"] = d.groupby(bins, observed=True)["s"].transform("median").round(3)
    d = d.sort_values(["subject_id", "trial"], kind="stable")
    groups = [g for _, g in d.groupby(["subject_id", "p", "l"], sort=False) if len(g) >= 2]
    k = max(len(g) for g in groups)
    strengths = np.array(sorted(d["s"].unique()))
    y = np.full((len(groups), k), -1)
    for i, g in enumerate(groups):
        y[i, :len(g)] = g["v"].to_numpy()
    s_idx = np.array([np.searchsorted(strengths, g["s"].iloc[0]) for g in groups])
    n = np.array([len(g) for g in groups])
    person = np.array([g["subject_id"].iloc[0] for g in groups])
    return Cells(y, s_idx, n, person, strengths, grain)


# ---------------------------------------------------------------------------------------------------- noise families

def n_noise(family):
    return {"probnorm": 1, "beta": 1, "logitnorm": 1, "general": 2, "general+S": 3}[family]


def cdf(family, theta, x, s):
    """P(fresh answer <= x) for x in [0, 1] (shape B), at every grid mean (M) and strength s: returns B x M."""
    x = np.clip(x, 0, 1)[:, None]
    mu = MU[None, :]
    if family == "probnorm":
        sd = np.exp(theta[0])
        lo, hi = ndtr(-mu / sd), ndtr((1 - mu) / sd)
        return np.clip((ndtr((x - mu) / sd) - lo) / np.maximum(hi - lo, 1e-300), 0, 1)
    if family == "logitnorm":
        sd = np.exp(theta[0])
        with np.errstate(divide="ignore"):
            z = (logit(x) - logit(mu)) / sd
        return ndtr(z)
    if family == "beta":
        phi = np.exp(theta[0]) * np.ones_like(mu)
    else:
        a = exponent(theta)
        c = theta[2] if family == "general+S" else 0.0
        phi = np.exp(theta[0]) * (mu * (1 - mu)) ** (1 - a) * np.exp(-2 * c * s)
    phi = np.clip(phi, 0.05, 1e6)
    return betainc(mu * phi, (1 - mu) * phi, x)


def exponent(theta):
    return A_LO + (A_HI - A_LO) * expit(theta[1])


def value_probs(family, theta, s, h, eps, grain):
    """P(reported value = v) for v = 0..100 (101 x M), with heaping shares h over GRAINS (or a fixed grain) and lapse."""
    grains = (grain,) if grain else GRAINS
    shares = (1.0,) if grain else h
    p = np.zeros((101, len(MU)))
    for g, share in zip(grains, shares):
        on = VALUES[VALUES % g == 0]
        edges = np.concatenate([[0], (on[:-1] + g / 2), [100]]) / 100
        f = cdf(family, theta, edges, s)
        p[on] += share * np.diff(f, axis=0)
    p = np.clip(p, 0, None)
    if grain:
        support = VALUES % grain == 0
        p[support] = (1 - eps) * p[support] + eps / support.sum()
    else:
        p = (1 - eps) * p + eps / 101
    return p


def unpack(family, raw, grain):
    k = n_noise(family)
    theta = raw[:k]
    rho = expit(raw[k])
    eps = 0.2 * expit(raw[k + 1])
    h = None
    if not grain:
        z = np.r_[0, raw[k + 2:k + 4]]
        h = np.exp(z - z.max())
        h /= h.sum()
    return theta, rho, eps, h


def start(family, grain):
    theta = {"probnorm": [np.log(0.1)], "beta": [np.log(20)], "logitnorm": [np.log(0.8)],
             "general": [np.log(20), logit((1 - A_LO) / (A_HI - A_LO))],
             "general+S": [np.log(20), logit((1 - A_LO) / (A_HI - A_LO)), 0.0]}[family]
    rest = [logit(0.3), logit(0.05)] + ([] if grain else [np.log(0.3 / 0.45), np.log(0.25 / 0.45)])
    return np.array(theta + rest, float)


def starts(family, grain):
    """Several starting points: a at 0, 1, 2 and 3 for the general families; two answer-process starts otherwise."""
    base = start(family, grain)
    k = n_noise(family)
    if family in ("general", "general+S"):
        out = []
        for a in (0.0, 1.0, 2.0, 3.0):
            raw = base.copy()
            raw[0] = np.log(20 / 0.25 ** (1 - a))          # about the same spread at 50% whatever a is
            raw[1] = logit((a - A_LO) / (A_HI - A_LO))
            out.append(raw)
        return out
    other = base.copy()
    other[k], other[k + 1] = logit(0.05), logit(0.01 / 0.2)
    return [base, other]


# ---------------------------------------------------------------------------------------------------- likelihood

def cell_loglik(family, raw, cells):
    """log p(answers of each cell | mu) at every grid mean: C x M."""
    theta, rho, eps, h = unpack(family, raw, cells.grain)
    by_s = family == "general+S"
    tables = [value_probs(family, theta, s, h, eps, cells.grain) for s in (cells.strengths if by_s else [0.0])]
    tab = np.stack(tables)                                    # S x 101 x M
    si = cells.s_idx if by_s else np.zeros_like(cells.s_idx)
    out = np.zeros((len(cells.n), len(MU)))
    for t in range(cells.y.shape[1]):
        live = cells.y[:, t] >= 0
        p = tab[si[live], cells.y[live, t]]                   # live x M
        if t > 0:
            same = (cells.y[live, t] == cells.y[live, t - 1])[:, None]
            p = rho * same + (1 - rho) * p
        out[live] += np.log(np.maximum(p, 1e-300))
    return out


def em_weights(ll, w, iters):
    for _ in range(iters):
        post = ll + np.log(w)[None, :]
        post = np.exp(post - logsumexp(post, axis=1, keepdims=True))
        w = np.maximum(post.mean(0), 1e-12)
        w /= w.sum()
    return w


def fit(family, cells, raw0=None):
    """Best of several starts; see fit_from."""
    best = None
    for raw in ([raw0] if raw0 is not None else starts(family, cells.grain)):
        out = fit_from(family, cells, raw)
        if best is None or out[2] < best[2]:
            best = out
    return best


def fit_from(family, cells, raw, rounds=30, tol=0.01):
    """Alternate: noise parameters by Nelder-Mead with the distribution of mu held fixed, then that distribution
    by EM. Each step can only lower the negative log likelihood, so the optimizer never chases a moving target."""
    def total(ll, w):
        return -logsumexp(ll + np.log(w), axis=1).sum()

    ll = cell_loglik(family, raw, cells)
    w = em_weights(ll, np.full(len(MU), 1 / len(MU)), 200)
    cur = total(ll, w)
    for _ in range(rounds):
        logw = np.log(w)

        def nll(r):
            l = cell_loglik(family, r, cells)
            if not np.all(np.isfinite(l)):
                return 1e12
            out = -logsumexp(l + logw, axis=1).sum()
            return out if np.isfinite(out) else 1e12

        res = minimize(nll, raw, method="Nelder-Mead",
                       options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-4, "adaptive": True})
        if res.fun < nll(raw):
            raw = res.x
        ll = cell_loglik(family, raw, cells)
        w = em_weights(ll, w, 100)
        new = total(ll, w)
        done = cur - new < tol
        cur = new
        if done:
            break
    return raw, w, cur


def loo_scores(family, raw, w, cells):
    """Sum over each cell's answers of log p(y_j | other answers in the cell), per cell."""
    full = logsumexp(cell_loglik(family, raw, cells) + np.log(w), axis=1)
    out = np.zeros(len(cells.n))
    for j in range(cells.y.shape[1]):
        has = cells.n > j
        y = cells.y[has].copy()
        y[:, j:-1] = y[:, j + 1:]
        y[:, -1] = -1
        rest = Cells(y, cells.s_idx[has], cells.n[has] - 1, cells.person[has], cells.strengths, cells.grain)
        out[has] += full[has] - logsumexp(cell_loglik(family, raw, rest) + np.log(w), axis=1)
    return out


def folds(cells, seed=1):
    people = np.unique(cells.person)
    rng = np.random.default_rng(seed)
    f = dict(zip(rng.permutation(people), np.arange(len(people)) % N_FOLDS))
    return np.array([f[p] for p in cells.person])


# ---------------------------------------------------------------------------------------------------- jobs

def _cv_job(args):
    label, family, cells, fold_of, k = args
    train, test = cells.subset(fold_of != k), cells.subset(fold_of == k)
    raw, w, _ = fit(family, train)
    sc = loo_scores(family, raw, w, test)
    assert np.all(np.isfinite(sc)), f"non-finite held-out score: {label} {family} fold {k}"
    return pd.DataFrame({"study": label, "family": family, "fold": k, "person": test.person, "score": sc,
                         "answers": test.n})


def _full_job(args):
    label, family, cells = args
    raw, w, nll = fit(family, cells)
    theta, rho, eps, h = unpack(family, raw, cells.grain)
    row = {"study": label, "family": family, "nll": nll, "params": len(raw) + len(MU) - 1, "copy": rho,
           "lapse": eps, "heap_1": np.nan if h is None else h[0], "heap_5": np.nan if h is None else h[1],
           "heap_10": np.nan if h is None else h[2], "a": EXPONENT.get(family, np.nan), "c": 0.0,
           "sd_at_50": sd_at_50(family, theta)}
    if family in ("general", "general+S"):
        row["a"] = exponent(theta)
    if family == "general+S":
        row["c"] = theta[2]
    return row, (label, family, raw, w)


def sd_at_50(family, theta):
    """SD of a fresh answer whose cell mean is 50% (S = 0), on the probability scale."""
    if family == "probnorm":
        sd = np.exp(theta[0])
        x = np.linspace(0, 1, 2001)
        dens = np.exp(-0.5 * ((x - 0.5) / sd) ** 2)
        dens /= dens.sum()
        return float(np.sqrt((dens * (x - 0.5) ** 2).sum()))
    if family == "logitnorm":
        z = np.random.default_rng(0).standard_normal(200000) * np.exp(theta[0])
        return float(expit(z).std())
    phi = np.exp(theta[0]) * (0.25 ** (1 - exponent(theta)) if family not in ("beta",) else 1)
    return float(np.sqrt(0.25 / (1 + phi)))


# ---------------------------------------------------------------------------------------------------- simulation check

def simulate(family, raw, w, cells, rng):
    """New answers for the same cells (people, strengths, number of answers), from a fitted named family."""
    theta, rho, eps, h = unpack(family, raw, cells.grain)
    grains = (cells.grain,) if cells.grain else GRAINS
    shares = (1.0,) if cells.grain else h
    y = np.full_like(cells.y, -1)
    mu_i = rng.choice(len(MU), size=len(cells.n), p=w)
    for i, (m, nn) in enumerate(zip(mu_i, cells.n)):
        mu = MU[m]
        for t in range(nn):
            if t > 0 and rng.random() < rho:
                y[i, t] = y[i, t - 1]
                continue
            g = grains[rng.choice(len(grains), p=shares)]
            if rng.random() < eps:
                v = rng.choice(VALUES[VALUES % g == 0])
            else:
                x = draw(family, theta, mu, rng)
                v = int(np.clip(np.round(x * 100 / g) * g, 0, 100))
            y[i, t] = v
    return Cells(y, cells.s_idx, cells.n, cells.person, cells.strengths, cells.grain)


def draw(family, theta, mu, rng):
    if family == "probnorm":
        sd = np.exp(theta[0])
        while True:
            x = rng.normal(mu, sd)
            if 0 <= x <= 1:
                return x
    if family == "logitnorm":
        return expit(rng.normal(logit(mu), np.exp(theta[0])))
    phi = np.exp(theta[0])
    return rng.beta(mu * phi, (1 - mu) * phi)


# ---------------------------------------------------------------------------------------------------- tables

def compare(scores):
    """Per study: mean log score per held-out answer, and each family's paired difference from the best named one."""
    per = scores.groupby(["study", "family", "person"])[["score", "answers"]].sum().reset_index()
    rows = []
    for study, g in per.groupby("study", sort=False):
        wide = g.pivot(index="person", columns="family", values="score")
        answers = g.groupby("person")["answers"].first()
        total = answers.sum()
        best = max(NAMED, key=lambda f: wide[f].sum())
        for f in FAMILIES:
            diff = wide[f] - wide[best]
            rows.append({"study": study, "family": f, "people": len(wide), "answers": int(total),
                         "score_per_answer": wide[f].sum() / total, "diff_vs_best_named": diff.sum(),
                         "diff_se": diff.std(ddof=1) * np.sqrt(len(diff)), "best_named": best})
    return pd.DataFrame(rows)


def fmt(x, d=2):
    return "" if pd.isna(x) else f"{x:.{d}f}"


def write_summary(cmp, params, check=None):
    lines = [
        "# Which response-noise family fits people's repeated answers?", "",
        "Held-out repeat test (`scripts/noise_family_repeats.py`). In each study, a cell is one person shown the same "
        "prior and evidence more than once. The cell's mean answer is free (integrated over a population distribution "
        "estimated without a shape), so no updating model is assumed. Every family has the same answer process around "
        "it: exact copies of the previous answer to the cell, heaping on 1, 5 or 10 points (answers scored as the "
        "interval they were rounded to), and lapses. Families are fitted to 4 of 5 folds of people and score the "
        "held-out people's answers, each predicted from the other answers in its cell. Differences are in log score "
        "summed over held-out answers, with a paired SE over people; positive means better than the best of the "
        "three named families.", "",
        "Exponent a: the variance of an answer is about [mu(1-mu)]^a. Probability-scale normal is a = 0, Beta a = 1, "
        "logit-normal a = 2. c: the SD is multiplied by exp(c S), S = |log LR|.", "",
        "## Held-out scores", "",
        "| study | people | answers | family | log score per answer | difference from best named (SE) |",
        "|---|---|---|---|---|---|",
    ]
    for _, r in cmp.iterrows():
        lines.append(f"| {r.study} | {r.people} | {r.answers} | {r.family} | {r.score_per_answer:.3f} | "
                     f"{r.diff_vs_best_named:+.1f} ({r.diff_se:.1f}) |")
    lines += ["", "## Fitted to all people", "",
              "| study | family | a | c | SD at 50% | copy | lapse | heaped 1 / 5 / 10 |", "|---|---|---|---|---|---|---|---|"]
    for _, r in params.iterrows():
        heap = "fixed 10" if pd.isna(r.heap_1) else f"{r.heap_1:.2f} / {r.heap_5:.2f} / {r.heap_10:.2f}"
        lines.append(f"| {r.study} | {r.family} | {fmt(r.a)} | {fmt(r.c)} | {fmt(r.sd_at_50, 3)} | {r["copy"]:.2f} | "
                     f"{r.lapse:.3f} | {heap} |")
    if check is not None:
        lines += ["", "## Simulation check", "",
                  "Answers simulated from each named family's fit to that study (same people, cells and strengths), "
                  "then put through the same test. Correct means the test's best named family is the one that "
                  "generated the answers.", "",
                  "| study | generated by | best named family | runner-up's deficit (SE) | general: a | general+S: c |",
                  "|---|---|---|---|---|---|"]
        for _, r in check.iterrows():
            lines.append(f"| {r.study} | {r.generating} | {r.best_named} | {r.margin:.1f} ({r.margin_se:.1f}) | "
                         f"{fmt(r.a)} | {fmt(r.c)} |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / 'summary.md'}")


# ---------------------------------------------------------------------------------------------------- main

def run_test(datasets, workers):
    """datasets: label -> Cells. Returns per-person scores and full-data fits."""
    jobs = []
    for label, cells in datasets.items():
        fold_of = folds(cells)
        jobs += [(label, f, cells, fold_of, k) for f in FAMILIES for k in range(N_FOLDS)]
    full = [(label, f, cells) for label, cells in datasets.items() for f in FAMILIES]
    with Pool(workers) as pool:
        scores = pd.concat(pool.map(_cv_job, jobs, chunksize=1))
        fits = pool.map(_full_job, full, chunksize=1)
    return scores, fits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.report:
        datasets = {label: load(study, grain) for study, (label, grain) in STUDIES.items()}
        for label, c in datasets.items():
            print(f"{label}: {len(c.n)} cells, {c.n.sum()} answers, {len(np.unique(c.person))} people")
        scores, fits = run_test(datasets, args.workers)
        cmp = compare(scores)
        params = pd.DataFrame([r for r, _ in fits])
        cmp.to_csv(OUT / "scores.csv", index=False)
        params.to_csv(OUT / "params.csv", index=False)
        if args.check:
            rng = np.random.default_rng(20261210)
            fitted = {(lab, fam): (raw, w) for _, (lab, fam, raw, w) in fits}
            sims = {}
            for label, cells in datasets.items():
                for fam in NAMED:
                    raw, w = fitted[(label, fam)]
                    sims[f"{label}|{fam}"] = simulate(fam, raw, w, cells, rng)
            s_scores, s_fits = run_test(sims, args.workers)
            s_cmp = compare(s_scores)
            s_par = pd.DataFrame([r for r, _ in s_fits])
            rows = []
            for key, g in s_cmp.groupby("study", sort=False):
                label, gen = key.split("|")
                named = g[g.family.isin(NAMED)].sort_values("diff_vs_best_named", ascending=False)
                p = s_par[s_par.study == key].set_index("family")
                rows.append({"study": label, "generating": gen, "best_named": named.family.iloc[0],
                             "margin": -named.diff_vs_best_named.iloc[1], "margin_se": named.diff_se.iloc[1],
                             "a": p.loc["general", "a"], "c": p.loc["general+S", "c"]})
            pd.DataFrame(rows).to_csv(OUT / "check.csv", index=False)
    cmp = pd.read_csv(OUT / "scores.csv")
    params = pd.read_csv(OUT / "params.csv")
    check = pd.read_csv(OUT / "check.csv") if (OUT / "check.csv").exists() else None
    write_summary(cmp, params, check)


if __name__ == "__main__":
    main()
