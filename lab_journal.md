# Lab journal: probability updating with autocog

**Question.** When people update probabilities, is the distortion of their reports a *bias applied at decision time* (e.g., misweighting prior and evidence in log-odds) or a by-product of *noisy sampling* (e.g., the Bayesian sampler)?

**Plan.**
1. Compare existing theories on belief-updating datasets.
2. Use autocog's adversarial loop to propose experiments that separate the theories.
3. Revise the theories based on what those experiments show.

---

## 2026-11-16: Data collection

We targeted 9 public belief-updating datasets and downloaded 7 of them into `data/raw/`. Raw data is git-ignored; [data/README.md](data/README.md) lists sources and re-download commands.

| Dataset | Paper | Notes |
|---|---|---|
| hill2017 | Hill (2017), *Learning Together Slowly* | political facts and ego-relevant updating |
| tappin2020 | Tappin, Pennycook & Rand (2020), *Bayesian or Biased?* | political facts, S1/S2/control |
| buser2018 | Buser, Gerhards & van der Weele (2018) | ego-relevant feedback |
| augenblick2025 | Augenblick, Lazarus & Thaler (2025), *Overinference from Weak Signals* | abstract urn tasks, Exp 1a/1b/2 |
| enke_graeber2023 | Enke & Graeber (2023), *Cognitive Uncertainty* | abstract urn tasks, A/B experiments |
| xie_hayes2022 | Xie & Hayes (2022), *Sensitivity to Evidential Dependencies* | 3 experiments |
| howe2022 | Howe et al. (2022), *Base rate neglect and conservatism* | 3 experiments |

**Still missing; both need a manual download:**
- **Möbius et al. (2022).** The INFORMS terms limit use to replication, so we should email the authors before using it for model comparison.
- **Loibl & Leuders (2025).** Needs a PsychArchives login.

## 2026-11-19: Shared trial-level format (commit `e5d6cabe`)

- The scripts in `scripts/convert_data/` convert each dataset to one schema ([data/processed/SCHEMA.md](data/processed/SCHEMA.md)), with one row per elicited probability. Each row records:
  - provenance, subject, item and condition;
  - the prior, which is either objective or reported;
  - the evidence likelihoods;
  - the reported posterior and the Bayesian posterior.
- The combined file is `data/processed/all_datasets.csv.gz`: **98,656 rows, 8,623 subjects, 18 studies**.
- We kept the authors' exclusion criteria as flags and dropped no rows.
- Each dataset has caveats in `data/processed/notes/<dataset>.md`. Coverage is in [data/processed/summary.csv](data/processed/summary.csv).
- **Two kinds of studies:**
  - Urn and abstract studies give an objective prior, so the Bayesian posterior is known.
  - Political-fact and ego studies (Hill, Tappin, Buser) only have a reported prior, so the "Bayesian" benchmark is computed from what each subject said their prior was.
- How closely reported posteriors track Bayes varies widely: r ≈ 0.8 in Augenblick 1b but r ≈ 0 in Howe Exp 3.

## 2026-11-19: Theories and model comparison (commit `ae1b542c`)

**New autocog domain** in `src/probability_updating/`. It has three parts:
- a data loader;
- `ProbabilityUpdatingExperiment`, the experiment class the autocog loop uses;
- a maximum-likelihood fitter scored by cross-validation that holds out whole subjects.

**10 theories** in `theories/probability_updating/`. Each combines a *mean rule* with a *noise type*. Nine theories fill a 3 × 3 grid of these factors; `weak_strong_evidence` adds a fourth mean rule.

| mean rule ↓ / noise → | log-odds Gaussian | probability Gaussian | binomial sampling |
|---|---|---|---|
| Bayes | bayes_noise | bayes_prob_noise | bayes_sampler |
| log-odds weighting, i.e. a linear-in-log-odds (LLO) bias (α prior, β evidence) | llo_bias | llo_prob_noise | llo_sampler |
| compression toward 50% | compression_logodds_noise | linear_compression | bayesian_sampler (Beta(b,b) correction) |
| weak/strong evidence (concave in the log likelihood ratio, \|LLR\|^γ) | weak_strong_evidence | | |

**Every theory has a lapse rate ε.**

**All theories share one reporting stage:**
- Responses use each study's own response scale.
- A fitted fraction of responses is rounded to multiples of 10 or 5. The median rates across studies are about 13% and 10%.

Without this stage, a theory could win simply by putting probability mass on round numbers.

**Results** are in [results/probability_updating/comparison/summary.md](results/probability_updating/comparison/summary.md). Scores are cross-validated negative log-likelihood (NLL) per trial, fitted separately for each study.

**No single theory wins everywhere.** Number of studies won, out of 18:

| Theory | Studies won |
|---|---|
| weak_strong_evidence | 6 |
| llo_sampler | 5 |
| bayesian_sampler | 2 |
| llo_prob_noise | 2 |
| llo_bias | 1 |
| linear_compression | 1 |
| compression_logodds_noise | 1 |
| Bayes-mean theories | 0 |

**Noise type**, taking the best theory with each noise type in each study:

| Noise type | Studies won | Summed loss vs. best (NLL/trial) |
|---|---|---|
| log-odds Gaussian | 8 | **0.228** |
| sampling | 7 | 0.623 |
| probability Gaussian | 3 | 1.071 |

- When sampling loses, it loses by more than log-odds noise does.
- Sampling wins Tappin (all three studies), Buser, Augenblick 1b, Howe 3 and Xie & Hayes 3.
- Log-odds noise wins Enke & Graeber, Hill, Howe 1–2 and Xie & Hayes 2.

**Mean rule:**

| Mean rule | Studies won | Summed loss vs. best (NLL/trial) |
|---|---|---|
| log-odds weighting | 8 | **0.212** |
| weak/strong | 6 | 0.345 |
| compression | 4 | 1.221 |
| Bayes | 0 | 3.069 |

The Bayes mean rule is clearly worst.

**Takeaway.** The mean is clearly distorted: log-odds weighting fits better than compression, and pure Bayes is ruled out. The noise question splits by study. Sampling wins in the political-fact and ego studies; log-odds noise wins in many of the urn studies. The existing designs don't settle it, which motivates designing new experiments.

## 2026-11-24: Adversarial experiment design (commit `c744c761`)

**Wiring.** The theories are now connected to autocog's propose → simulate → test loop through the entry point [main_probability_updating.py](main_probability_updating.py). In each round:
1. An LLM proposes an experiment (the cells of priors and evidence).
2. It then proposes a metric.
3. Both theories are simulated.
4. A Welch t-test at n = 25 subjects with α = .01 decides whether the metric separates the two theories.

There are two modes:
- **Design-only (`--design_only`):** proposes and scores designs only.
- **Full loop (`--ground_truth`):** treats one theory as the "true" subjects, then runs an arbiter and an improver or generator that revise the theories.

**Calibration** (`src/probability_updating/calibrate.py`):
- The theory YAMLs declare wide ranges because they double as fitting bounds. Drawing simulated subjects uniformly from those ranges would let every theory predict almost anything.
- So for simulation, each parameter range is narrowed to the 10th–90th percentile of that theory's per-study estimates. For example:
  - llo_bias: α ∈ [0.73, 1.02], β ∈ [0.14, 0.79];
  - llo_sampler: N ∈ [10, 200].
- The fitted rounding rates are applied inside the simulated experiment, so LLM-written theories get them too.

**Default comparison:** `llo_bias` (decision-time bias) vs. `llo_sampler` (the same mean rule with sampling noise). Within the grid, this pair isolates the noise question.

**Infrastructure fixes:**
- OpenRouter support for Claude Opus 5.5. We dropped the fp8 quantization pin and the `temperature` parameter for first-party models; with either, requests failed with a 404.
- 41 domain tests pass, including end-to-end loop tests with a mocked LLM.

**Runs so far: no complete design yet.**
- **Reasoning effort "max":** the model used up its full reasoning-token budget three times while writing the metric. Opus's first experiment proposal did succeed:
  - **Design:** 20 cells crossing priors .05/.2/.5/.8/.95 with a single draw from 9:1, 99:1 and 50:50 urns.
  - **What it targets:** how the spread of responses, and the share of answers at exactly 0% or 100%, change at extreme posteriors. That is where binomial sampling noise (variance vanishes near the ends) and log-odds noise differ most.
  - **Not saved:** no metric for it got written, so the design was never scored.
- **Reasoning effort "high":** the OpenRouter key ran out of credit on the first call.

## 2026-11-24: Which studies does each theory win, and why?

We compared the studies each theory wins with (a) the paper that proposed the theory and (b) the design features of the studies. The features were computed from `data/processed/all_datasets.csv.gz` and the parameters from `fits.csv`.

**No theory wins the studies from its own paper.** Two of them swap datasets.

| Theory | Proposed in | Its own paper's studies | Where it wins |
|---|---|---|---|
| `weak_strong_evidence` | Augenblick, Lazarus & Thaler 2025 | loses all 3 (by .075, .014, .031 NLL/trial) | Enke & Graeber (all 3), Hill exp2, Howe 1–2 |
| `linear_compression` (cognitive uncertainty) | Enke & Graeber 2023 | loses all 3 (by .12–.39 NLL/trial) | Augenblick 1a |
| `llo_bias` (Grether-style log-odds regression) | used for the main analysis in Buser, Hill and Tappin | wins Hill exp1 only, and it is tied there | Hill exp1 |
| `bayesian_sampler` | Zhu, Sanborn & Chater 2020 (not in our data) | — | Augenblick 1b, Howe 3 |

- **Augenblick's model fits Enke & Graeber's data.** Enke & Graeber's evidence spans a wide range of strengths (|log likelihood ratio| up to 11–12), so the curvature γ is identifiable. It comes out at 0.44–0.66 in all three studies: overreaction to weak evidence and underreaction to strong evidence, as Augenblick et al. propose.
- **Augenblick's data favors noise on the probability scale.** All three Augenblick studies go to models whose noise is Gaussian on the probability scale, or to models that behave like that. Their responses are precise (noise SD 3–7 points) and heavily rounded: 43–44% of answers are multiples of 10 in 1a and 1b.
- **Buser and Tappin get the log-odds weighting their papers used.** The mean is the one from their papers' regressions, but they prefer *sampling* noise over the log-odds Gaussian noise that an OLS regression on log-odds implies.

**What the winners have in common: the response format matters more than the topic or the paper.**

1. **Real sampling wins: `llo_sampler` with a small number of samples.** It wins Tappin S1, S2 and control, Buser, and Xie & Hayes 3, with N ≈ 8–55 samples.
   - **Shared feature: many answers of exactly 0% or 100%** (5–27%, compared with under 1% in Augenblick and most of Enke & Graeber). A small-N sampler predicts these as point masses.
   - **Tappin and Buser also both use subject-reported priors** on political or ego topics.
   - **Xie & Hayes 1 and 3 use an 11-point scale (0–10).** That coarse discreteness also suits sampling: in expt1 the sampler is within .0002 of the winner.
2. **Log-odds noise wins: Enke & Graeber, Xie & Hayes 2.**
   - **Xie & Hayes 2 is the clearest case.** It is the only study whose slider is laid out in odds steps. Its winner, `compression_logodds_noise`, has log-odds noise, so noise shaped like the response scale fits best.
   - **Enke & Graeber pose many items, each with an objective prior,** and very strong evidence. Log-odds noise handles the far tails of that evidence range.
3. **Probability-scale noise wins: Augenblick 1a, 1b and 2, Xie & Hayes 1.**
   - All give objective priors, mostly near 50%, and use precise response formats (boxes that sum to 100, or sliders).

**Wins that aren't evidence for any mechanism:**
- **Hill exp1 and exp2.** The winning fits give almost zero weight to the evidence (β ≈ 0.005), hit the lower bound on noise (σ = 0.05), and set the lapse rate at 43–50%. That describes "most people repeat their own (often extreme) prior; the rest answer at random." It is about people not updating, not about bias versus sampling.
- **Howe 1–3.** One trial per subject, the answer is the mean of a reported distribution, and there are only 300–600 trials. The top 3–4 theories are tied to the fourth decimal.
- **Augenblick 1b's "sampling" win.** The sampler hits the upper bound N = 200, where sampling noise is negligible, so this is probability-Gaussian noise under another name.

**Implication for design.** The noise type seems to track the response format. Two design dimensions follow:
- Vary the response scale (percent, odds, a coarse 0–10 scale) within subjects on the same items.
- Measure how answers pile up at 0% and 100% as the posterior moves toward the ends of the scale.

Opus's one surviving design proposal already targets the second.

**Caveats.**
- Each study is fitted with pooled parameters.
- Several margins are tiny.
- Hill's and Howe's wins should be left out of any "who wins where" tally.

## 2026-11-26: First design round (Opus 5.5, `llo_bias` vs `llo_sampler`)

Results are in `results/probability_updating/autocog/design_llo_bias_vs_llo_sampler_anthropic-claude-opus-5.5_run1/designs.md`. The run used reasoning effort "high" via OpenRouter, with 50 simulated subjects per theory. The first metric each side proposed passed the test (Welch p < .01 at N = 25 subjects per theory).

| Proposed by | Design (12 cells × 5 reps) | Metric | llo_bias | llo_sampler | p |
|---|---|---|---|---|---|
| `llo_bias` | mixes near-50%, conflict, extreme-prior and pure-prior cells | prior weight α estimated from median log-odds in prior-dominated cells | 0.77 | 1.00 | .0007 |
| `llo_sampler` | pure-prior cells (.15/.3/.7/.85, uninformative evidence), evidence-only cells at prior .5, conflict cells | median folded (report − prior) in the pure-prior cells | −0.05 | +0.03 | .00005 |

**Problem: both accepted metrics separate the theories by the prior weight α, not by the noise mechanism.**
- The two theories have the same mean rule, but their calibrated α ranges differ:
  - llo_bias: [0.73, 1.02];
  - llo_sampler: [0.77, 1.94].
- The upper tail of llo_sampler's range comes from fits where α is unidentified or at its bound:
  - Augenblick 1a, where every prior is 50%, so α = 1.5 is unconstrained;
  - Howe 1 and 3, with α ≈ 3 on 300–600 one-shot trials.
- So the "distinguishing" experiment tests a calibration artifact: does the prior get over-weighted? That is not the question of bias vs. sampling.

**The design rationales do target the right signatures, but the metrics didn't use them.** Those signatures are:
- how the spread of reports changes with how extreme the belief is: constant spread in log-odds vs. binomial spread;
- answers piling up at 0% and 100%;
- whether averaging pulls the mean toward 50%.

The LLMs went for the easiest t-test win.

**Fix before the next round** (open items, item 1).

## 2026-11-26: Calibration fix and second design round

**Calibration change** in `calibrate.py`, now the default in `main_probability_updating.py`:
- **Unidentified estimates are dropped** before calibrating. These are estimates of how the belief is formed that a study could not pin down:
  - α where the prior never varies: Augenblick 1a, Howe 1 and 3;
  - β where the evidence never varies: Tappin control, Howe 3;
  - γ with fewer than 3 evidence strengths;
  - any of these sitting on the fitting bound.
- **Shared parameters get one range.** Parameters declared by both seed theories are calibrated from their pooled estimates, giving one range:
  - α ∈ [0.73, 1.04];
  - β ∈ [0.12, 0.88];
  - ε (lapse rate) shared too.
- The old behaviour is available with `--keep_unidentified` and `--no_shared_params`.

**Round 2 results** are in `.../design_llo_bias_vs_llo_sampler_anthropic-claude-opus-5.5_run2/designs.md`. The run made 4 Opus calls, and the first metric each side proposed passed the test.

| Proposed by | Design | Metric | llo_bias | llo_sampler | p |
|---|---|---|---|---|---|
| `llo_bias` | 12 cells × 5 reps; priors .03–.97 crossed with single signals, log LR −2.9 to +3.9; zero-evidence cells at 3 priors | per-subject slope of log(within-cell trimmed range) on log(m(1−m)) | 0.45 | 0.19 | .0024 |
| `llo_sampler` | 10 cells × 6 reps; a 50%/no-evidence anchor cell plus extreme cells (beliefs ≈ .02–.995) | log ratio of median absolute deviation in tail cells vs. center cells | −1.13 | −0.38 | .0011 |

**Both metrics now test the noise mechanism.** Both measure how fast spread around the belief shrinks as the belief moves toward 0 or 1:
- **Constant log-odds noise:** SD ∝ p(1−p), so spread collapses quickly in the tails.
- **Binomial sampling:** SD ∝ √(p(1−p)/N), so spread shrinks only like the square root.

The two designs converged on essentially the same idea.

**Caveats:**
- **The effects are smaller than Opus expected.** It predicted slopes near 1 vs. 0.5; the simulations give 0.45 vs. 0.19. Rounding, lapses, motor noise τ and the many fits with N ≈ 200 (where sampling is nearly noiseless) all dilute the difference.
- **Between-subject variance is large** (t ≈ 3.2–3.5 at N = 25), so a real study needs more subjects or more reps.
- **Repeated identical cells (5–6 reps) invite remembered answers,** which would shrink within-cell spread under either theory. A real study would need disguised repeats, e.g. different cover stories or colours with the same prior and LR.
- **Both designs assume a 0–100% response scale.** The cross-study analysis suggests the response format itself shapes the noise, which these designs don't vary.

## 2026-11-26: Full loop, `weak_strong_evidence` as ground truth (1 round)

**Setup.**
- `weak_strong_evidence` stands in for people. Its calibrated ranges are α [0.64, 1.00], β [0.32, 1.01], γ [0.44, 1.01] and σ [0.17, 1.13].
- Seed theories: `llo_bias` (π1) and `llo_sampler` (π2).
- Model: Opus 5.5, reasoning effort "high".
- Results: `results/probability_updating/autocog/gt_weak_strong_evidence_llo_bias_vs_llo_sampler_anthropic-claude-opus-5.5_run1/`, in `designs.md`, `leaderboard.md` and `rounds/round_000/`.

**Designs.** Both target the noise again, and both passed the test at p < 10⁻⁶.

| Proposed by | Metric | llo_bias | llo_sampler | ground truth |
|---|---|---|---|---|
| π1 | share of answers at exactly 0% or 100%, among near-extreme answers (≥ 90% after folding) | 0.17 | 0.37 | **0.14** |
| π2 | log ratio of spread in extreme vs. mid cells | −1.61 | −0.41 | **−1.50** |

**Arbitration.** The arbiter scored π1 = 1.0 and π2 = 0.0. That is correct on the noise question: the ground truth has log-odds Gaussian noise, as `llo_bias` does, and produces few exact 0%/100% answers, with spread that collapses toward the ends of the scale.

**New theory (π3, replaced π2).** The theory generator wrote a *noisy log-odds encoding* model:
- The prior log-odds and the evidence LLR are each encoded with Gaussian noise that has a constant part and a part growing with magnitude (Weber-like): sd = s0 + w·|x|.
- Each is then decoded with Bayesian shrinkage toward 0 (gain k = λ²/(λ² + sd²)).
- The report is expit of the decoded log-odds, plus a small amount of response noise and a lapse rate.

It scored 0.991, close to π1. Its second attempt kept the code and changed only the parameter ranges, which cut its loss from 0.33 to 0.06.

**Interpretation.**
- **The loop answers the noise question correctly.** It discarded the sampler and kept log-odds noise.
- **It did not recover the ground truth's mean rule, and couldn't have.** Neither design varied the evidence strength enough to test curvature in |LLR|, so π1, with linear weights, scores 1.0 even though the truth has γ < 1.
- **π3 partly reinvents the weak/strong pattern from a mechanism.** Its shrinkage grows with magnitude, so strong evidence is under-weighted more than weak evidence, which is concave in |LLR|. But its gain k is at most 1, so it can never *over*-react to weak evidence, which is the core claim of Augenblick et al. A design that varies |LLR| finely, including weak signals at prior 50%, would separate π1, π3 and the truth. The arbiter itself recommended exactly this.
- **π3 predicts more variance in conflict cells than at 50%/no evidence, and a link between noise and conservatism.** It is a testable alternative to the hypothesis that the bias comes in at decision time.

**Next:** run more rounds (`--n_rounds 3`, resuming this run) so that π1 vs. π3 get designs that test curvature.

### Rounds 1–3 (same run, resumed)

Note: `--n_rounds` counts *additional* rounds when resuming. `--n_rounds 3` therefore ran rounds 1–3, giving 4 rounds in total, not the 2 more we intended.

**Theory succession.** In each round the loser was replaced:

| Round | Pair | Replaced | New theory |
|---|---|---|---|
| 1 | π1 vs π3 | π3 (Weber encoding) | **π4**: partial integration. Answers come from one cue with probability ρ, and output is soft-bounded in log-odds. |
| 2 | π1 vs π4 | π1 (`llo_bias`) | **π5**: π4's soft bound, without the cue selection, plus stimulus-independent off-task responding: uniform guessing, polarity reversal (100 − R) and "50%" answers. |
| 3 | π5 vs π4 | π4 | **π6**: sub-additive pooling of congruent cues (a p-norm), shrunk conflict differences, "salient value" answers (95/99/100) for near-certain beliefs, snapping to multiples of 5, and the off-task mixture. 11 parameters. |

**Final arbiter scores:** π6 0.82, π5 0.66, π1 0.58, π3 0.19, π2 0.07, π4 0.00.

**Designs, and how close each theory came to the ground truth:**
- **Round 1, π1: the right design, the wrong metric.**
  - The design is the magnitude sweep the arbiter asked for: |LLR| from 0.85 to 4.6 at prior 50%, matched prior-only cells and conflict cells.
  - But the metric pools the ratio β/α over all magnitudes, so the curvature disappears.
  - Ground truth 0.67; π1 0.53; π3 0.84.
- **Round 1, π3: falsified its own theory.** Its variance-coupling metric gave ground truth 0.15 and π1 0.07, against π3's predicted 0.54. That means no Weber-scaled noise in the ground truth.
- **Rounds 2–3: the designs drift to the lapse component.** They measured:
  - the rate of answers no route can reach without a lapse;
  - the off-task mass in single-source cells;
  - an excess of answers far from the theory's prediction in conflict cells.

  The ground truth matched π1 or π5 on these. They are tests of nuisance structure, not of how prior and evidence are combined.

**Assessment.**
- **The loop did not recover the ground truth's mechanism.** The true theory uses a power law in |LLR| (γ < 1). The surviving theories approximate that concavity indirectly:
  - π4–π6 use a soft bound at extreme log-odds;
  - π6 also pools congruent cues sub-additively.

  Neither is a per-cue power law, and π6 cannot produce overreaction to weak signals.
- **The surviving theories accumulate machinery the ground truth doesn't have:**
  - polarity reversals;
  - "don't know" 50% answers;
  - salient-value answers;
  - snapping to multiples of 5, which duplicates the shared rounding stage even though the prompt describes it.

  The scoring has no complexity penalty, so this extra machinery costs nothing.
- **Why the loop drifts.** The ground truth's calibrated lapse rate ε reaches up to 0.44. Lapses are then a large, easy-to-detect source of differences, and the design LLM goes after them once the noise question is settled.

**Fixes to consider before more full-loop runs:**
1. **Treat lapses like rounding.** Fix ε at a shared value, or tell the LLM it is a nuisance stage the theories shouldn't model. Narrowing the ground truth's lapse range would also help.
2. **Penalise complexity** in the arbiter or generator scoring, e.g. by the number of parameters or by cross-validated fit.
3. **Ask for metrics that keep the design's structure,** e.g. the slope of median log-odds against |LLR| at prior 50% rather than a pooled ratio. Alternatively, let a design carry several metrics.

## 2026-12-02: Möbius (2022) and Loibl & Leuders (2025) added

Both were downloaded by hand and converted to the shared format: `scripts/convert_data/{mobius2022,loibl2025}.py`, with notes in `data/processed/notes/`. The full combined file now has **104,412 rows from 9,951 subjects**.

**Möbius et al. (2022): fully usable, 4,542 rows.**
- main: 1,058 subjects updating about their own quiz rank. Each gets 4 signals that are correct with probability 0.75.
- robot: 78 subjects doing the same task about a robot's rank, as a non-ego control.
- Our chained Bayesian posteriors match the authors' `totalbayes` to within 1e-7.
- Updating is strongly conservative: after a good signal, +0.06 compared with +0.21 for Bayes; after a bad one, −0.04 compared with −0.19.
- 37% of updates are zero.
- Like Buser, Hill and Tappin, the study uses subject-reported priors.

**Loibl & Leuders (2025): converted, but not usable for fitting yet; 1,214 rows.**
- 3 studies with 192 subjects; framing (proportions vs. probabilities) varies between subjects.
- The cases were presented as bar charts without numbers, and the prior and likelihood values behind the bars are not in the data, the codebook or the CogSci 2024 paper.
- The rows are kept, but `load_trials` skips them.
- To use them, ask the authors for the per-case values and enter them in `TASK_PARAMS`.

**Data terms.**
- **Möbius:** the INFORMS files are for verifying the paper's results only; other use needs the authors' permission.
- **Loibl & Leuders:** the PsychArchives files are under a Scientific Use License.

Because of these terms, neither dataset is in the repository:
- `combine.py` writes the full combined file to `all_datasets_full.csv.gz`, which is git-ignored and is what the fitting code loads when it is present.
- The committed `all_datasets.csv.gz` excludes both datasets.
- Collaborators need to download the raw files and rebuild the combined file to get them.

**Not yet done:** refitting the theories (`main_probability_compare.py`) so that Möbius is included.

## 2026-12-02: New theory from Bakhtin, Möbius & Niederle (2023), "A Memory Model of Belief Formation"

**The paper.** A Bayesian agent estimates a statistic of a population by retrieving cases from memory one at a time, under a Dirichlet prior over subgroup shares. An *index* lets the agent target retrieval at one group, and the paper derives which group to sample:
- **Theorem 2:** the split between groups depends on how much each group's share affects the answer (importance), how uncertain it is (variability), and how rare the relevant cases are (availability).
- **Consequence:** finite samples leave beliefs biased toward the prior for the group that is undersampled.

The paper never applies the model to prior-plus-evidence updating tasks and has no experiments.

**Our mapping**, in `theories/probability_updating/memory_index_sampler.yaml`, tags mean_rule = likelihood_estimation and noise = sampling:
- **The index is the hypothesis.** The prior P(H) is known exactly, because indexed group shares are known in the paper. The two likelihoods P(D|H) and P(D|¬H) are each estimated from retrieved cases with a Beta(a, a) prior; a = 1 is the paper's flat Dirichlet prior.
- **The N retrieved cases are split by Theorem 2.** For a symmetric signal, each hypothesis is sampled in proportion to how rare the observed evidence is under it.
- **The report** is Bayes' rule with the estimated likelihoods, plus reporting noise τ and a lapse rate ε.
- **The evidence is one symmetric observation** with the stated LLR.

**Predictions.**
- Updating is conservative, and more so for stronger evidence. At a 50% prior with N = 30, the implied evidence weight falls from 0.88 to 0.55 as |LLR| goes from 0.4 to 4.6: strong evidence is learned from the few cases where it is common.
- The prior is used exactly.
- Spread in the evidence term is present even at extreme priors.
- It cannot produce overreaction to weak evidence.

**Fits.** The new theory was fitted to all 20 studies, and the 10 existing theories to the two Möbius studies. Results are merged into `results/probability_updating/comparison/`.

**The new theory:**
- **Wins 3 of 20 studies:**
  - Augenblick 1b, by 0.008/trial;
  - Tappin control, by 0.010/trial. There every LLR is 0, so it wins by putting spread around the reported prior.
  - Xie & Hayes 1, by 0.003/trial.
- **Comes 2nd** on Buser and 3rd on Augenblick 1a, Tappin S1 and Xie & Hayes 3.
- **Loses clearly** where `weak_strong_evidence` wins (Enke & Graeber, Hill, Howe; 0.05–0.17/trial) and on Augenblick 2 (0.06).
- **Summed loss over the 20 studies** is 1.13/trial, against 0.23 for log-odds weighting and 0.38 for weak/strong weighting. Its mean rule cannot produce the overweighting of weak evidence those studies show.
- **Fitted N** is small (2–14) in most studies and at or near the bound of 100 in Augenblick and Xie & Hayes 1.

**Möbius (new studies):**
- **main** (n = 4,230): `llo_sampler` wins. `llo_bias` and `memory_index_sampler` trail by 0.016 and 0.022/trial.
- **robot** (n = 312): `llo_bias` wins, with `weak_strong_evidence` tied.
- **Overall tallies:** wins over 20 studies are weak_strong_evidence 6, llo_sampler 5, memory_index_sampler 3, llo_bias 2. By noise type: log-odds Gaussian 9, sampling 9, probability Gaussian 2.

**Assessment.** The paper's machinery is specified completely, but its link to these tasks is our assumption. Here it behaves like a conservatism model whose sampling noise lives in the evidence term. Its distinctive, testable prediction is that sampling is split by how rare the evidence is, which makes conservatism grow with evidence strength while leaving the prior untouched. A design that crosses extreme priors with strong evidence would separate it from `llo_sampler`, which compresses the prior too.

## 2026-12-02: Model recovery on the human study designs

**Method.** `main_probability_recovery.py` takes five real designs, each subsampled to about 3,000 trials so they are compared at equal cost. For each design, each of the 11 theories simulates data with its best-fitting parameters for that study, including the rounding stage and response scale, twice. All 11 theories are then fit to each simulated dataset and the winner is picked by BIC. Results are in `results/probability_updating/recovery/`.

**Results.** Mean recovery is 0.78.

| Design | Recovery |
|---|---|
| Enke & Graeber A | 0.91 |
| Xie & Hayes 3 | 0.91 |
| Tappin S2 | 0.82 |
| Möbius main | 0.82 |
| Augenblick 1b | 0.45 |

Augenblick 1b has only 3 priors, all near 50%, so log-odds-weighting variants collapse into Bayes or probability-noise models.

**Systematic failures.**
- **The Bayesian sampler is never recovered.** Its fitted parameters give it many samples and motor noise τ around 0.1, which swamps the binomial noise, so it is read as `linear_compression`.
- **`weak_strong_evidence` is read as `llo_bias`** on Möbius, which has one evidence strength, and on Tappin S2.

**Margins.** Most correct recoveries win only by the BIC penalty, about 0.0027 per trial, because the more complex theories nest the true one. Pairs that differ in kind, such as `llo_sampler` vs the others and compression with log-odds noise, separate by 0.012–0.15 per trial.

**Design criteria** for the next human study, built from these results and the comparison, are in a shared doc: https://claude.ai/artifact/JKMveXXbmn1SiRV8HgtXSu

## 2026-12-02: Item and test information

**Method.** `main_probability_item_info.py` scores each candidate item by how well it tells two theories apart. The score is the expected log-likelihood ratio per trial, KL(P_A ‖ P_B), computed exactly from the predicted response distributions.
- **The rival is refit first.** Rival B is refit to generator A's expected responses before scoring, so the score measures only what B cannot mimic (T-optimal design).
- **Generator parameters:** each theory's fits to the 20 studies.
- **Test assembly:** items are added greedily, favouring the worst-separated pairs, with at most 6 repeats per item. The rivals are then refit on the assembled test and the test is reassembled.
- **Also reported:** a comparison with existing designs at the same length, and Fisher-information standard errors for one person's parameters.

**Why the refit matters.** A first version compared rivals at their own fits to the same study instead. That made nested pairs look separable, because two fits to the same data extrapolate differently to new items.

**Results** (135-item pool, 60 trials). Results are in `results/probability_updating/item_info/`.
- **Assembled test:** median pair 30.6 nats per person, with 96 of 104 separable pairs reaching 3 nats.
- **Existing designs at 60 trials:** 4.5–9.1 nats. Augenblick 1b is worst, the same ranking as in model recovery.
- **What the assembled test uses:** only 99:1 signals across 10 priors, because near-certain beliefs separate the noise models best. As a result it cannot estimate weak/strong γ or β.
- **Hardest pairs:** the two Bayesian samplers (275 trials to reach 3 nats), probability-scale noise against the samplers (125–170 trials), and weak/strong weighting against `llo_bias` (about 90 trials).
- **Nested pairs:** six, separable only by the BIC penalty.

**Estimation block (added the same day).** The test now reserves a block chosen to estimate one theory's parameters before the discrimination trials are added. The defaults are `--estimate weak_strong_evidence --estimate_trials 20`.
- **Method.** Items are added greedily to maximise the Bayesian D-criterion: the sum over the 20 studies' parameter sets of log det of the Fisher information.
- **The first version failed.** It took log det of the *averaged* Fisher matrix, so a few extreme studies dominated and the block used only 99:1 signals.
- **The fixed block** spreads over |LLR| 0.2, 0.85, 1.4, 2.2 and 4.6, mostly at priors .9 and .95.

**Final 60-trial test:**
- **Information:** median pair 22.6 nats per person with the block, against 24.5 without it, an 8% cost. 96 of 104 separable pairs reach 3 nats.
- **What the block buys:** one person's SE on γ falls from about 700 (unidentified) to 0.34, and on β from about 300 to 0.20. Weak/strong weighting versus `llo_bias` rises from 2.1 to 3.4 nats.
- **Hardest pairs:** probability-scale noise against `llo_sampler` (about 470 trials) and the two Bayesian samplers (about 400 trials). At large sample sizes the samplers look like probability noise, so a motor-noise calibration task is needed to separate them.

**Recovery check on the assembled test.** `main_probability_recovery.py --design_csv` simulated 50 people × 60 trials with the same five studies' parameters and 2 replications. Results are in `results/probability_updating/recovery_assembled_test/`.
- **Recovery is 0.79**, against 0.78 for the studies' own designs at 3,000 trials.
- **Margins roughly double** for models that differ in kind:
  - `compression_logodds_noise`: −0.060 → −0.118 per trial;
  - `llo_sampler`: −0.013 → −0.030;
  - `weak_strong_evidence`: −0.018 → −0.024;
  - `memory_index_sampler`: −0.017 → −0.022.
- **Gains:** `weak_strong_evidence` is recovered with Möbius parameters, and Augenblick-parameter recovery rises from 0.45 to 0.59.
- **Remaining errors are parameter-limited, not design-limited.** At some studies' fitted parameters a model nearly reduces to a simpler one: samplers with large N look like probability noise, and the Bayesian sampler looks like linear compression. The margin is then about the BIC penalty.
- **The study average hides weak spots.** Because items were chosen for the 20-study average, a few single-study cases got worse, e.g. `memory_index_sampler` with Xie & Hayes parameters.

**Next:** choose items for the worst-case study rather than the average, and add a motor-noise calibration task to the design.

**Worst-case item selection.** `main_probability_item_info.py --objective worst` scores each model pair at the study whose fitted parameters separate it least (maximin over the 20 parameter sets). It leaves out (pair, study) cells where the rival mimics the generator on every item in the pool. Results are in `results/probability_updating/item_info_worst/` and, for recovery, `results/probability_updating/recovery_worst_test/`; the run took about 45 + 35 minutes.
- **Information:** the median pair falls from 22.6 to 15.2 nats (mean over studies). The median pair at its worst study is 3.1 nats, against 1.7 for the whole grid used evenly and 0.3–1.4 for the existing designs.
- **Recovery rises from 0.79 to 0.88** on the same 50 people × 60 trials, five parameter sets and 2 replications. Augenblick-parameter recovery: 0.59 → 0.86; Xie & Hayes 0.82 → 0.91; Möbius 0.86 → 0.91; Tappin 0.77 → 0.82; Enke & Graeber unchanged at 0.91.
- **Fixed:** `bayes_sampler` 0.6 → 1.0, `llo_sampler` 0.8 → 1.0, `memory_index_sampler` 0.8 → 1.0. The memory model's margin at Xie & Hayes and Tappin parameters goes from 0.000 to −0.006 per trial.
- **Still failing (near-nesting):** `bayesian_sampler` read as `linear_compression` (0.2 recovered), `llo_prob_noise` as `bayes_prob_noise` and `weak_strong_evidence` as `llo_bias` (0.8 each).
- **Design:** still mostly 99:1 signals, but more conflict cells (prior .05 with strong evidence for, .95 with strong evidence against) and moderate signals at extreme priors.
- **Housekeeping:** `test_estimation_block_spreads_evidence_strengths` had failed since it was committed (its toy pool gives 2 evidence strengths, not 3); the assertion now asks for 2. Run the tests with `uv run --with anthropic python -m pytest`, since plain `pytest` may not see `anthropic`.

**Next:** adopt the worst-case test as the base design; add the motor-noise calibration task.

### 2026-12-03 — Are some theories equivalent or overparameterized?

`main_probability_model_similarity.py` adapts the model-similarity measures in autocog-fork's `scripts/compare_models.py` (prediction similarity at fitted and random parameters, functional flexibility). Here they work on full response distributions, with each rival refit to the true model's predictions rather than compared at independent fits. All analyses use the 135-item pool, 20 study fits plus 10 uniform draws per theory; results are in `results/probability_updating/model_similarity/`, and the run takes about 13 minutes.

**1. Mimicry between theories** (a rival refit to the generator gets under 0.002 nats per trial on every item):
- **No pair is equivalent.** None mimics in both directions at 80% or more of the parameter sets.
- **8 nested pairs:** `bayes_noise` inside `llo_bias`, `compression_logodds_noise` and `weak_strong_evidence`; `bayes_prob_noise` inside `linear_compression` and `llo_prob_noise`; `llo_bias` inside `weak_strong_evidence`; and two that the item-information run missed: `bayes_sampler` inside `bayesian_sampler` and inside `llo_sampler`.
- **Closest to equivalent: `bayesian_sampler` and `linear_compression`.** Each mimics the other at about 55% of parameter sets. The Bayesian sampler's mean, (Np + b)/(N + 2b), *is* linear compression toward .5; the two differ only in binomial variance, which disappears at large N.
- **Samplers become probability-scale noise.** `bayes_sampler`, `bayesian_sampler` and `llo_sampler` each mimic `bayes_prob_noise` at 65% of study fits, where N is large. The sampling-versus-noise question is answerable only where fitted N is small.

**2. Identifiability within each theory** (Fisher information, parameters in units of their declared range):
- **`bayesian_sampler` is overparameterized.** N and b correlate at 0.99 in most study fits, and the worst direction (N and b together) has a standard error of about one full range. The data identify the compression b/(N + 2b), not N and b separately.
- **Weaker trade-offs:** `weak_strong_evidence` β~γ 0.87; `memory_index_sampler` a~N 0.79, with a on its bound in 4 of 20 fits; `llo_sampler` and `bayes_sampler` N~τ 0.75, with N on its bound in up to 45% of fits.
- The other six theories are well identified; their weakest direction is the lapse rate.

**3. Flexibility** (mutual information between parameters and response, 200 draws): the parameter count does not track functional size. `memory_index_sampler` (4 parameters, 0.145 nats per item) is about as constrained as `bayes_noise` (2, 0.139), while `bayesian_sampler` (4, 0.239) is as flexible as `weak_strong_evidence` (5, 0.239). `llo_sampler` is the most flexible (0.346). BIC therefore over-penalizes the memory model and under-penalizes the Bayesian sampler relative to what each can fit.

**Possible fixes:**
- Reparameterize `bayesian_sampler` by its compression d = b/(N + 2b) and N.
- Fix the memory model's a = 1, the paper's flat Dirichlet prior.
- Penalize complexity in the loop by functional flexibility rather than parameter count.
- Count a sampler's win as evidence for sampling only when its fitted N is identified and away from its bound.

**Follow-up: the two fixes, tried.**
- **Bayesian sampler reparameterized** by compression d = b/(N + 2b) (range [0, 0.49]) and N; the report is d + (1 − 2d)·k/N. At integer N this is the old model to machine precision. Refit on all 20 studies with 5-fold CV:
  - Better optimization: summed NLL improves by 0.42 nats per trial across studies. Hill exp2 first came out worse (an optimizer miss) and needed 12 starts; it now beats the old fit.
  - It now wins Augenblick 1b (from the memory model) and Xie & Hayes 2 (from `compression_logodds_noise`). Howe 3, a near tie, goes to `linear_compression`.
  - Identifiability at the study fits: worst-direction SE 1.05 → 0.11 range units, largest correlation 0.99 → 0.58. Uniform draws near d = 0.49 still leave N unidentified, since every answer is then near 50%.
  - Mimicry is unchanged in substance (8 nested, 7 near). Its flexibility score changes (0.24 → 0.33 nats per item) only because uniform draws now cover d instead of b: the flexibility measure depends on the parameterization's implied prior.
- **Memory model with a fixed at 1: rejected.** Fitted a ranged from 0.1 to 5, and fixing it cost 0.39 nats per trial summed over studies; it is worse beyond the BIC penalty in most studies (e.g. Möbius main +0.14, Xie & Hayes 2 +0.09, Buser +0.08 per trial). The a~N correlation (0.79) is a trade-off, not redundancy. a stays free. A few studies fitted *better* with a = 1 (Hill 2, Möbius robot, Howe 1), so some of the old memory-model fits were optimizer misses too.

### 2026-12-03 — Do response times say anything about sampling?

Eight studies have per-trial RTs: Augenblick 1a/1b, Enke & Graeber A, Hill 1, Tappin S1/S2/control and Xie & Hayes 2 (about 69,000 trials). Augenblick and Enke & Graeber time the whole page (medians 19–37 s); the others time the response itself (4–6 s). `main_probability_rt.py` removes each subject's, item's and (where recorded) trial position's mean log RT. It then splits trials into thirds within each subject, measures weights, spread and lapses per third, and refits `llo_bias`, `llo_sampler` and `bayesian_sampler` per third. Results are in `results/probability_updating/rt/`; the run takes about 5 minutes.

**Prediction.** If beliefs come from N mental samples and sampling takes time, slow trials should be less noisy. In the Bayesian sampler, whose b is a fixed prior, they should also be less compressed (d = b/(N + 2b) falls as N grows).

**Results:**
- **Long, whole-page RTs (Augenblick, Enke & Graeber):** slow trials are slightly less noisy (spread −0.008 to −0.014, mostly significant) and put a little more weight on evidence (+0.06 to +0.07). The direction fits sampling, but the effects are small and fit "more effort" just as well.
- **Short RTs (Hill, Tappin):** slow trials are *noisier* (Hill: spread +0.09, answers on the wrong side of 50% +9 points; Tappin S2/control: spread +0.01/+0.03, wrong side +5 points). That is the opposite of the sampling prediction.
  - Fast answers are shortcuts. In Hill, fast trials repeat the prior despite informative evidence 17 points more often than slow ones. That gives fast trials more weight on the prior (0.66 vs 0.42), less on evidence (0.69 vs 0.93) and little spread.
  - Slow answers are genuine attempts at combining prior and evidence, and they are noisier and more often wrong in direction.
- **Fits per third:** no study shows the fitted sample size N growing with RT (e.g. Hill 9.8 / 4.2 / 8.2; Tappin S2 5.9 / 5.4 / 22; Enke & Graeber 15 / 11 / 13), and the implied b is not stable. What does change with RT is the lapse rate: in `llo_bias`, Hill 0.35 → 0.52 and Tappin S2 0.25 → 0.35. The fit per trial gets worse from fast to slow in every study.

**Reading.** RT does not support sampling as the source of noise. Where it carries signal, it marks *strategy*: a fast shortcut (repeat the prior) against a slower, noisier attempt at integration. In the current models that ends up in the lapse rate. This is consistent with the lapse-structure drift in the full loop and with the strategy mixtures of Loibl & Leuders.

**For the new study:**
- Record RT for the response itself, not the page.
- Manipulate time (a deadline against a forced minimum delay). Sampling predicts that noise and compression shift together; a strategy mixture predicts that the share of shortcut answers shifts.
- Consider theories with an explicit repeat-the-prior component in place of a uniform lapse.

**Caveats:**
- RT is not randomized: hard-for-this-person trials are slow for reasons the adjustment can't remove.
- Tappin records no trial order.
- The per-third fits are single fits without CV; parameters at bounds (Augenblick N = 200) are not identified.

### 2026-12-03 — A repeat-the-prior strategy theory

`theories/probability_updating/llo_repeat_prior.yaml` (tags: `strategy_mixture`, `logodds_gaussian`). On each trial, with probability ρ the person reports the prior itself, split between the two nearest whole percents when it isn't a whole percent. Otherwise they integrate with log-odds weights α, β and Gaussian noise σ, as in `llo_bias`; a lapse rate ε applies on top. At ρ = 0 it is `llo_bias`. It predicts a spike at the prior whose size does not depend on evidence strength, and bimodal answers when the evidence is strong. Fitted on all 20 studies with 5-fold CV and merged into `results/probability_updating/comparison/`, which now covers 12 theories.

**It wins 11 of 20 studies**, and beats `llo_bias` in 19 (Howe 1 is +0.003 per trial):
- **Large gains over the previous best:** Hill 1 −0.30 and Hill 2 −0.32 nats per trial (ρ = 0.55 and 0.48, and the lapse rate falls from 0.43 to 0); Möbius robot −0.22 and main −0.17 (ρ = 0.29, 0.35); Enke & Graeber A, default and B −0.06, −0.07, −0.03 (ρ = 0.14–0.23).
- **Smaller wins (under 0.01 per trial):** Howe 2, Buser, Tappin S2 and Tappin control (ρ = 0.02–0.12).
- **Still lost:** Augenblick 1a/1b/2 (ρ = 0.02–0.10), Howe 1 and 3, Tappin S1, and Xie & Hayes 1–3, by 0.003–0.29 per trial. Xie & Hayes use a 0–10 scale, where a "repeat" is just the nearest scale point.
- **Hill's integrators ignore the prior:** α ≈ 0, β ≈ 1.4. Hill is therefore a mix of *prior-only* and *evidence-only* answers, Loibl & Leuders' POS and EOS strategies, not a compromise between the two.
- **By `mean_rule`,** strategy_mixture now has the smallest summed loss across studies: 0.57 nats per trial, against 1.60 for log-odds weighting.

**Against response time** (fitted per RT third):
- **The shortcut share falls with RT** where the shortcut is common: Hill ρ 0.63 → 0.56 → 0.46; Enke & Graeber 0.23 → 0.21 → 0.17; Augenblick 1a 0.16 → 0.08 → 0.07. The integrators' weights stay about the same (Enke & Graeber α ≈ 0.77–0.79, β ≈ 0.48–0.51). That is the strategy-mixture prediction.
- **In Tappin,** ρ is small and flat with RT; the extra noise in slow trials stays in the lapse rate.

**Caveats and next steps:**
- The shortcut was added only to `llo_bias`. Other mean rules and noise types (e.g. a sampler with a repeat strategy) were not tried, so "strategy mixture" partly wins by having the only explicit shortcut.
- An *evidence-only* strategy (suggested by Hill's α ≈ 0) and a "50%" strategy would be natural extensions.
- The model-similarity, item-information and recovery analyses predate this theory and need rerunning to include it.
- Where priors are self-reported (Tappin, Möbius), "repeating the prior" means repeating one's own earlier answer, so in Möbius it is non-updating across rounds.

**Adding evidence-only and fifty-fifty shortcuts** (`llo_strategy_mix.yaml`). Besides repeating the prior (ρ_prior), a person may report the evidence alone, expit(log LR), which for one signal is its accuracy (ρ_evidence), or report 50% (ρ_half); otherwise they integrate as in `llo_bias`. If the shares sum to more than 0.95 they are scaled down to 0.95. With ρ_evidence = ρ_half = 0 it is `llo_repeat_prior`. Fitted on all 20 studies with 5-fold CV and 5 starts; the comparison now covers 13 theories.

- **Wins 12 of 20 studies** and beats `llo_repeat_prior` in 18, by 0.58 nats per trial summed. It takes Augenblick 1a and 1b from `linear_compression` and the Bayesian sampler, by 0.10 and 0.02 per trial.
- **Fitted shares:**
  - Repeat the prior stays the main shortcut: Hill 0.55/0.47, Möbius 0.34/0.27, Enke & Graeber 0.14–0.23.
  - Evidence only matters in Augenblick 1a (0.34) and 1b (0.12), Enke & Graeber A and B (0.11, 0.15) and Möbius robot (0.07).
  - Fifty-fifty is small everywhere (at most 0.05).
- **Caveat on evidence only:** with a 50% prior the evidence-only answer *is* the Bayesian answer. Augenblick 1a has only 50% priors and 1b has priors near 50%, so there the spike may be people computing Bayes exactly. An exact-Bayes shortcut would separate the two.
- **Hill's integrators still ignore the prior** (α = 0, σ ≈ 3.1). Their answers are spread widely, not concentrated on the evidence-alone value (ρ_evidence = 0.03–0.04).
- **By response time:**
  - The fifty-fifty share falls with RT in Enke & Graeber (0.09 → 0.02 → 0.01).
  - The repeat share falls in Hill (0.63/0.66 → 0.46) and Augenblick 1a (0.10 → 0.02).
  - The evidence-only share is about flat in every study.
  - The strategy mix has the best per-third fit in Augenblick, Enke & Graeber and Hill.
- **The noise comparison changed, but unfairly.** With strategy theories included, log-odds noise wins 14 studies, sampling 4 and probability noise 2 (before: 9 / 9 / 2). Both strategy theories use log-odds noise for the integrating answers, so this partly credits the shortcuts to the noise type. The fair test adds the same shortcuts to a sampler (e.g. `llo_sampler` + shortcuts) and compares the two.

---

### 2026-12-03 — How reliably can one person's conservatism be measured?

This step starts the design question for the new study: a test of 30 or fewer items that measures each person's updating conservatism. The question here is what the existing data say about how reliably that can be done. Script: `main_probability_reliability.py`; results in `results/probability_updating/reliability/`.

**Method:**
- **Per-person weights.** For each person, reported log-odds are regressed on prior log-odds and log LR, with no intercept (Grether 1980; as in Hill 2017 and Dickinson 2025).
  - β is the evidence weight (1 = Bayes, below 1 = conservative) and α the prior weight. α is left out when a person's priors don't vary.
  - The regression is Huber's, so an occasional flipped answer doesn't drive the fit, and reports are clipped to 1–99%.
  - Each person's residual scale is shrunk toward the study's (5 trials' worth). People whose SE is over 5× the study median (near-collinear designs) are dropped and counted.
- **Between-person spread τ.** Paule-Mandel random-effects estimate, which weights people by 1/(SE² + τ²).
  - A trimmed method-of-moments version was biased low (a test with known τ = 0.3 gave 0.24). A MAD-based version broke on Hill, where a third of people sit at β = 0.
- **Reliability.**
  - *Model-based:* evid-reasoning's definition, 1 − mean posterior variance / τ².
  - *Split-half:* β from odd and from even trials, rank-correlated across people (converted to Pearson's), with Spearman-Brown.
  - The model-based figure assumes the linear model is right. Split-half also counts item differences between the halves, so it is the more conservative guide.
- **Shortcuts as traits.** On trials where its answer differs from the others', each shortcut (repeat the prior; evidence only; 50%) is scored 0/1. Each gets an ICC, the split-half reliability of each person's rate, and its correlation with β.
- **Excluded studies.** Möbius and Loibl & Leuders aren't used: one prior per round, or no per-person repeats. Tappin is flagged (†) and not used for conclusions, following evid-reasoning's decision to drop it (memory confound).

**Reliability of β, the evidence weight:**

| study | trials/person | τ | model-based | split-half | split-half at 30 trials |
|---|---|---|---|---|---|
| Augenblick 1a | 19 | 0.32 | 0.91 | 0.52 | 0.63 |
| Augenblick 1b | 15 | 0.32 | 0.86 | 0.67 | 0.80 |
| Augenblick 2 | 16 | 0.39 | 0.65 | 0.37 | 0.53 |
| Buser | 18 | 0.23 | 0.73 | 0.57 | 0.69 |
| Enke & Graeber A | 12 | 0.34 | 0.81 | 0.62 | 0.80 |
| Enke & Graeber A, default | 12 | 0.17 | 0.74 | 0.65 | 0.82 |
| Hill 1 | 12 | 1.08 | 0.87 | 0.47 | 0.69 |
| Hill 2 | 8 | 1.12 | 0.81 | 0.29 | 0.60 |
| Xie & Hayes 1 | 6 | 0.68 | 0.80 | 0.69 | 0.92 |
| Xie & Hayes 2 | 8 | 0.08 | 0.61 | 0.65 | 0.87 |
| Xie & Hayes 3 | 14 | 0.12 | 0.71 | 0.65 | 0.80 |

- **People do differ in conservatism.**
  - τ is 0.17–0.39 in the urn-style studies, against mean β of 0.2–0.9.
  - In Hill, τ is about 1.1: a third of people never move (β = 0), while others overreact.
- **Thirty trials of the kinds already run would give split-half reliability of about 0.8** (median 0.80, range 0.53–0.92). The model-based projection is higher (0.82–0.97).
- **The gap between the two is largest in Hill** (0.87 vs 0.47). There, people mix prior-only and evidence-only answers, and a per-person regression on such a mixture is unstable.
- **α, the prior weight, is about as reliable as β:** split-half 0.30–0.91, and 0.52–0.98 projected to 30 trials.

**Shortcuts as traits:**
- **Repeating the prior is a stable trait.** Where it is common (Buser, Enke & Graeber, Hill: 16–59% of eligible trials), its ICC is 0.20–0.42 and each person's rate has split-half reliability 0.70–0.85.
- **It only partly overlaps with β.**
  - In Enke & Graeber, people who repeat the prior more are more conservative on the other trials too (r = −0.23 and −0.44 without repeat trials).
  - In Buser and Hill, the correlation is about 0 or slightly positive (+0.12 to +0.22).
  - So the shortcut rate is a second dimension, not just extreme conservatism.
- **Evidence-only answers are a trait where they occur:** Augenblick 1b (ICC 0.29, split-half 0.78) and Enke & Graeber B (0.31, 0.57).
- **Answering 50% is a trait in Xie & Hayes 1 and 3** (split-half 0.85, 0.82), and rare elsewhere.

**What this means for the new test:**
- **Thirty items is enough for β at about 0.8 reliability,** if the items are like Augenblick's, Enke & Graeber's or Xie & Hayes'. Fewer items would need the most informative ones, which is the next step (item-rest discrimination and robust item selection).
- **The test should score shortcuts separately from β.** A person who repeats the prior on a third of trials gets a low β from a plain regression, which mixes two traits. Two things are needed:
  - items where prior, evidence-alone, 50% and the Bayesian answer all differ;
  - a per-person mixture model, or excluding the shortcut trials before estimating β.
- **Avoid 50% priors in the scoring items.** With them, evidence-only and Bayesian answers coincide.

**Still to do:**
- **Dickinson (2025) Study 2** (503 people, 16 political-statement trials each) is the one new dataset in evid-reasoning's download script. The other five come from sources already here. It needs a login at openICPSR, so it is waiting on a manual download.
- **The cross-domain question** (is conservatism stable across domains?) can be partly checked within Hill (ego-relevant vs political questions), Augenblick 1a (conditions) and Xie & Hayes 3 (tasks).

### 2026-12-03 — Dickinson (2025) added; which items tell people apart?

**Dickinson (2025) Study 2 added** (`scripts/convert_data/dickinson2025.py`).
- **The study:** 503 people, four political statements in random order, each with a baseline report and then four TRUE/FALSE signals described as right 3 times in 4 (log LR ±1.10). Each report becomes the prior for the next.
- **How it was converted:** the column mapping follows evid-reasoning's `harmonize_dickinson2025.R` (read, not run).
  - Every report agrees with the survey export, and every signal is TRUE or FALSE.
  - The unpaid practice statement is a separate study, `study2_practice`, as the authors also leave it out.
  - Page-submit times are in `rt_sec`; statement order, ideology code and coded truth are in `extra`.
- **Licence:** reported as CC BY 4.0 but not confirmed, so it is in `RESTRICTED`. It goes only into the git-ignored `all_datasets_full.csv.gz`.
- **Data location:** the zip was in `data/raw/dickson2025/` and is now in `data/raw/dickinson2025/`; only the two Study 2 data files were extracted.
- **Reliability of β:** mean β 0.46, τ 0.55, model-based reliability 0.89. Split-half is 0.68 at 16 trials and 0.80 projected to 30.
- **Repeating the prior is common and trait-like:** 42% of trials, ICC 0.30, split-half 0.90.

**Item discrimination for β** (`main_probability_item_discrimination.py`; results in `results/probability_updating/item_discrimination/`). For the short test: which items carry the most information about a person's evidence weight?

**Method:**
- **Empirical item-rest discrimination.** Each person's α and β are refitted leaving out one trial at a time.
  - On the left-out trial, the signed update sign(log LR) × (reported log-odds − α_rest × prior log-odds) is a one-item measure of β.
  - An item's discrimination is its rank correlation across people with β_rest, partialling out α_rest. α_rest and β_rest come from the same trials, so their errors are correlated; without the partial, this inflated or deflated items depending on the sign of their prior.
  - Items are the dataset's item (or prior and evidence), the round and the log LR, answered by at least 30 people. That gives 624 items from 12 studies, Tappin excluded.
- **Model-based information.** The Fisher information about β in one answer under each study's fitted `llo_strategy_mix`. Shortcut answers and lapses carry none, and answers squeezed against the ends of the scale carry little.

**Findings:**
- **A single item is a weak measure:** median discrimination is 0.15–0.36 by study. That is typical of single items and is why about 30 are needed.
- **Stronger evidence discriminates better.**
  - Empirically, median discrimination rises with |log LR|: 0.17 below 0.5, 0.21 at 0.5–1, 0.26 at 1–1.5, 0.25 at 1.5–2.2, and 0.36 above 2.2. The last bin has only 4 studies, mostly with several signals at once.
  - In the model, information about β grows roughly with the square of the evidence strength. Relative to the best grid item, it is 0.10 at |log LR| 1.1 (75% accurate), 0.41 at 2.2 (90%) and about 0.9 at 3.4 (97%). The integrated answer moves by β × log LR against fixed log-odds noise.
- **Direction relative to the prior hardly matters where the design isolates it.**
  - Augenblick 1b, with strength matched, gives 0.33 against the prior and 0.30 with it; Enke & Graeber A gives 0.26 and 0.25. The model agrees (0.98 vs 0.86 even at |log LR| 3.4).
  - The low pooled figure for "mostly against" items (0.11) comes from the chained designs (Hill, Dickinson). There, whether a signal opposes the prior depends on the person's own earlier answer, and only 4–6 such items exist per study.
- **Moderate priors are slightly better than extreme ones.** Within studies, discrimination falls by 0.03 per SD of prior extremity (95% interval −0.07 to −0.01, bootstrapping studies).
  - Neither the extremity of the Bayesian answer nor how often people repeat the prior on an item makes a reliable difference.
  - A high repeat rate costs information in the model (relative info 0.10 above 35% vs 0.29 below 5%), but not visibly in the data.
- **The model ranks the specific items only loosely.** The median rank correlation between model information and empirical discrimination across a study's items is about 0.2 (0.84 in Augenblick 1b, −0.36 in Hill 1). Per-item discrimination from 40–250 people is noisy (SE about 0.07–0.15), so the reliable signal is mainly evidence strength.

**For the test design:**
- **Use strong evidence.** Single signals of 85–97% accuracy, or several signals at once, with |log LR| of 2–3.5, rather than the 60–75% signals common in these studies.
- **Use moderate priors** (about 20–80%), and mix evidence for and against the prior. Mixing costs nothing and keeps the Bayesian answer away from the ends of the scale.
- **Caveat on very strong evidence.** The model's preference for it assumes constant log-odds noise. Whether people answer very strong evidence by jumping to 0/100, or with a different strategy, is checked in only a few studies (Enke & Graeber B, Xie & Hayes 2/3). The pilot should include a few such items.

**Next:**
- Choose a robust test (maximin over studies) for β with these item features. This also needs fitting the 13 theories to Dickinson so it can join the model view.
- Cross-domain stability.

### 2026-12-03 — A short test for β that works across populations

**Dickinson fitted.** All 13 theories were fitted to Dickinson Study 2 (5-fold CV, 5 starts) and merged into `results/probability_updating/comparison/` (21 studies).
- `llo_strategy_mix` wins narrowly over `llo_repeat_prior`: 2.744 vs 2.744 nats per trial.
- The fitted integrators are close to Bayes on the prior (α 1.04) and conservative on the evidence (β 0.45). People repeat the prior on 17% of trials, give the evidence-only or 50% answer almost never, and lapse on 13%.
- Win counts by `mean_rule`: strategy mixture 14 of 21. By noise: log-odds 15, sampling 4, probability 2.

**Item selection for β** (`main_probability_beta_test.py`; results in `results/probability_updating/beta_test/`).
- **Candidate items:** a stated prior (10–90%) × one signal of 60–97% accuracy, for or against H.
- **People:** each study's fitted `llo_strategy_mix`, with a person-specific α and β (β at the study's value and ± τ_β). σ, the shortcut shares, lapses and rounding stay at the study's values.
- **Criterion:** reliability = 1 − posterior var(β)/τ_β², with α estimated alongside and the study's spreads as the prior. 13 studies, Tappin excluded.
- **Assembly:** greedy, each item at most twice, raising the worst study's reliability (ties broken by the mean).
- **Calibration.** The model takes its own noise model as exact, so it overstates reliability. Each study's own items are scored at its own length and compared with its observed split-half reliability. The ratio of error variances, k, rescales that study's predictions.
  - k is 1.4–4.5 for the urn and political studies, and 0.3–0.6 for Xie & Hayes and Hill 1, where the model *under*states reliability.
  - Applying k to quite different items is an assumption.

**Results at 30 trials** (calibrated reliability; worst and median study):

| design | worst | median |
|---|---|---|
| robust test: 97% signals, priors 10–80%, for and against H | 0.74 | 0.93 |
| robust test with signals capped at 90% | 0.54 | 0.86 |
| mixed 75/90/97% signals, priors 20–80% | 0.59 | 0.89 |
| whole grid evenly | 0.49 | 0.84 |
| 75% signals only (a common design) | 0.22 | 0.63 |
| each study's own items | 0.53 | 0.79 |

- **The choice is driven by evidence strength, not by population.** The robust test and the test best on average are the same: every item uses the strongest available signal, spread over priors with for/against balanced.
  - It sits at the edge of the grid. Under constant log-odds noise, information keeps growing with evidence strength until answers hit the ends of the scale.
  - Using 75% signals only costs a lot: median 0.63, and 0.22 in the worst study.
- **The worst study is always Xie & Hayes 2.** People there differ little (τ_β 0.08) and answer on a 0–10 scale. Its own items include multi-signal evidence (|log LR| about 6), beyond this grid, which gives 0.87.
  - So a 0–100 response scale matters, and so may evidence stronger than a single 97% signal.
- **At 15 and 20 trials,** the robust test gives a calibrated median of 0.87 and 0.90, and a worst of 0.59 and 0.65.
- **The simulation confirms the Fisher predictions.** 300 simulated people per study answered the robust test.
  - Their β, estimated by the strategy-mix likelihood (MAP, grid start), correlates with the true β as predicted: r² 0.54–1.00 against 0.49–1.00 predicted.
  - L-BFGS alone, started at the population values, sometimes stopped early; the grid start fixes this.
- **Scoring matters.** The plain per-person regression of reported on prior log-odds and log LR loses a lot on this test: 0.47 in Hill 1 against 0.87, and 0.77–0.79 in Augenblick 1a/1b against 0.95–0.99.
  - With strong evidence, many answers sit at 97–100% or are shortcut answers, and the regression clips or chases them. The test should be scored with a model that includes the shortcuts.

**Caveats:**
- **Very strong evidence is an extrapolation.** Answers at |log LR| 3.5 are taken to follow the same log-odds weighting and noise as at 1.1. If people weight strong evidence differently (Augenblick's over-/under-reaction by signal strength, our `weak_strong_evidence` theory), a test with only 97% signals measures β at one strength.
- **α and the shortcut rates are treated as nuisances.** Only β's reliability was the target.

**Recommendation for the pilot:**
- Spread 30 items over priors 20–80%, balanced for and against H, with mostly strong signals (90–97%) plus some 75% ones. The mixed design gives up little (0.89 vs 0.93 median) and can test whether β depends on strength.
- Use a 0–100 response scale.
- Score with the strategy-mixture model, not the plain regression.

### 2026-12-03 — Is conservatism stable across domains?

The planned study measures each person's conservatism twice: once with abstract urn problems and once with problems from varied domains. Several existing studies have the same people update in more than one context. Script: `main_probability_cross_domain.py`; results in `results/probability_updating/cross_domain/`.

**Method:**
- **Weights per context.** Per person, one Huber regression of reported log-odds on prior log-odds and log LR × context. α is shared across contexts, where priors vary. This gives each person's β in each context.
- **Cross-context correlation.** Across people, the rank correlation of β in two contexts, converted to Pearson's, with α̂ partialled out.
- **Reliability.** Each context's reliability comes from odd vs even trials in the same regression, Spearman-Brown corrected. Dividing the cross-context correlation by √(rel₁ rel₂) estimates the correlation of the true weights.
- **Benchmark.** Where a study also has pairs of the same kind (two political facts), the gap between same-kind and different-kind pairs gets a bootstrap interval over people.
- **Caveat.** Contexts have only 2–12 trials, so the per-context reliabilities are 0.1–0.7, and single disattenuated values are imprecise. Averages and the matched same-vs-different comparison are more trustworthy.
- **Check.** A test with simulated people recovers a correlation of 1 for a shared weight and 0 for independent weights.

**Results** (averaged r; disattenuated in brackets):

| study | contexts | r | same-kind benchmark |
|---|---|---|---|
| Hill 1 | own IQ (ego) vs political facts | 0.29 (0.82) | political vs political 0.29 (0.90); gap 0.00, 95% CI −0.07 to +0.08 |
| Hill 2 | an abstract fact (Doha day length) vs political facts | 0.26 (0.81) | – |
| Dickinson | neutral practice fact vs political facts | 0.20 (0.40) | political vs political 0.32 (0.63); gap 0.12, CI 0.04 to 0.19 |
| Buser | three ability tasks (all ego-relevant) | 0.37 (0.77) | – |
| Augenblick 1b | 2 vs 3 vs 4 decks | 0.34 (0.91) | – |
| Augenblick 1a | four urn formats | 0.23 (0.42) | – |
| Enke & Graeber A | plain vs complex numbers | 0.21 (0.43) | – |
| Xie & Hayes 3 | independent vs sequential informants | 0.71 (0.99) | – |

- **Changing the topic costs little.**
  - In Hill 1, own IQ vs a political fact is exactly as consistent as one political fact vs another (r 0.29 both). Their disattenuated correlations are 0.8–0.9.
  - Hill 2 (abstract vs political) and Buser (three ego tasks) are similar (0.77–0.81).
  - In these studies the evidence was given the same way in every context: binary signals of stated accuracy, on the same scale. Only the content changed.
- **Changing how the evidence is presented costs much more.**
  - Augenblick 1a's formats and Enke & Graeber's complex numbers give disattenuated correlations of about 0.4. They also shift the average β a lot: three cards 0.33 vs single card 0.95–1.00; complex numbers 0.12 vs plain 0.38.
  - Small format changes within one task (Augenblick 1b's deck counts, Xie & Hayes' informant order) keep the ranking (0.9–1.0).
- **Dickinson's practice statement is the exception, but it is confounded.**
  - Its β correlates less with the political statements' (gap 0.12), and people are less conservative on it (median β 0.68 vs 0.10–0.38).
  - It is always first, unpaid and untimed, so domain can't be separated from learning the task.
  - Among the political statements, the disattenuated correlation averages 0.63, lower than in Hill. Statement 3 (the 2020 election) has the lowest β (0.10) and the weakest correlations.
- **The repeat-the-prior rate is also fairly stable across contexts.** Disattenuated correlations are 0.4–0.6 in Hill, Buser and Dickinson. That is lower than for β: whether someone takes the shortcut depends more on the item.
- **Augenblick 2's session halves aren't a useful benchmark.** Its evidence is weak (|log LR| about 0.25) and few trials per half are informative, so reliability is about 0.

**For the two-study design:**
- **Keep the evidence format identical across the urn and varied-domain studies,** and vary only the content. In the existing data, the topic changes individual conservatism little (true-score correlations of about 0.8). The presentation of evidence (cards vs urns, number complexity) changes it a lot (about 0.4), and it would be confounded with domain.
  - In practice: the same signal-accuracy statements (e.g. "a source that is right 9 times in 10"), the same stated priors and the same 0–100 scale in both studies.
- **Counterbalance study order,** or at least don't put the urn study first as a warm-up. Dickinson's practice statement shows how order and incentive can masquerade as a domain effect.
- **Sample size.** With 30 items per study (reliability about 0.85 each), a true correlation of 0.8 would show as about 0.68, and 1.0 as about 0.85. Telling those apart with 80% power at α = .05 needs about 50 people (Fisher z, one sample), and more once the uncertainty in the reliabilities themselves is counted. Telling 0.9 from 1.0 (0.77 vs 0.85 observed) needs about 130 or more.
- **Shortcut rates should be scored per study.** The repeat-the-prior rate may be one of the more domain-specific parts.

### 2026-12-03 — How many items, and how long will the study take?

`main_probability_test_length.py` → `results/probability_updating/test_length/`.

**Question.** How short can the β test be, and how long will a session take?

**Method.**
- **Reliability by length.** Two item mixes are shortened or lengthened from 10 to 40 scoring items, keeping their proportions:
  - the pilot mix (12 items at 97%, 12 at 90%, 6 at 75%);
  - its 97% items alone.
- Reliability is predicted as in the short-test analysis: Fisher information under each of the 13 study populations, calibrated to each study's observed split-half reliability.
- **Each person's shortcut shares are estimated too** (repeat-the-prior, evidence-only, 50%), alongside α and β, as in the planned per-person scoring. Added after the design review of 3 Dec (below).
  - Their between-person spreads come from the shortcuts-as-traits analysis: sd = √(ICC × rate × (1 − rate)).
  - The calibration factor k is recomputed with the same parameters estimated.
- As a reference, the existing studies' observed split-half reliability for β on their own items, projected by Spearman-Brown (12 studies, Tappin left out).
- **Time per item.** Per-person mean seconds per trial, with trials capped at 5 min. Two kinds of timer:
  - timers that cover the whole problem page: Enke & Graeber A, Augenblick 1a and 1b;
  - timers that start once the problem is shown: Hill, Dickinson, Xie & Hayes. These are a floor.
- **Session length** = items × time per item + 5.75 min of assumed fixed time: consent, instructions, practice, checks, debrief.

**Results.**

| target | 97% only | pilot mix | existing items |
|---|---|---|---|
| median ≥ 0.85 | 13 items | 19 | >40 |
| median ≥ 0.90 | 20 | 30 | >40 |
| worst ≥ 0.70 | 25 | >40 | >40 |

- **The worst population is Xie & Hayes Expt 2** for both mixes. At 30 items it reaches 0.74 (97% only) and 0.62 (pilot mix).
- **Estimating the shortcut shares hardly matters:** no calibrated value moves by more than 0.03, and the fewest-item counts are unchanged (pilot mix to 0.80: 14 items instead of 13).
  - The model separates evidence-only answers from a high β because a shortcut answer is an exact value (97 for a 97% source) while integrated answers are spread by noise.
  - Posterior correlation of β with the evidence-only share: median −0.03, at most 0.26 in absolute value, for 97% items only.
  - The evidence-only share itself is measured about equally poorly by both mixes (model reliability at 30 items: median 0.41 for 97% only, 0.44 for the pilot mix).
  - A check with all shortcut spreads raised to at least 0.15 or 0.3 gave the same β figures.
- **Time per item, whole-page timers:** median person 23 s in Enke & Graeber (34 s at the 75th percentile, 49 s at the 90th), and 35–45 s in Augenblick. The first three trials are slower: per person, 26 s against 20 s later in Enke & Graeber.
- **Answer-only timers give 5–9 s,** so most of the time goes on reading the problem.
- **Projected session length,** using Enke & Graeber's pace:
  - one 20-item study: 13 min for the median person (90th percentile 22);
  - one 30-item study: 17 min (90th percentile 30);
  - both 30-item studies in one session: 29 min (90th percentile 56).
- At Augenblick's pace, one 30-item study takes 23–28 min.

**Caveats.**
- **Predictions are model-based,** with the same calibration and extrapolation-to-97% caveats as the short-test analysis.
- **Evidence-only answers are assumed exact.** If people who neglect the base rate give roughly the source's accuracy (95 for a 97% source), those answers look like integration with a high β. On 97% items only S01 and S12 would then separate the two, and the 97%-only figures would be too high.
- **Lengthening the 97% mix repeats items.** It has 12 distinct items, so at 20 items 8 are repeats, word for word in the urn study. Each repeat is counted as an independent answer, which overstates reliability a little if people remember their earlier answer.
- **Proportional scaling assumes the mix stays balanced.** That is easy at 20 or more items (12 prior × direction cells), but at 10 items some cells drop out.
- **The fixed time is a guess.** The study-2 vignettes are a little longer than Enke & Graeber's problems.

**For the design.**
- **20 items at 97%** take about 13 min per study and match the 30-item pilot mix's median reliability, under the model.
- **Keeping the 90% and 75% items** costs about 10 items per study. They buy a check on whether β depends on evidence strength, and protection if evidence-only answers turn out not to be exact.
- **Both studies in one session** take about half an hour for the median person.

**Design review (3 Dec, Opus 5.5 because Fable credits were unavailable).** The reviewer found that the 97%-only figures held each person's shortcut shares at the study's values, which might flatter a test where evidence-only answers sit close to Bayes. Fixed by estimating the shares per person, as above; the comparison stands, with the exact-answer assumption as the remaining caveat. The reviewer also noted the repeated items and that the first-3/later times were medians over trials, not people; both fixed above.

### 2026-12-05 — Powell (2022) added; does it change the pilot design?

**Question.** The item analyses and the short-test selection did not include Derek Powell's 2022 life-events study (repository `bayesian-optimism-cogsci22`). Does adding it change which items the pilot should use?

**Data** (`scripts/convert_data/powell2022.py`, notes in `data/processed/notes/powell2022.md`).
- 186 people (the 197 recruited, less 11 who failed the attention check, as in the paper) × 20 life events, 10 negative and 10 positive.
- Per event: own chance, the average person's chance, then the true base rate is shown, then own chance again. All typed 0–100.
- Mapped as in the paper's model: prior = own chance before; posterior = own chance after; log LR = logit(true base rate) − logit(reported average chance).
  - So the evidence is partly a report and carries its noise, which pulls β toward 0. evid-reasoning models the reported average as a noisy reading of a latent belief instead; that is not reproduced here.
- MIT licence, so it is in the committed combined file. Response ids, dates and demographics are dropped.

**Fits and reliability.**
- `llo_strategy_mix` wins narrowly over `llo_repeat_prior` (cross-validated). α 0.99, β 0.74, σ 0.54, repeat-the-prior 20%, evidence-only 0%, 50% answers 1%, lapses 5%. Answers are heavily rounded: 49% to multiples of 5.
- Win counts are now 15 of 22 studies for the strategy mixture, and 16 for log-odds noise.
- Per-person regression: mean β 0.53, τ 0.27, split-half 0.67 at 20 trials (0.76 projected to 30).
- 37% of answers equal the prior report. Repeat-the-prior is trait-like (split-half 0.78, ICC 0.19) and strongly tied to a low β (r −0.74).

**Item discrimination** (`main_probability_item_discrimination.py`).
- Powell's evidence differs between people on the same event, so items there are keyed by event (new `PERSON_SPECIFIC_EVIDENCE`). That gives 20 items with about 180 people each. Median discrimination is 0.25, and the model's ranking of the events agrees fairly well with the data (rank r 0.56).
- Across Powell's 20 events, discrimination rises with mean evidence strength (rank r 0.27) and falls with prior extremity (−0.37) and with the share of people repeating their prior (−0.55).
  - The last is clearer than in any other study. Events where most people keep their own estimate (earning over $100k, a 10-year marriage, healthy weight) tell people apart least.
- Pooled over 13 studies, discrimination still rises with strength: 0.17, 0.23, 0.26, 0.27 and 0.33 from the weakest to the strongest bin, which now has 5 studies. The feature regression is unchanged in direction.

**Short test, pilot list and test length**, rerun with 14 populations.
- **The robust selection is unchanged:** the same 97% items over priors 10–80%. Xie & Hayes Expt 2 is still the worst population.
- **Under Powell's population,** the 30-item pilot list predicts 0.91 calibrated (0.87 for its 97% half, 0.75 for its 90% half). That is above the median, so Powell is not a binding case. Its calibration factor k is 3.1: the model overstates its reliability, as for the urn studies.
- **Test length:** medians rise by at most 0.01. 97%-only reaches 0.90 at 19 items (was 20); the pilot mix at 29 (was 30). The worst-study figures are unchanged.
- One unrelated change surfaced: Enke & Graeber B's calibration factor is now 1.6 (was 1.4 in the committed short-test output), lowering its figures by about 0.04. Its data, fits and reliability are unchanged by this step, so the old output was stale.

**For the pilot.**
- **No change to the item list.** Powell supports strong evidence and moderate priors, and adds that items which invite people to keep their prior measure β poorly.
- **Repeat-the-prior is the risk for self-relevant items.** If personal-risk items are added (for example a Powell-style block, to ask whether β from stated-base-rate problems predicts updating about one's own future), pick events with mid-range base rates and low repeat rates in Powell: car break-in, cataracts, skin cancer, assault and dying before 70 discriminate best (0.28–0.45). Avoid income and relationship events. Whether to add such a block is a design decision; nothing is changed yet.

### 2026-12-05 — Draft of an optional personal-risk block

**Question.** If the pilot adds a block of Powell-style personal-risk events (to ask whether β from the 30 stated-base-rate items predicts updating about one's own future), which events, how many, and what can it show? Draft in `results/probability_updating/pilot_items/personal_risk_block.md`, from `scripts/design_personal_risk_block.py`.

**Link to the follow-up actuarial study.** The `bayesian-optimism-cogsci22` repository already plans a Stage 1 actuarial study (`items/`, `followup/item_bank.csv`, `sims/`). It keeps six 2021 events as anchors: die before 80, die before 70, stroke, cataracts, live past 90 and no cold next year. Its item rules require base rates of 5–95% (a warning above 80%) and low agency, and `sims/urn_block_sim.R` is the mirror image of this block: an urn block inside the actuarial study. The draft uses the same six anchors so the two studies share items. Only the anchors and the rules are taken from there; Derek's unpublished selection file is not copied.

**The block.** The six anchors, plus assault, car break-in, heart failure and any cancer: the only other Powell events that meet those rules. That makes 10 events, 8 of them negative. Skin cancer, which the previous entry suggested, is out because its 3% rate breaks the 5% rule. The high-agency events (income, marriage, weight, press, retirement, divorce, home ownership) are out because people keep their first answer on about half of them. The procedure is Powell's, but it also records question order and event order, which Powell's file lacks.

**Reliability, from Powell's data** (mean Spearman-Brown split-half over random splits of the events, per-person least squares).
- With α fixed at 1, the proposed 10 give 0.65. That compares with 0.70 for all 20 events, 0.62 for the anchors plus assault and car break-in (8), and 0.43 for the anchors alone (6).
- The 10 events that discriminate best on these same data give 0.67, an optimistic figure since they were chosen on these data. Random sets of 10 give a median of 0.56 (10th–90th percentile 0.50–0.62). So building on the anchors costs little.
- With α free, five events per half are too few: 0.53.
- The 8 high-agency events give 0.54.

**Time.** About 18 s per event for the median person (28 s at the 75th percentile, 44 s at the 90th). This comes from total survey duration less an assumed 2.5 minutes of other material, so 10 events add about 3 minutes, or 7 at the 90th percentile.

**What it can show.** With the block at 0.65 and the 30 items at 0.90 (median study), a true correlation of 0.5 is observed at 0.38 and needs 52 people for 80% power (76 in the worst study). A true 0.3 needs 147. The urn-to-domain correlation at the same true 0.5 needs 37.

**Design review (5 Dec, evid-reasoning PR #29; Opus 5.5 because Fable credits were unavailable).**
- *The block's score is not the 30 items' β.* The block was scored per person by least squares with α fixed at 1, which folds in repeat-the-prior (r −0.74 with repeat rate in Powell, against −0.26 for β from non-repeat trials). It is also shrunk person by person by noise in the average-person answer, while the 30 items use the strategy-mixture model. So a block-to-items correlation below the urn-to-domain one could come from the scoring mismatch, not a different skill.
  - Fixed: that conclusion is removed, and the draft now says the reliability and power describe the least-squares score.
  - Left open for George and Derek: how to score the block. Either the strategy-mixture model with the base rate as a latent belief (evid-reasoning's Powell model), or least-squares on both measures.
- *The "10 best-discriminating" comparison was hand-picked wrongly* (it included the 14th-ranked event and missed the 5th–7th). Fixed: the set is now taken from the table, and it gives 0.67, not 0.63. The anchor-based block's 0.65 therefore costs a little, not nothing.
- Not from the review: the four added events were described as the best-discriminating events that meet the rules. In fact they are the only non-anchor events that meet them, and the wording is corrected.

**Open.**
- The base rates are the 2021 figures and must be re-sourced before use, since participants are told they are true.
- 8 of 10 events are negative.
- The two death items are nested.
- Death, cancer and assault content belongs on the consent form.
- Not yet decided: whether to run the block at all.

### 2026-12-05 — The personal-risk block scored with the strategy-mixture model

**Decision (George).** Score the block's β with the strategy-mixture model, with the base rate as a latent belief, as the review's first option proposed. This closes the review's scoring question. Model in `scripts/personal_risk_mixture.py` (tests in `tests/test_personal_risk_mixture.py`), used by `scripts/design_personal_risk_block.py`; population fits in `results/probability_updating/pilot_items/personal_risk_block_fits.csv`.

**The model.** It is `llo_strategy_mix` with two changes for Powell's task.
- *Latent base rate.* The average-person answer is a noisy reading of the believed base rate. Its noise is σ, the same as the other answers, following evid-reasoning's decision of 2026-12-02. Across people the belief is normal per event, with the event's mean and variance minus σ²; that distribution is my choice, and evid-reasoning has not settled it. Given the answer, the belief is shrunk toward the event mean. The integrated answer then has mean α·logit(answer 1) + β·(logit(rate) − shrunk belief) and variance σ² + β²·(posterior variance of the belief).
- *Evidence-only shortcut = adopt the stated rate.* expit(LLR) means nothing here. 13% of answers equal the rate when answer 1 did not.
- Answer 1 is taken at face value, like the urn items' stated prior.
- Check: with neither change (the `urn` variant), the per-trial likelihood matches `llo_strategy_mix` to 1e-14 and reproduces its fit in `comparison/fits.csv` (negative log-likelihood 8931.7).

**Population fits** (3,720 answers, 9 parameters each).
- Adding the adopt-the-rate shortcut lowers AIC by 1,114. Its share is 0.16, against 0 for the expit(LLR) shortcut.
- Making the base rate latent lowers AIC by 15 more and raises β from 0.69 to 0.74. σ falls from 0.55 to 0.45.
- Between people (empirical Bayes on a grid): β mean 0.70, SD 0.21; α SD 0.03.

**Per-person scores (first version).** Posterior mean of β, with the other parameters, including the shortcut shares, at the population values and the between-person spread as the prior. This is how `main_probability_beta_test.py` scores the 30 items. It is not the planned scoring, which estimates each person's shortcut shares too; see the design review below.

**Reliability** (mean split-half over random event splits).

| events | mixture | least squares (earlier) |
|---|---|---|
| block of 10 | 0.47 | 0.65 |
| all 20 | 0.59 | 0.70 |
| 8 events | 0.41 | 0.62 |
| anchors only | 0.19 | 0.43 |
| 10 best-discriminating (chosen on these data) | 0.52 | 0.67 |
| random sets of 10 (median) | 0.44 | 0.56 |

Treating the base rate as answered rather than latent gives almost the same reliabilities.

**Why the mixture score is less reliable.** Least squares scores a kept first answer as β = 0, and keeping the first answer is a stable trait.
- β correlates −0.65 with the rate of keeping the first answer under least squares, and −0.43 under the mixture (rank correlations).
- Least squares on only the answers that differ from answer 1 gives 0.43 for the block, close to the mixture's 0.47.
- So the earlier 0.65 was partly the repeat trait.

**Consequences.**
- People needed for 80% power at a true correlation of 0.5 with the 30 items: 73 (median study) and 107 (worst), up from 52 and 76. At a true 0.3: 206. (Superseded below.)
- More events now help more. All 20 Powell events give 0.59, at about 18 s each for the median person.
- The 30 items' calibrated reliabilities are anchored to Huber split-halves, which may carry the same repeat-trait inflation. If so, they are optimistic too.

**Design review (6 Dec, evid-reasoning PR #29; Opus 5.5 because Fable credits were unavailable).** One finding. The block held the shortcut shares at population values "as for the 30 items", but the planned 30-item scoring estimates each person's shares (`main_probability_test_length.py`, "shortcuts estimated", since 1d8e859d), and the 0.90 and 0.62 in the power table come from that analysis. So the two β's were still not scored alike, and the block's β kept part of the repeat trait.
- **Fixed, as decided on 5 Dec:** the block is now scored the planned way. Each person's α, β and three shares are estimated together (MAP, `person_map`), with σ, lapses and rounding at the population values.
  - Priors: for α and β, the empirical-Bayes means and spreads. For each share, the population value with SD √(ICC × rate × (1 − rate)), computed as in `shortcut_flags` with the stated rate as the evidence-only answer. The SDs are 0.23 for repeat, 0.17 for adopt the rate and 0.03 for 50%.
- **Results with shares estimated** (the earlier score with shares fixed in brackets):

  | events | shares estimated | shares fixed |
  |---|---|---|
  | block of 10 | 0.45 | 0.47 |
  | 8 events | 0.40 | 0.40 |
  | anchors | 0.25 | 0.21 |
  | all 20 | 0.51 | 0.59 |
  | best-10 | 0.46 | 0.51 |
  | random 10, median of 40 sets | 0.40 | 0.44 |

  - β's rank correlation with the rate of keeping the first answer falls to −0.26 (−0.43 with shares fixed, −0.65 for least squares).
  - People needed at a true 0.5: 76 (median study) and 111 (worst); at a true 0.3: 214.
- Also noticed by the reviewer: the 15% in the module docstring and the 13% in the draft use different denominators; both are right.

## Open items / next steps

1. **Next design rounds.** The calibration is fixed (2026-11-26). Options:
   - pit other pairs against each other, e.g. `--seeds weak_strong_evidence bayesian_sampler`;
   - ask for designs that vary the response format and use disguised repeats;
   - run more rounds (`--n_rounds`).

   Command for a design round:
   ```bash
   uv run --with anthropic python main_probability_updating.py --design_only --llm_provider openrouter --llm_model anthropic/claude-opus-5.5 --reasoning_effort high --run_id 2
   ```
2. **Run the full loop** with a ground-truth theory, e.g. `--ground_truth weak_strong_evidence`. This tests whether the arbiter and improver recover the true theory.
3. **Get Möbius (2022) and Loibl & Leuders (2025)**, convert them, and refit.
4. **Reproducibility:** add `anthropic` to `pyproject.toml`; for now commands need `--with anthropic`. Optionally make the OpenRouter `max_tokens` (currently 128k) a setting; OpenRouter checks the full limit against the remaining credit before each call.
5. **Questions for discussion:**
   - The noise type splits by study, and the evidence so far points to how the response is elicited (see the 2026-11-24 analysis). Can we separate that from the domain and from whether the prior is reported or objective?
   - Should we tighten the parameter bounds, or flag degenerate fits automatically? Examples: the sampler hitting N = 200, and Hill's fits with β ≈ 0 and a lapse rate around 45%.
   - Should we fit hierarchically, with subject-level parameters, instead of pooling each study?
   - Within-subject response variability across repeated identical items is the most direct test of sampling vs. bias. Do any of the existing datasets have repeated items?
6. **Git:** nothing is pushed. Three local commits are ahead of `origin/main`.

### 2026-12-07 — A test that separates conservatism from distortion: design simulation

*Restated after the design review (next entry): the conclusions about 97% items, extreme priors and the least-squares β at strong evidence rest on the model beyond its data and are not shown.*

**Why.** Derek Powell's review of evid-reasoning PR 29 (7 December) asked for the item selection to be rerun with a generating model that has a weight on evidence, a weight on the prior and a distortion, with per-person recovery and trade-offs reported, and with no lapse or shortcut component carrying the pull toward 50%. George asked for this simulation; Claude wrote and ran it. Nothing here is a decision. Script `scripts/design_conservatism_distortion.py`, tests `tests/test_conservatism_distortion.py`, results and full tables in `results/probability_updating/conservatism_distortion/summary.md`.

**Model.** The analysis plan's symbols: logit π₁ = γ·logit(prior) + α·ℓ; report mean λ·π₁ + (1 − λ)/2; Beta noise with precision φ. Every report is fitted. Each person has their own log α, log γ, logit λ from independent normals. Population values come from empirical-Bayes fits on a grid to Augenblick et al. (2025) Study 1a (one-card questions) and Study 1b, trials with S ≤ 1.75. These are the only kept stated-prior datasets not stopped on 7 December. Study 1a borrows γ from 1b because all its priors are 50%.

**Results.**
- **The fits.** Without a lapse, adding distortion takes most of the conservatism away.
  - With a weight on evidence alone, the median α is 0.67 (1a) and 0.71 (1b).
  - In the best models the median α is 1.32 (1a) and 1.12 (1b), with λ 0.61 and 0.79. Those models win by 156 and 1,216 AIC.
  - In 1a, with every prior at 50%, this may be strength-insensitive updating instead, which needs the plan's M5/M6. It is not in this model.
- **Noise.** People simulated from the fits are still more consistent than real people: split-half α is 0.64 against 0.55 observed in 1a, and 0.79 against 0.63 in 1b. So designs are scored with φ scaled down until the two match (× 0.64 and × 0.24). This replaces the earlier calibration factor k.
- **Reliability of α** (30 trials, worse population, calibrated noise, γ estimated):
  - 0.65 for the earlier 97%-only test;
  - 0.78 for the current pilot list;
  - 0.81 for items capped at 80% accuracy (S ≤ 1.39) and chosen for α.
  - So under Beta noise, items capped at 80% are not worse than 97% items. The selection still picks the strongest evidence allowed, so items below S = 0.6 would have to be added by rule.
- **α and λ both per person.** Chosen for both, the reliabilities are 0.72 for α and 0.37 for λ, and the two correlate about −0.4 in a person's posterior. λ is weakest in the 1a population, where people differ little in it.
- **γ.**
  - Its reliability is 0.37 with priors of 10–90%, and 0.39 with priors of 2–98%.
  - So extreme priors barely help, against the review's expectation.
  - Taking the stated prior as exact raises α's reliability by up to 0.09.
- **The earlier least-squares β.** On the 97%-only test it correlates 0.62 with true α and 0.60 with true λ. On the items capped at 80%, it is 0.84 and 0.32. This bears out the review's point that strong items let the earlier score measure distortion.

**Limits.**
- Two datasets from one paper, and constant Beta noise (the plan's model of record).
- A person's parameters are assumed uncorrelated, and the weight is assumed not to depend on strength.
- The noise had to be scaled by 0.24 in 1b, so the model still misses something about how people differ from one half of their trials to the other.

### 2026-12-07 — Design review: does the conservatism-versus-distortion fit hold at strong evidence?

**Why.** The design review of evid-reasoning PR 29 (Opus 5.5; Fable credits unavailable) found that three conclusions of the entry above rest on the model outside the data it was fitted to: "97% items are worse" and the reading of the least-squares β both use simulated answers at S = 3.48, and "extreme priors hardly help" uses priors of 2–98%, while the fits used S ≤ 1.75 and γ came only from priors of 25–50%. George chose to refit and restate. The script now also fits Study 1a over its full range (S up to 3.00) and checks both fits against the reports at each strength; the capped fit predicts each person's stronger trials from their weaker ones. Results in `summary.md`, section "Does the fit hold at strong evidence?", and `fit_by_strength.csv`, `population_fits_full_range.csv`.

**Results.**
- **The capped fit misses the strong trials.** At S = 3.00 it expects a mean report of 0.77 with 2% of answers at 97% or more; people give 0.82 and 8%. Within its range it is close (it underpredicts weak-evidence updates by about 0.01–0.03 in both studies).
- **The full-range fit is not usable as a population.** M4 is still best, but the spread of logit λ goes to the search bound (5.00) and the spread of log α nearly to its bound (0.05). It gets the mean at S = 3.00 right (0.84) but expects 25% of answers at 97% or more.
- So neither fit says what happens at the strength of the 97% items (S = 3.48, beyond all data here). The designs are still generated from the capped fit; their numbers are unchanged.

**Restated** (in `summary.md`, "What this shows"):
- Items capped at 80% give α a reliability of 0.81 inside the fitted range. The simulation no longer says whether 97% items are worse or better.
- γ: the 2–98% figure is outside the data, so the simulation does not say whether extreme priors help.
- The least-squares β tracks α on items inside the range (0.84 with true α, 0.32 with true λ); the 0.62/0.60 on the 97% test is an extrapolation.
- Fixing γ at 1 compares two simulated populations, not two scores; the change in α's reliability is −0.03 to 0.09 across designs.
- λ is hard to measure per person in the Study 1a population; in the Study 1b population the designs chosen for λ reach 0.60–0.75.

**What it suggests, not decided.** The strong-end misfit in both directions, and the weak-evidence underprediction, are the strength-insensitive pattern the plan's M5/M6 model. A design that has to rank strong against moderate items needs that model in the simulation, or pilot data at those strengths.

### 2026-12-08 — Conservatism versus distortion with the strength-dependent update (M5/M6)

*Restated after the design review (next entry): the gains strong items give λ and β may come from the noise model, which puts far too many answers at the top of the scale in Study 1b; they are not shown.*

**Why.** The design review of 7 December found that the one-weight model (M4) does not hold at strong evidence, and the misfit had the shape of strength-insensitive updating. George asked for the plan's M5/M6 to be added. Claude added and ran them. Nothing here is a decision. The script, its tests and `summary.md` now replace the M4-only version (in git history at 3d4604a0).

**Model.** The update is g(ℓ) = sign(ℓ) · k · S^β (the plan's strength-dependent form; β = 1 is one weight, k = α). M5 and M6 are fitted alongside M1–M4, and so is M6 with the weight on the prior γ in Study 1b. Four-parameter models use a coarser grid. Study 1a is fitted to its full range (S up to 3.00) and to S ≤ 1.75.

**Results.**
- **M6 beats M4:** by 65 AIC in Study 1a (S ≤ 1.75), 75 over 1a's full range, and 226 in Study 1b (with γ). Median power β is 0.70, 0.79 and 0.72, against Augenblick et al.'s 0.76. In 1b the median person over-infers below about S = 1.34 (a source right 79 times in 100), and distortion still adds a pull toward 50% (median λ 0.84).
- **Out of sample, M6 predicts Study 1a's strong trials.** Fitted to S ≤ 1.75, at S = 3.00 it expects 8.6% of answers at 97% or more, against 7.8% observed. M4 expected 1.7%. The mean is slightly low (0.79 against 0.82). In 1b, M6 removes M4's under-prediction on weak evidence.
- **Study 1a's spreads hit the search bounds** (λ at 5, β at 0.03), so designs are chosen and scored in Study 1b's M6 population with γ. Its noise is scaled by 0.33 to match the observed split-half. Study 1b M4 and Study 1a M6 are shown for comparison.
- **k (the weight at S = 1), 30 items:**
  - 0.63 for the 97%-only test;
  - 0.73 for the pilot list;
  - 0.78 for items capped at 80% chosen for k;
  - 0.78 when 97% items are allowed.
  - The ranking is much the same under M4.
- **λ and β need strong items** (in the simulation; see the next entry).
  - λ goes from 0.66 to 0.78 when 97% items are allowed (chosen for k and λ).
  - β goes from 0.12 to 0.34 (chosen for k, β and λ). The selection then mixes 16 items at 95% or more with mostly 60–75% items.
  - The 97% answers in 1b are extrapolated from M6's shape, which held out of sample in 1a to S = 3.00.
- **β per person is barely measurable:** at most 0.34.
- **γ:** 0.51 when chosen for, and 0.53 with priors of 2–98%, which lie outside the data.
- **The earlier least-squares β:**
  - on the 97% test: 0.68 with true k, 0.53 with λ and 0.37 with β;
  - on items capped at 80%: 0.82, 0.34 and 0.06.

**Fixed along the way:** simulated split-half is not monotone in φ, so the first run's calibration returned NaN and the designs built on it were meaningless. Calibration now interpolates at the first crossing (tested), and the run stops if the noise is not finite.

**Limits.**
- Two datasets from one paper.
- Constant Beta noise.
- A person's parameters are assumed uncorrelated.
- Study 1a's individual differences are not described by normal spreads.
- No data reach S = 3.48.

### 2026-12-08 — Design review: do the strong-item gains for λ and β come from the noise model?

**Why.** The design review of evid-reasoning PR 29 (Opus 5.5; Fable credits unavailable) found that the "λ and β need strong items" result is scored in a population that gives several times more answers of 97% or more than people do. With constant Beta noise an answer near the top has little spread, so strong items look precise about λ and β. The out-of-sample match in Study 1a (previous entry) is one fit at its fitted noise, not the population designs are scored in. George chose to restate and add the comparison. It also found that the committed script had lost `fit_by_strength` and `S_BINS` in an edit after the run; both are restored, and regenerating the strength checks reproduces `fit_by_strength.csv` exactly.

**Added.** `population_strength_check.csv` and a table in `summary.md` ("Do the populations answer like people at the top of the scale?"): the share of answers at 97% or more from new people drawn from each generating population, at the fitted noise and at the noise designs are scored with, next to the observed share, plus the share on each design's items at 95% or more.

**Results.**
- **Study 1b M6 population, strongest trials (S = 1.75):** 16.9% at the scored noise and 6.3% at the fitted noise, against 1.6% observed. The M4 population is worse (24.6%).
- **On the 97% items of the design chosen for k, β and λ,** it gives 31%. No data reach those items.
- **The Study 1a M6 population is close to people** (10.5% against 7.8% at S = 3.00), but its spreads are at the search bounds, so it cannot stand in for individual differences.

**Restated** (`summary.md`, point 4): the simulation does not show that the test needs 95–97% items for λ or β. The conclusion for k stands: the 97%-only test is already the worst for k, and would only fall further if strong items carry less information than the model gives them.

**What it suggests, not decided.** A response model whose noise near the ends of the scale matches people (for example, noise that does not shrink toward the bounds), or pilot data at 95–97%, before the item list is fixed for λ and β.

### 2026-12-09 — Can M1–M6 be recovered, and under what response noise?

**Why.** Derek's reviews of PR 29 object to the 97% items, and George agrees. Before arguing over which strong items λ and β need, check whether the plan's six models can be told apart at all on a design built to plan §3.4 without them: priors 5–95% including 50%, strengths 0–1.6, uninformative evidence at every prior, 30 items. Exploratory: plan §7 leaves the conditions of the plan's design simulation to Derek.

**What.** `scripts/recover_conservatism_models.py`. People drawn from the Study 1b full-range fits of M1–M6 (200 per dataset, 6 replications), the same people under every noise condition. Four noise types at three levels set by the SD of a report whose mean is 50% (0.09, 0.135, 0.20): Beta; logit-normal; logit-normal with σ rising as S^0.25; Beta with 3% random reports and rounding to 1/5/10 points (shares from Study 1b). Every dataset is fitted with all six models under the matching noise family and under Beta (3,888 fits, about 3 hours on 12 workers). A follow-up check (`--ends`) refits M1, M2 and M5 data with and without λ under three ways of handling the reports. Output: `results/probability_updating/model_recovery/` (`recovery.csv`, `ends_check.csv`, `summary.md`).

**Found.**
- **The ends of the scale make λ look present when it is not.** With the right noise family, data from the models without distortion (M1, M2, M5) go to the same model with λ in 94% of datasets, with fitted λ ≈ 0.975 and a lead of roughly 170–240 AIC points under Beta. Without whole-percent rounding the lead falls to 4–10 points; keeping whole percents but dropping the 5% and 95% priors, it falls to 0–3. The cause is that Bayesian answers near 1% and 99% at the extreme priors cannot be reported in whole percents, and the clip to [0.5%, 99.5%] puts them at the boundary. The design has no 97% items; the extreme priors are enough.
- **The update rule (Bayes / k / k and β) is recovered** once each model is paired with its λ version: 95% with the matching noise family, 97% for rounded Beta noise with random reports. Fitting Beta to logit-normal data drops it to 49%, and when the noise rises with strength the Beta fit calls 99% of datasets M6.
- **Per person:** r² 0.68–0.93 for k, 0.67–0.96 for λ, 0.11–0.50 for β (matched fits, by noise type and level).
- **Population medians are recovered everywhere.** The SD of logit λ is underestimated by the Beta fit as noise rises (1.44 true; 1.29, 1.11, 0.79), but not by the logit-normal fit to logit-normal data (1.40, 1.41, 1.36).

**Not checked.** Whether the λ estimates from the Study 1b fits (same clipping) carry some of this artifact.

**What it suggests, not decided.** A likelihood that treats each report as the interval it was rounded from, censored at 0 and 100, before any model comparison that includes λ. Or keep every item's Bayesian answer within about 5–95%. Then rerun this recovery. The noise family matters more than its level: a wrong one is what turns the update-rule comparison over.

### 2026-12-10 — M1–M6 recovery with the ends of the scale censored

**Why.** The previous entry traced the false λ to whole-percent answers at the 5% and 95% priors, clipped to [0.5%, 99.5%] before a density fit. George asked for a likelihood that censors the ends and a rerun.

**What.** In `recover_conservatism_models.py`, a report within 2 points of 0 or 100 now counts as the probability of the interval it was rounded from ([r − 0.5, r + 0.5]%, with [0, 0.5]% and [99.5, 100]% at the ends); other reports count by their density. Same design, people, noise conditions and 3,888 fits as before (about 8 hours on 12 workers; the interval probabilities make each fit about 2.4 times slower). The first run is kept as `recovery_clipped.csv`. Figures: `model_choice.png`, `parameter_recovery.png` (`scripts/plot_model_recovery.py`, run with `uv run --with matplotlib`).

**Found.**
- **Censoring removes the false λ.** In the check on the ends, λ now loses by 4–8 AIC points for data without it (fitted λ 0.999), against winning by 170–240 when clipped.
- **With whole-percent answers and the right noise family, all six models are recovered:** 93% of datasets (M1 91%, M2 96%, M3 85%, M4 89%, M5 94%, M6 100%), against 49% when clipped. The remaining errors add a parameter (M3 → M4, M4 → M6). The worst cell is M3 under rising logit-normal noise at the as-fitted level (50%, going to M4).
- **Heaped answers bring the false λ back.** With 54% of answers rounded to 5 or 10 points and 3% random answers, fitted as if rounded to the whole percent, data without λ are recovered in 0%, 17% and 83% of datasets at low, as-fitted and high noise.
- **The wrong noise family still overturns the comparison:** Beta fitted to logit-normal data picks a model with λ in 100% of datasets, and M6 in 99% when the noise rises with strength.
- **Per person, r² is unchanged** (k 0.68–0.93, λ 0.69–0.96, β 0.11–0.50). **The spread of λ is now recovered under Beta noise** (SD of logit λ 1.40–1.62 against 1.44 true); its shrinkage in the first run was the ends too.

**What it suggests, not decided.** For the plan's model comparison: censor the ends, model heaping (answers as intervals of the width people rounded to), and settle the noise family on pilot data before comparing M1–M6. The λ estimates from the Study 1b fits used the same clipping and should be refitted with censored ends.

### 2026-12-10 — Design review: do the recovery rates hold for the plan's model comparison?

**Why.** The design review of the recovery snapshot in evid-reasoning PR 29 (design reviewer on Opus 5.5; Fable credits unavailable), before commit.

**Found and answered.**
- **The recovery rates are for AIC on the marginal likelihood, and for nested pairs the penalty does the work.** When the smaller model of a nested pair generated the data, the larger model's log marginal likelihood is within about 1 of the smaller one's (median −0.83 to −0.13) and higher in 30–44% of datasets, so the 91–96% recovery of the simpler models comes from AIC's 2 points per parameter. The plan compares models by PSIS-LOO (§3.6), which has no fixed penalty and no rule for a difference near zero. Fixed in the write-up: point 2 now says so, and that only the large margins (the ends of the scale, the wrong noise family) carry over. Left open for George and Derek: whether to rerun some nested-null cells with PSIS-LOO and a stated ELPD/SE rule, and whether the plan needs a tie rule for nested models.
- **The spread of λ is recovered only with the matching noise family.** Beta fitted to logit-normal data gives an SD of logit λ of 0.86–1.25 against 1.44 true. Fixed in point 6.
- **Also noticed, corrected here:** the 5–95% priors come from the design-criteria document, not plan §3.4, which asks only for priors away from 50% (point 1 now says so). The 2026-12-09 entry's "Bayesian answers near 1% and 99%" is half right: evidence always points toward the event, so at the 5% prior the Bayesian answers are about 5–21%, and only the noise around them reaches the bottom of the scale; at the 95% prior they reach about 99%. Each cell has 6 replications, so the worst cell's 50% is 3 of 6 datasets (point 2 now says so).

### 2026-12-10 — Held-out repeat test: which response-noise family fits people's answers?

**Why.** The recovery simulation found that the noise family matters more than its level: the wrong family overturns the M1–M6 comparison. George asked how to tell noise families apart on human data without assuming an updating model. The study data already contain repeats: the same person shown the same prior and evidence more than once.

**What.** `scripts/noise_family_repeats.py`, tests in `tests/test_noise_family_repeats.py`. A cell is one person × prior × log LR answered at least twice (round 0). Five studies: Augenblick 1a and 1b, Enke & Graeber A and B, Xie & Hayes 3 (11-point slider). Each cell's mean answer is free: it is integrated over a population distribution on a 120-point grid, estimated by EM without a shape, so no updating model enters. Around it, every family has the same answer process:
- an exact copy of the previous answer to the cell;
- heaping on 1, 5 or 10 points, with each answer scored as the interval it was rounded from (fixed 10-point grain for the slider);
- lapses, capped at 20%.

Families compared:
- normal on the probability scale, truncated (a = 0);
- Beta with constant precision (a = 1);
- logit-normal (a = 2);
- "general": Beta with precision φ0·[μ(1−μ)]^(1−a), a free in (−1, 5), so variance is about [μ(1−μ)]^a;
- "general+S": as general, with the SD scaled by exp(c·|log LR|).

Score: 5-fold cross-validation by person. Each held-out answer is predicted from the other answers in its cell. Differences are log scores summed over answers, with a paired SE over people. Simulation check (`--check`): answers simulated from each named family's fit to each study, same cells, then put through the same test. Output: `results/probability_updating/noise_family/` (`summary.md`, `scores.csv`, `params.csv`, `check.csv`; study-level only). Figures: `held_out_scores.png`, `exponent_recovery.png` (`scripts/plot_noise_family.py`, run with `uv run --with matplotlib`).

**Fitting fix before the results.** The first full run alternated Nelder-Mead with 10 EM steps inside every evaluation, so the objective moved under the optimizer, and it had one start. It stopped early: general fitted worse than Beta on Augenblick 1a although it contains Beta, and on simulated logit-normal data its a went to the −1 bound. Fitting now alternates noise parameters (mixing distribution fixed) and EM to convergence, so the fit can only improve, with starts at a = 0, 1, 2 and 3 (two answer-process starts for the named families). In-sample, general now fits at least as well as Beta in every study; a test checks this. The simulation check went from 10 to 12 of 15 correct.

**Found** (held-out difference from the best named family, SE in brackets):
- **Enke & Graeber A** (500 people, 4,333 answers; the one study where the simulation check separates all three families with margins of 24–46): logit-normal is best. Beta is −60 (24) and probability-normal −105 (30). General fits a = 2.46 and scores +3 (13), with no gain from strength (−11 (23)). In the check, general recovered a = 1.49, 2.23 and 0.28 for Beta, logit-normal and probability-normal data.
- **Augenblick 1b** agrees: logit-normal is best, Beta −10 (7), probability-normal −48 (15), general a = 1.88. The check was right for all three families, but the logit-normal-versus-Beta margin there is small (2.6 (8.8)).
- **Augenblick 1a, Enke & Graeber B and Xie & Hayes 3 do not decide.** The check's margins are within about 1 SE, and it picked the wrong family in 3 cases (Beta data called logit-normal or probability-normal). The slider's 11 values carry almost no information about the shape.
- **Strength-dependent spread** wins held-out in Enke & Graeber B (+62 (18), with general's a at the upper bound of 5) and leans that way in Augenblick 1a (+41 (26), c = 0.44). It loses in Augenblick 1b (−29 (35)) and Xie & Hayes 3 (−45 (10)). Mixed; and its fold fits are unstable (large SEs).
- **The answer process is large.** Exact copies are 19–45% of repeat answers in the open-response studies (0 for the slider), and 5- and 10-point heaping takes 58–95% of answers. Lapse rates are 4–14%, and they trade off against the noise family (probability-normal in Enke & Graeber B fits 0.4%).

**Caveats.** The repeats are not disguised, so copying may reflect memory of the earlier answer rather than the noise model; the copy component absorbs exact repeats but not near-repeats. Heaping is per answer, not a per-person trait. The free cell mean assumes a person's mean is the same across repeats (no learning between them). With 2–3 answers per cell, the shape is identified mostly by how spread changes with the mean across cells.

**What it suggests, not decided.** Where the data can decide, the spread follows logit-normal (a ≈ 2), not probability-normal or constant-precision Beta. That is the noise family under which the recovery simulation's Beta fits went wrong, so the plan's model comparison should not use Beta noise by default. Whether the spread also grows with evidence strength is open. A pilot with disguised repeats spread over the scale, including items with the same Bayesian answer reached by different priors and strengths, would settle both.
