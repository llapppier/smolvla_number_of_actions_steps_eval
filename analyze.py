#!/usr/bin/env python3
"""
analyze.py — Study 1 tables, figures and report from an evalrun.py log.

    python analyze.py results/study_01/study_01.jsonl [outdir]
    python analyze.py results/new/new.jsonl [outdir] --vs results/base/base.jsonl

--vs adds a paired comparison against a baseline run of the same suite
(Paper 2: fine-tuned vs base SmolVLA). Episodes are matched on (task, state,
repeat); evalrun.py's seed depends on exactly these, so matched episodes saw
the same initial state and the same flow noise. With one repeat per state the
run-to-run range and the variance split cannot be computed; the report then
gives rates and Wilson intervals only (plus the paired comparison, if asked).

Outputs go to an analysis/ folder beside the log by default, so everything for
one run stays in its folder, with the log itself kept apart from what is derived:

    results/study_01/study_01.jsonl  ->  results/study_01/analysis/
    summary.txt           everything printed to the terminal, kept
    per_task.csv          one row per task: estimate, CIs, protocol band
    variance.csv          scene vs policy variance decomposition per task
    fig1_per_task.png     the paper figure — protocol band per task
    fig2_suite_mean.png   suite-mean protocol band, published numbers marked
    fig3_width_vs_n.png   how the band narrows with rollouts per state
    fig4_states.png       per-state rates — scene difficulty spread
    fig5_steps.png        episode length, successes vs timeouts
    paired_vs_<base>.csv  with --vs: per task and suite, B = this log, A = baseline
    overall_part.json     this suite's repeat-0 outcomes, read by the overview

and, next to the suite folders (results/ above), rebuilt after every run from
all overall_part.json files found in the suite folders:

    overall_comparison.csv / .txt   the STANDARD RUN (repeat 0) only: one row
                                    per suite and an overall row, per model,
                                    rate with Wilson CI; with --vs also the
                                    paired difference (CI) and exact McNemar.
                                    A model = the log name with its suite name
                                    taken out ("ft_libero_goal" -> "ft_*").

The analysis is deterministic: the RNG seed, input file hash and draw count
are recorded in summary.txt, so a rerun reproduces every number exactly.
═══════════════════════════════════════════════════════════════════════════
  COLUMN REFERENCE

  UNITS ARE IN THE COLUMN NAME. Three suffixes, no exceptions:
      _pct   a rate or interval endpoint, 0-100
      _pp    a width or difference, in percentage points
      _var   a variance of a proportion, squared-fraction units (0-0.25)
  A rate of 71.2 and a width of 22.0 are not the same kind of number: the
  first is a position, the second is a distance. Never compare them directly.

  ---- per_task.csv --------------------------------------------------------

  task            Task index within the suite (0-9 for most LIBERO suites).

  n               Episodes actually run. Normally states x repeats. Lower
                  means some failed to execute and were excluded; nothing is
                  ever imputed.

  rate_pct        Observed success rate over all n episodes. Your best point
                  estimate of this policy's true rate on this task.

  wilson_lo_pct / wilson_hi_pct
                  95% Wilson score interval on rate_pct.
                  ANSWERS: "given my n episodes, where is the true rate?"
                  Preferred over the textbook Wald interval, which misbehaves
                  near 0 and 1 — at 48/50 Wald gives an upper limit of 101.4%.
                  Cite: Wilson (1927); Brown, Cai & DasGupta (2001).

  cp_lo_pct / cp_hi_pct
                  95% Clopper-Pearson interval — same question, from exact
                  binomial tails instead of a normal approximation. Slightly
                  conservative. A cross-check: if it disagrees materially
                  with Wilson, the normal approximation is straining.
                  Cite: Clopper & Pearson (1934).

  proto_once_pct  The standard run as actually executed: repeat 0 at every
                  state, one rollout per state. The number you would have
                  published had you stopped after the first pass.

  proto_lo_pct / proto_hi_pct                            *** THE HEADLINE ***
                  Run-to-run range: where 95% of single standard runs (one
                  rollout per shipped initial state) land when only the seed
                  changes. rate_pct +/- 1.96 SD, clipped to 0-100, with
                      SD = sqrt( sum_s k_s (n_s - k_s) / (n_s (n_s - 1)) ) / S
                  over the S states of the task (k_s successes in n_s repeats
                  at state s). Analytic and unbiased; the same estimator as
                  analyze_plus.py. (Earlier versions drew one repeat per state
                  B times, which understates the variance by the factor
                  1 - 1/n and gave ranges ~5% too narrow at n = 10.)
                  ANSWERS: "what number would a paper have printed?"
                  All spread here is policy stochasticity at fixed states —
                  for a deterministic policy this range collapses to zero.
                  Not a confidence interval: it does not shrink with more data.

  proto_width_pp  2 x 1.96 x SD (before clipping). The number to hold against
                  the size of improvements claimed in the literature (2-5 pp).

  proto_min_pct / proto_max_pct
                  Most extreme values over B resampled standard runs (one
                  observed repeat drawn per state). DESCRIPTIVE ONLY —
                  extremes grow with B, so they are not a stable statistic.
                  Fine for a sentence ("could be reported as X or as Y"),
                  never as an interval, and always quote B alongside.

  stateboot_width_pp
                  Width of a band that ALSO bootstraps which states you got,
                  treating the shipped 50 as a sample rather than as the
                  fixed test set.
                  ANSWERS: "what if the benchmark shipped a different 50?"
                  Wider. A robustness paragraph, not the headline — everyone
                  shares the same 50. But it is the ONLY uncertainty left for
                  a deterministic policy, where proto_width_pp would be 0.
                  Still computed by resampling (states and repeats).

  once_wilson_lo_pct / once_wilson_hi_pct
                  95% Wilson interval on proto_once_pct, from that single run
                  alone: the interval a paper reporting one run should print.

  proto_sd_pp     The SD above, in percentage points.

  p_diff2_pct     Chance that two independent standard runs differ by >= 2 pp.
                  Normal approximation, D ~ N(0, 2 SD^2), with a continuity
                  correction of half a score step (100/S pp for S states).

  mdd_pp          Minimum detectable difference between two single standard
                  runs at 80% power, alpha = 0.05: (z_0.975 + z_0.80) sqrt(2) SD.

  The last row, task = "all", is the suite: pooled rate, repeat-0 suite score,
  and SD_suite = sqrt(sum_t SD_t^2) / T over the T tasks (the suite score is
  the mean of the task scores, which are independent).

  ---- paired_vs_<base>.csv (with --vs) ------------------------------------

  rate_a_pct / rate_b_pct
                  A = the --vs baseline, B = this log, over matched episodes
                  only (repeats present in both logs).
  diff_pp         B - A. Equals the mean of the per-episode differences.
  diff_lo_pp / diff_hi_pp
                  95% CI from a cluster bootstrap over scenes, i.e. (task,
                  state) cells: repeats at one state share a scene, so they
                  are not independent. Scenes are treated as the fixed test
                  set, as everywhere in this script. Same estimator as
                  analyze_plus.py --paired (there the cluster is a variant).
  task_lo_pp / task_hi_pp   (suite row only)
                  Wider CI from a bootstrap over TASKS: "would the gain hold
                  on a different set of tasks?" A robustness sentence, not the
                  headline; with 10 tasks it is coarse.
  a_only / b_only Episodes only A (only B) solved. The whole difference lives
                  in these two counts.
  mcnemar_p       Exact McNemar test (binomial on a_only vs b_only). Exact only
                  at one repeat per state; with more, repeats of a state are
                  not independent pairs and the bootstrap CI is the one to use.

  ---- variance.csv --------------------------------------------------------

  Splits episode-level variance into its two sources via the law of total
  variance on a two-level nested design (repeats nested within states).
  Method-of-moments estimator. Cite: Searle, Casella & McCulloch (1992).

  task            As above.

  p_bar_pct       Episode-weighted mean success rate. Equals rate_pct when
                  every cell has the same repeat count; differs slightly
                  when one does not.

  scene_var       Variance from WHICH initial state you got — some scenes are
                  genuinely harder than others. Clamped at 0.

  scene_var_raw   The same estimate BEFORE clamping. Method of moments can go
                  negative when true scene variance is near zero; that is a
                  known property, not a bug. A negative raw value is itself a
                  finding and should be reported, not hidden.

  policy_var      Remaining variance: the policy's own stochasticity at a
                  FIXED state. For SmolVLA, the flow-matching noise draw.
                  Computed as p_bar(1 - p_bar) - scene_var.

  icc_scene_pct                                 *** THE REGIME DIAGNOSTIC ***
                  scene_var / (scene_var + policy_var), as a percentage.
                  Intraclass correlation: the share of episode-outcome
                  variance that is scene rather than policy. Report this, not
                  the raw variances, which are in squared-proportion units
                  and mean nothing to a reader. The last row, task = "all",
                  holds the pooled p_bar and the mean of each column over tasks.
                    ~100  all variance is scene  -> effectively deterministic
                    ~0    all variance is policy -> protocol reruns disagree
                  Also says where to spend compute: a low value means extra
                  rollouts per state buy more precision than extra states.
 ═══════════════════════════════════════════════════════════════════════════
 ═══════════════════════════════════════════════════════════════════════════
  HOW TO READ THE NUMBERS

  1. WILSON vs PROTO. Wilson is YOUR uncertainty from n=500. Proto is a
     PAPER'S uncertainty from n=50. Proto is always wider, by roughly
     sqrt(500/50) ~ 3.2, and that gap is the whole study.

  2. COMPARE LIKE WITH LIKE. Papers report per-SUITE averages, so the honest
     comparison against published gains is the suite-mean band, not the
     per-task band. The per-task band is ~3x wider, and using it to argue
     about suite-level claims is overclaiming — a reviewer will catch it.

  3. HALVING A BAND COSTS 4x THE COMPUTE. Standard error goes like
     1/sqrt(n). fig3 shows this on your data; it is why protocol design
     matters more than buying GPU time.

  4. NEAR THE CEILING, BANDS SHRINK FOR A BORING REASON. Binomial variance
     is p(1-p), maximal at 50% and near zero at 99%. A policy at 98% shows
     narrow bands regardless of protocol. Never read a narrow band as
     evidence of a careful protocol without checking the rate.

  5. OVERLAPPING INTERVALS DO NOT MEAN "NO DIFFERENCE". Two 95% intervals
     can overlap while a paired test rejects. To compare two configurations,
     run the paired test on shared states (McNemar), not an eyeball
     comparison of error bars.

  6. THE DISAGREEMENT RATE IS THE QUOTABLE NUMBER. "Evaluate the same policy
     twice and the two numbers differ by >= 5 pp more than half the time"
     lands harder than any interval, and it is computed below.

  7. CHECK icc_scene FIRST. It tells you which regime you are in, and the
     headline claim is conditional on it. Low icc -> the protocol is not
     reproducible. High icc -> it is reproducible, but still an estimate
     from a small fixed set of scenes.
═══════════════════════════════════════════════════════════════════════════
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import beta, binomtest, norm

B = 10_000        # resampling draws; MC error on a 2.5% endpoint ~ 1/sqrt(B)
SEED = 0
Z = 1.96          # 95% two-sided normal quantile

# Colourblind-safe: blue and orange rather than red and green.
FILL, DARK, ACCENT = "#8ab4d8", "#22475f", "#c8622d"

# Published numbers for this suite, for the marks on fig2. Fill in from your
# literature table; leave empty to omit. Values in percent.
PUBLISHED = {
    # "SmolVLA (paper)": 90.0,
    # "OpenVLA-OFT":     97.6,
}


class Tee:
    """Print to the terminal and keep a copy for summary.txt."""

    def __init__(self):
        self.lines = []

    def __call__(self, s=""):
        print(s)
        self.lines.append(s)

    def save(self, path):
        Path(path).write_text("\n".join(self.lines) + "\n")


# ── loading ──────────────────────────────────────────────────────────────────

def load(path):
    """Returns (last_header, DataFrame of episodes, n_error_records)."""
    header, rows, errors = None, [], 0
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("record") == "header":
            header = rec
        elif "success" in rec:
            rows.append(rec)
        elif "error" in rec:
            errors += 1
    if not rows:
        sys.exit(f"no episodes found in {path}")
    return header, pd.DataFrame(rows), errors


def grid(df, tasks, states, max_rep, say, allow_single=False):
    """Outcomes left-compacted per cell, plus a per-cell count.

    Tolerates missing episodes: a cell with 9 of 10 repeats is a cell with
    n=9, and every statistic below reads its own n. Nothing is imputed.
    """
    if df.duplicated(["task", "state", "repeat"]).any():
        k = int(df.duplicated(["task", "state", "repeat"]).sum())
        sys.exit(f"{k} duplicate (task,state,repeat) rows — the log is corrupt")
    if df["suite"].nunique() > 1:
        sys.exit(f"multiple suites in one file: {sorted(df['suite'].unique())}")

    g = np.zeros((len(tasks), len(states), max_rep), dtype=np.int8)
    n = np.zeros((len(tasks), len(states)), dtype=np.int32)
    ti = {t: i for i, t in enumerate(tasks)}
    si = {s: i for i, s in enumerate(states)}
    for t, s, _r, ok in df[["task", "state", "repeat", "success"]].itertuples(index=False):
        i, j = ti[t], si[s]
        g[i, j, n[i, j]] = ok
        n[i, j] += 1

    if not allow_single and (n < 2).any():
        bad = [(tasks[i], states[j]) for i, j in zip(*np.where(n < 2))]
        sys.exit(f"cells with fewer than 2 repeats, cannot decompose: {bad}")
    if n.min() != n.max():
        say(f"  [note] {int((n < n.max()).sum())} of {n.size} cells have fewer than "
            f"{n.max()} repeats — handled per cell, nothing imputed")
    return g, n


# ── interval estimators ──────────────────────────────────────────────────────

def wilson(k, n, z=Z):
    """Correct near 0 and 1, where the textbook Wald interval is not."""
    if n == 0:
        return (np.nan, np.nan)
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = (z / d) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, c - h), min(1.0, c + h))


def clopper_pearson(k, n, a=0.05):
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return (lo, hi)


# ── run-to-run variability (analytic) ───────────────────────────────────────

def protocol_sd(g_task, n_task):
    """SD of a one-rollout-per-state score. Unbiased; needs every n >= 2.

    Same estimator as analyze_plus.py: the within-state variance p_s(1 - p_s)
    is estimated by k_s(n_s - k_s)/(n_s(n_s - 1)), and the score averages S
    independent outcomes, so Var = sum_s p_s(1 - p_s) / S^2.
    """
    k = g_task.sum(axis=1)
    return float(np.sqrt((k * (n_task - k) / (n_task * (n_task - 1))).sum()) / len(n_task))


# ── resampling (descriptive extremes, state bootstrap and figure shapes only) ─

def protocol_band(g_task, n_task, rng, draws=B):
    """One rollout per state, as the published protocol does. Returns `draws` means.

    Drawing one of the n observed repeats understates the within-state variance
    by the factor 1 - 1/n, so the headline range uses protocol_sd instead.
    """
    ns = g_task.shape[0]
    pick = (rng.random((draws, ns)) * n_task[None, :]).astype(np.int64)
    return g_task[np.arange(ns)[None, :], pick].mean(axis=1)


def state_bootstrap_band(g_task, n_task, rng, draws=B):
    """Also resample which states — treats the shipped set as a sample."""
    ns = g_task.shape[0]
    which = rng.integers(0, ns, size=(draws, ns))
    pick = (rng.random((draws, ns)) * n_task[which]).astype(np.int64)
    return g_task[which, pick].mean(axis=1)


def decompose(g_task, n_task):
    """Split episode-level variance into scene difficulty and policy noise.

    Method of moments on a two-level nested design. The scene term can come
    out negative when true scene variance is near zero; that is a property of
    the estimator, so the raw value is reported beside the clamped one.
    """
    p_s = g_task.sum(axis=1) / n_task
    p_bar = g_task.sum() / n_task.sum()
    between = p_s.var(ddof=1)
    within = (p_s * (1 - p_s) / (n_task - 1)).mean()
    scene_raw = between - within
    scene = max(scene_raw, 0.0)
    total = p_bar * (1 - p_bar)
    return {
        "p_bar_pct": 100 * p_bar,
        "scene_var": scene,
        "scene_var_raw": scene_raw,
        "policy_var": max(total - scene, 0.0),
        "icc_scene_pct": 100 * scene / total if total > 0 else np.nan,
    }


# ── decision-relevant quantities ─────────────────────────────────────────────

def disagreement(sd, n_units, thresholds=(2, 5, 10)):
    """P(two independent standard runs of the SAME policy differ by >= x pp).

    The difference of two runs is ~ N(0, 2 SD^2). A score over n_units states
    moves in steps of 100/n_units pp, so each threshold gets a continuity
    correction of half a step.
    """
    out = {}
    for x in thresholds:
        edge = max(x - 50.0 / n_units, 0.0)
        out[x] = 0.0 if sd <= 0 else float(2 * norm.sf(edge / (100 * sd * np.sqrt(2))))
    return out


def mde_pp(sd, power=0.8, alpha=0.05):
    """Smallest true gap two single runs could detect, at the stated power:
    (z_{1-a/2} + z_{power}) * sqrt(2) * SD, in pp.
    """
    return (norm.ppf(1 - alpha / 2) + norm.ppf(power)) * np.sqrt(2) * sd * 100


# ── tables ───────────────────────────────────────────────────────────────────

def band_row(label, k, nn, sd, n_units, once, draws, sb):
    """One per_task.csv row. `once` holds the repeat-0 outcomes (the standard run)."""
    p = k / nn
    wlo, whi = wilson(k, nn)
    clo, chi = clopper_pearson(k, nn)
    ok, on = int(once.sum()), len(once)
    olo, ohi = wilson(ok, on)
    slo, shi = np.percentile(sb, [2.5, 97.5])
    return {
        "task": label, "n": nn,
        "rate_pct": 100 * p,
        "proto_once_pct": 100 * ok / on if on else np.nan,
        "wilson_lo_pct": 100 * wlo, "wilson_hi_pct": 100 * whi,
        "cp_lo_pct": 100 * clo, "cp_hi_pct": 100 * chi,
        "proto_lo_pct": max(0.0, 100 * (p - Z * sd)),
        "proto_hi_pct": min(100.0, 100 * (p + Z * sd)),
        "proto_width_pp": 100 * 2 * Z * sd,
        "proto_min_pct": 100 * draws.min(), "proto_max_pct": 100 * draws.max(),
        "stateboot_width_pp": 100 * (shi - slo),
        "once_wilson_lo_pct": 100 * olo, "once_wilson_hi_pct": 100 * ohi,
        "proto_sd_pp": 100 * sd,
        "p_diff2_pct": 100 * disagreement(sd, n_units, (2,))[2],
        "mdd_pp": mde_pp(sd),
    }


def per_task_table(g, n, tasks, rng, df):
    """Per-task rows plus the suite row (task = "all")."""
    first = df[df["repeat"] == 0]
    rows, sds, bands, sbs = [], [], [], []
    for i, t in enumerate(tasks):
        sd = protocol_sd(g[i], n[i])
        band = protocol_band(g[i], n[i], rng)
        sb = state_bootstrap_band(g[i], n[i], rng)
        sds.append(sd)
        bands.append(band)
        sbs.append(sb)
        rows.append(band_row(t, int(g[i].sum()), int(n[i].sum()), sd, g.shape[1],
                             first.loc[first["task"] == t, "success"], band, sb))
    sd_suite = float(np.sqrt(np.sum(np.square(sds))) / len(tasks))
    rows.append(band_row("all", int(g.sum()), int(n.sum()), sd_suite, g.shape[0] * g.shape[1],
                         first["success"], np.mean(bands, axis=0), np.mean(sbs, axis=0)))
    return pd.DataFrame(rows)


def variance_table(g, n, tasks):
    rows = []
    for i, t in enumerate(tasks):
        d = decompose(g[i], n[i])
        d["task"] = t
        rows.append(d)
    cols = ["task", "p_bar_pct", "scene_var", "scene_var_raw",
            "policy_var", "icc_scene_pct"]
    vt = pd.DataFrame(rows)[cols]
    suite = {"task": "all", "p_bar_pct": 100 * g.sum() / n.sum()}
    suite.update({c: vt[c].mean() for c in cols[2:]})
    return pd.concat([vt, pd.DataFrame([suite])], ignore_index=True)


# ── figures ──────────────────────────────────────────────────────────────────

def fig_per_task(g, n, tasks, pt, rng, out):
    bands = [protocol_band(g[i], n[i], rng) * 100 for i in range(len(tasks))]
    fig, ax = plt.subplots(figsize=(1.0 * len(tasks) + 3, 4.6))
    for b in ax.violinplot(bands, showextrema=False, widths=0.8)["bodies"]:
        b.set_facecolor(FILL)
        b.set_alpha(0.75)
        b.set_edgecolor("none")
    x = np.arange(1, len(tasks) + 1)
    ax.vlines(x, pt["proto_lo_pct"], pt["proto_hi_pct"], color=DARK, lw=1.6, zorder=4,
              label="run-to-run range (analytic, 95%)")
    ax.scatter(x, pt["rate_pct"], color=ACCENT, zorder=5, s=28,
               label=f"point estimate (n≈{int(pt['n'].mean())} per task)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"T{t}" for t in tasks])
    ax.set_ylabel("success rate (%)")
    ax.set_title("What a 50-episode evaluation would have reported\n"
                 f"violins: {B:,} resampled runs; lines: analytic range", fontsize=11)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_suite_mean(g, n, rng, out, lo, hi):
    """Histogram of resampled suite means; the shaded range is the analytic one."""
    suite = np.stack([protocol_band(g[i], n[i], rng)
                      for i in range(g.shape[0])]).mean(axis=0) * 100
    point = g.sum() / n.sum() * 100
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    ax.hist(suite, bins=60, color=FILL, edgecolor="none")
    ax.axvspan(lo, hi, color=DARK, alpha=0.12,
               label=f"95% band {lo:.1f}-{hi:.1f} ({hi - lo:.1f} pp)")
    ax.axvline(point, color=ACCENT, lw=2, label=f"full-pool estimate {point:.1f}%")
    for name, val in PUBLISHED.items():
        ax.axvline(val, color="#555", ls="--", lw=1.2)
        ax.text(val, ax.get_ylim()[1] * 0.96, f" {name}", rotation=90,
                va="top", fontsize=8, color="#555")
    ax.set_xlabel("reported suite mean (%)")
    ax.set_ylabel(f"draws (of {B:,})")
    ax.set_title("Suite mean under the 50-episode protocol", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_width_vs_n(g, n, out):
    """Analytic width of the suite range with r rollouts per state: SD / sqrt(r)."""
    reps = [1, 2, 5, 10, 20, 50]
    sd1 = np.sqrt(np.sum([protocol_sd(g[i], n[i]) ** 2 for i in range(g.shape[0])])) / g.shape[0]
    widths = [100 * 2 * Z * sd1 / np.sqrt(r) for r in reps]

    total = [r * g.shape[1] for r in reps]
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.plot(total, widths, "o-", color=DARK, lw=1.8)
    for x, y in zip(total, widths):
        ax.annotate(f"{y:.1f} pp", (x, y), textcoords="offset points",
                    xytext=(0, 9), ha="center", fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks(total)
    ax.set_xticklabels([str(t) for t in total])
    ax.set_xlabel("episodes per task")
    ax.set_ylabel("95% band width (pp)")
    ax.set_title("Halving the band costs four times the episodes", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_states(g, n, tasks, vt, out):
    ncol = 5
    nrow = int(np.ceil(len(tasks) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.3 * ncol, 2.2 * nrow),
                             sharey=True, squeeze=False)
    for i, t in enumerate(tasks):
        ax = axes[i // ncol][i % ncol]
        p_s = np.sort(g[i].sum(axis=1) / n[i])[::-1] * 100
        ax.bar(range(len(p_s)), p_s, color=FILL, width=1.0)
        ax.axhline(g[i].sum() / n[i].sum() * 100, color=ACCENT, lw=1.2)
        icc = vt.loc[vt.task == t, "icc_scene_pct"].iloc[0]
        ax.set_title(f"T{t}   scene {icc:.0f}%", fontsize=9)
        ax.set_xticks([])
        ax.spines[["top", "right"]].set_visible(False)
    for j in range(len(tasks), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    fig.suptitle("Success rate per initial state, sorted — flat means policy noise "
                 "dominates, steep means scene difficulty does", fontsize=10)
    fig.supylabel("success rate (%)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_steps(df, out):
    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    ok, no = df.loc[df.success == 1, "steps"], df.loc[df.success == 0, "steps"]
    bins = np.linspace(0, df["steps"].max(), 60)
    ax.hist(ok, bins=bins, color=FILL, alpha=0.9, label=f"success (n={len(ok)})")
    ax.hist(no, bins=bins, color=ACCENT, alpha=0.75, label=f"failure (n={len(no)})")
    ax.set_xlabel("steps")
    ax.set_ylabel("episodes")
    ax.set_title("Episode length — a spike at the horizon means timeouts", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


# ── main ─────────────────────────────────────────────────────────────────────

def full_report(g, n, tasks, df, rng, out, say):
    """The Study 1 report: needs >= 2 repeats per state. Unchanged from Paper 1."""
    table = per_task_table(g, n, tasks, rng, df)
    vtable = variance_table(g, n, tasks)
    table.round(4).to_csv(out / "per_task.csv", index=False)
    vtable.round(6).to_csv(out / "variance.csv", index=False)
    pt, sr = table.iloc[:-1], table.iloc[-1]          # task rows, suite row
    vt = vtable.iloc[:-1]

    say("\n-- per task --------------------------------------------------------")
    say(f"{'task':>5} {'pooled':>7} {'1 run':>7} {'Wilson (full pool)':>20} "
        f"{'run-to-run (95%)':>19} {'width':>8}")
    for _, r in pt.iterrows():
        say(f"{int(r.task):>5} {r.rate_pct:>6.1f}% {r.proto_once_pct:>6.1f}% "
            f"{r.wilson_lo_pct:>8.1f}-{r.wilson_hi_pct:<11.1f} "
            f"{r.proto_lo_pct:>8.1f}-{r.proto_hi_pct:<10.1f} "
            f"{r.proto_width_pp:>6.1f}pp")
    say("  pooled: every episode you ran.")
    say("  1 run:  repeat 0 at each state, one rollout per state. This is the")
    say("          number you would have published had you stopped after one pass.")
    say("  Wilson: where the true rate is, given the pooled episodes.")
    say("  Run-to-run: where a single 50-episode run lands when only the seed")
    say("          changes (analytic, rate +/- 1.96 SD). Always wider than Wilson.")

    sd_suite = sr.proto_sd_pp / 100
    pos = norm.cdf((sr.proto_once_pct - sr.rate_pct) / sr.proto_sd_pp) if sd_suite > 0 else 0.5
    say("\n-- suite mean ------------------------------------------------------")
    say(f"  full pool ({int(sr.n)} episodes)   {sr.rate_pct:.2f}%   "
        f"Wilson {sr.wilson_lo_pct:.2f}-{sr.wilson_hi_pct:.2f}")
    say(f"  standard run (repeat 0)        {sr.proto_once_pct:.2f}%   "
        f"Wilson {sr.once_wilson_lo_pct:.2f}-{sr.once_wilson_hi_pct:.2f}   "
        f"(sits at the {100 * pos:.0f}th percentile of the range)")
    say(f"  run-to-run range (analytic)    {sr.proto_lo_pct:.2f}-{sr.proto_hi_pct:.2f}   "
        f"({sr.proto_width_pp:.2f} pp wide, SD {sr.proto_sd_pp:.2f} pp)")
    say(f"  extremes over {B:,} draws      {sr.proto_min_pct:.2f}-"
        f"{sr.proto_max_pct:.2f}   (descriptive only, grows with draw count)")
    say("  Compare published gains against THIS range, not the per-task one —")
    say("  papers report suite averages, and the per-task range is ~3x wider.")

    say("\n-- can this protocol tell two policies apart? ----------------------")
    say("  Same policy evaluated twice: how often do the two numbers differ by")
    say(f"{'':26} {'>=2 pp':>9} {'>=5 pp':>9} {'>=10 pp':>9}")
    task_sd = pt.iloc[0].proto_sd_pp / 100
    for label, sd, units in [("one task (task %d)" % tasks[0], task_sd, g.shape[1]),
                             ("the suite mean", sd_suite, g.shape[0] * g.shape[1])]:
        d = disagreement(sd, units)
        say(f"  {label:24} {100 * d[2]:>8.0f}% {100 * d[5]:>8.0f}% "
            f"{100 * d[10]:>8.0f}%")
    say("\n  Smallest true gap detectable at 80% power, alpha=0.05:")
    say(f"    per task     {mde_pp(task_sd):>5.1f} pp")
    say(f"    suite mean   {mde_pp(sd_suite):>5.1f} pp")
    say("  Published improvements smaller than the suite-mean figure are not")
    say("  distinguishable from noise under this protocol.")

    say("\n-- where the variance lives ----------------------------------------")
    say(f"{'task':>5} {'mean':>7} {'scene_var':>11} {'policy_var':>12} "
        f"{'scene share':>13}")
    for _, r in vt.iterrows():
        flag = "  (raw < 0)" if r.scene_var_raw < 0 else ""
        say(f"{int(r.task):>5} {r.p_bar_pct:>6.1f}% {r.scene_var:>11.4f} "
            f"{r.policy_var:>12.4f} {r.icc_scene_pct:>11.1f}%{flag}")
    icc = vt["icc_scene_pct"].mean()
    say(f"\n  On average {icc:.0f}% of episode-outcome variance is which initial "
        f"state you")
    say(f"  got; the other {100 - icc:.0f}% is the policy's own stochasticity at a "
        f"fixed state.")
    if icc < 35:
        say("  -> Stochastic regime. The protocol is not reproducible: rerunning it")
        say("     unchanged gives a different number. Extra rollouts per state buy")
        say("     more precision than extra states would.")
    elif icc > 65:
        say("  -> Scene-dominated, close to deterministic. The protocol IS")
        say("     reproducible; the open question is whether these states represent")
        say("     the task — see stateboot_width_pp.")
    else:
        say("  -> Mixed regime. Report both bands; neither source dominates.")

    fig_per_task(g, n, tasks, pt, rng, out / "fig1_per_task.png")
    fig_suite_mean(g, n, rng, out / "fig2_suite_mean.png", sr.proto_lo_pct, sr.proto_hi_pct)
    fig_width_vs_n(g, n, out / "fig3_width_vs_n.png")
    fig_states(g, n, tasks, vt, out / "fig4_states.png")
    fig_steps(df, out / "fig5_steps.png")


def rates_only(df, tasks, out, say):
    """One repeat per state: rates and Wilson intervals; nothing that needs repeats."""
    rows = []
    for t in tasks + ["all"]:
        d = df if t == "all" else df[df.task == t]
        k, nn = int(d.success.sum()), len(d)
        lo, hi = wilson(k, nn)
        rows.append({"task": t, "n": nn, "rate_pct": 100 * k / nn,
                     "wilson_lo_pct": 100 * lo, "wilson_hi_pct": 100 * hi})
    table = pd.DataFrame(rows)
    table.round(4).to_csv(out / "per_task.csv", index=False)
    say("\n-- per task (one repeat per state) --------------------------------")
    say("  The run-to-run range and the variance split need >= 2 repeats per")
    say("  state; with one, only rates and Wilson intervals are meaningful.")
    say(f"{'task':>5} {'rate':>7} {'Wilson 95%':>15} {'n':>6}")
    for _, r in table.iterrows():
        say(f"{str(r.task):>5} {r.rate_pct:>6.1f}% {r.wilson_lo_pct:>7.1f}-{r.wilson_hi_pct:<6.1f} "
            f"{int(r.n):>6}")
    fig_steps(df, out / "fig5_steps.png")


def _boot_diff(diff, groups, rng):
    """95% CI of sum(diff)/n, resampling whole groups (clusters) with replacement."""
    agg = diff.groupby(groups).agg(["sum", "size"])
    s, z = agg["sum"].to_numpy(float), agg["size"].to_numpy(float)
    if len(s) < 2:
        return (np.nan, np.nan)
    idx = rng.integers(0, len(s), size=(B, len(s)))
    return tuple(np.percentile(s[idx].sum(axis=1) / z[idx].sum(axis=1), [2.5, 97.5]))


def paired_vs(df, header, base_path, tasks, out, say):
    """B = this log, A = the baseline; matched on (task, state, repeat)."""
    hb, base, _ = load(base_path)
    if base["suite"].nunique() > 1 or base["suite"].iloc[0] != df["suite"].iloc[0]:
        sys.exit(f"--vs log is suite {sorted(base['suite'].unique())}, "
                 f"this log is {df['suite'].iloc[0]}")
    key = ["task", "state", "repeat"]
    m = base[key + ["success"]].merge(df[key + ["success"]], on=key, suffixes=("_a", "_b"))
    if m.empty:
        sys.exit("no matched (task, state, repeat) episodes between the two logs")

    say(f"\n-- paired comparison: B = this log, A = {Path(base_path).name} --")
    say(f"  {len(m)} matched episodes (same task, state, repeat -> same seed); unmatched: "
        f"{len(df) - len(m)} in this log, {len(base) - len(m)} in the baseline")
    for k in ("gpu", "torch"):
        a = (hb or {}).get("machine", {}).get(k)
        b = (header or {}).get("machine", {}).get(k)
        if a != b:
            say(f"  [warning] {k} differs: baseline {a}, this log {b}. Same seeds no longer")
            say("            give the same episodes; the comparison is then unpaired in effect.")
    da, db_ = (hb or {}).get("determinism"), (header or {}).get("determinism")
    if da != db_:
        say(f"  [warning] determinism settings differ: baseline {da}, this log {db_}")

    rng = np.random.default_rng(SEED)        # own stream: independent of the report above
    rows = []
    for t in tasks + ["all"]:
        d = m if t == "all" else m[m.task == t]
        diff = d.success_b - d.success_a
        b_only = int((diff == 1).sum())
        a_only = int((diff == -1).sum())
        lo, hi = _boot_diff(diff, [d.task, d.state], rng)
        row = {"task": t, "n_pairs": len(d),
               "rate_a_pct": 100 * d.success_a.mean(), "rate_b_pct": 100 * d.success_b.mean(),
               "diff_pp": 100 * diff.mean(), "diff_lo_pp": 100 * lo, "diff_hi_pp": 100 * hi,
               "a_only": a_only, "b_only": b_only,
               "mcnemar_p": binomtest(b_only, a_only + b_only).pvalue if a_only + b_only else 1.0}
        if t == "all":
            tlo, thi = _boot_diff(diff, d.task, rng)
            row.update({"task_lo_pp": 100 * tlo, "task_hi_pp": 100 * thi})
        rows.append(row)
    pc = pd.DataFrame(rows)
    pc.round(5).to_csv(out / f"paired_vs_{Path(base_path).stem}.csv", index=False)

    say(f"{'task':>5} {'A':>7} {'B':>7} {'B-A (95% CI)':>24} {'A only':>7} {'B only':>7} "
        f"{'McNemar p':>10}")
    for _, r in pc.iterrows():
        say(f"{str(r.task):>5} {r.rate_a_pct:>6.1f}% {r.rate_b_pct:>6.1f}%   "
            f"{r.diff_pp:>+6.1f} ({r.diff_lo_pp:+.1f}, {r.diff_hi_pp:+.1f}) "
            f"{r.a_only:>7} {r.b_only:>7} {r.mcnemar_p:>10.2g}")
    s = pc.iloc[-1]
    say(f"  suite CI over tasks instead of scenes: ({s.task_lo_pp:+.1f}, {s.task_hi_pp:+.1f})"
        f" -- would the gain hold on other tasks? (coarse with {len(tasks)} tasks)")
    say("  CI: bootstrap over scenes (task, state). McNemar is exact only at one")
    say("  repeat per state; with more, use the CI.")
    return m


# ── overview across suites (one level up) ────────────────────────────────────
# Standard run only (repeat 0): the number a paper reports, with its CI. The
# paired McNemar test is exact here, since every scene appears once.

SUITE_ORDER = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def write_part(out, log_path, df, m, base_path):
    """This suite's share of the overview: repeat-0 outcomes, paired if --vs."""
    suite = df["suite"].iloc[0]
    first = df[df["repeat"] == 0]
    part = {"suite": suite, "log": Path(log_path).name,
            "group": Path(log_path).stem.replace(suite, "*"),
            "n0": len(first), "k0": int(first.success.sum())}
    if m is not None:
        m0 = m[m["repeat"] == 0]
        part["vs"] = Path(base_path).stem.replace(suite, "*")
        part["vs_log"] = Path(base_path).name
        part["vs_path"] = str(base_path)
        part["pairs"] = m0[["task", "state", "success_a", "success_b"]].astype(int).values.tolist()
    (out / "overall_part.json").write_text(json.dumps(part))


SUITE_NAME = {"libero_spatial": "Spatial", "libero_object": "Object",
              "libero_goal": "Goal", "libero_10": "Long"}


def fmt_rate(v, lo, hi):
    return f"{v:.1f} [{lo:.1f}, {hi:.1f}]"


def fmt_change(v, lo, hi):
    return f"{v:+.1f} [{lo:+.1f}, {hi:+.1f}]"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def render(headers, rows):
    """Plain-text table: first column left-aligned, the rest right-aligned."""
    w = [max(len(str(x)) for x in col) for col in zip(headers, *rows)]
    line = lambda r: "  ".join(str(x).ljust(w[0]) if i == 0 else str(x).rjust(w[i])
                               for i, x in enumerate(r))
    return [line(headers), "  ".join("-" * x for x in w)] + [line(r) for r in rows]


def _paired_stats(parts, rng):
    rows = [[p["suite"], *x] for p in parts for x in p["pairs"]]
    d = pd.DataFrame(rows, columns=["suite", "task", "state", "a", "b"])
    diff = d.b - d.a
    lo, hi = _boot_diff(diff, [d.suite, d.task, d.state], rng)
    after_only, before_only = int((diff == 1).sum()), int((diff == -1).sum())
    alo, ahi = wilson(int(d.a.sum()), len(d))
    return {"n_pairs": len(d), "before_pct": 100 * d.a.mean(),
            "before_lo_pct": 100 * alo, "before_hi_pct": 100 * ahi,
            "change_pp": 100 * diff.mean(), "change_lo_pp": 100 * lo, "change_hi_pp": 100 * hi,
            "before_only": before_only, "after_only": after_only,
            "mcnemar_p": binomtest(after_only, before_only + after_only).pvalue
            if before_only + after_only else 1.0}


def combine(parent):
    """Rebuild <parent>/overall_comparison.csv/.txt from every suite folder's part."""
    found = {}                                     # (model, suite) -> newest part
    files = list(Path(parent).glob("*/analysis/overall_part.json")) + \
        list(Path(parent).glob("*/overall_part.json"))           # older runs wrote it here
    for f in sorted(files, key=lambda f: f.stat().st_mtime):
        try:
            p = json.loads(f.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if "n0" in p:
            found[(p["group"], p["suite"])] = p
    parts = list(found.values())
    if not parts:
        return
    order = lambda p: (SUITE_ORDER.index(p["suite"]) if p["suite"] in SUITE_ORDER else 99,
                       p["suite"])
    rng = np.random.default_rng(SEED)
    groups = sorted({p["group"] for p in parts})
    used_as_before = {p["vs"] for p in parts if "pairs" in p}
    rows, lines = [], []
    for grp in groups:
        ps = sorted([p for p in parts if p["group"] == grp], key=order)
        paired = [p for p in ps if "pairs" in p]
        if not paired and grp in used_as_before:
            continue                               # already shown as "Before" of a comparison
        ns = {p["n0"] for p in ps}
        per_suite = f", {ns.pop()} episodes per suite" if len(ns) == 1 else ""
        sel_rows = [(SUITE_NAME.get(p["suite"], p["suite"]), [p]) for p in ps]
        if len(ps) > 1:
            sel_rows.append((f"Average ({len(ps)} suites)", ps))
        lines += ["", f"LIBERO, standard run: one rollout per initial state{per_suite}",
                  "Success rate in %, 95% confidence interval in brackets"]
        one_base = len({p.get("vs") for p in paired}) == 1
        if paired and one_base and len(paired) == len(ps):
            base_log = lambda p: p.get("vs_log") or p["vs"].replace("*", p["suite"]) + ".jsonl"
            lines += ["", "  Before = " + ", ".join(base_log(p) for p in paired),
                      "  After  = " + ", ".join(p["log"] for p in paired), ""]
            table = []
            for label, sel in sel_rows:
                n0, k0 = sum(p["n0"] for p in sel), sum(p["k0"] for p in sel)
                lo, hi = wilson(k0, n0)
                st = _paired_stats(sel, rng)
                one = len(sel) == 1
                rows.append({"before_log": (sel[0].get("vs_path") or base_log(sel[0])) if one
                             else "all suites above",
                             "after_log": sel[0]["log"] if one else "all suites above",
                             "suite": label,
                             "n": n0, "after_pct": 100 * k0 / n0, "after_lo_pct": 100 * lo,
                             "after_hi_pct": 100 * hi, **st})
                table.append([label,
                              fmt_rate(st["before_pct"], st["before_lo_pct"], st["before_hi_pct"]),
                              fmt_rate(100 * k0 / n0, 100 * lo, 100 * hi),
                              fmt_change(st["change_pp"], st["change_lo_pp"], st["change_hi_pp"]),
                              fmt_p(st["mcnemar_p"])])
            lines += render(["Suite", "Before", "After", "Change (pp)", "p"], table)
            lines += ["", "Change = After minus Before, on the same scenes and random seeds.",
                      "p = McNemar test on the episodes where the two runs disagree."]
        else:
            lines += ["", "  Run = " + ", ".join(p["log"] for p in ps), ""]
            if paired:
                lines.append("  (comparison skipped: not every suite was compared "
                             "against the same baseline)")
            table = []
            for label, sel in sel_rows:
                n0, k0 = sum(p["n0"] for p in sel), sum(p["k0"] for p in sel)
                lo, hi = wilson(k0, n0)
                rows.append({"log": sel[0]["log"] if len(sel) == 1 else "all suites above",
                             "suite": label, "n": n0,
                             "after_pct": 100 * k0 / n0, "after_lo_pct": 100 * lo,
                             "after_hi_pct": 100 * hi})
                table.append([label, fmt_rate(100 * k0 / n0, 100 * lo, 100 * hi)])
            lines += render(["Suite", "Success rate"], table)
        lines.append("=" * 72)
    lines = lines[1:]                               # drop the leading blank line
    if lines and lines[-1] == "=" * 72:
        lines.pop()                                 # separators only between runs
    cols = ["suite", "n", "before_pct", "before_lo_pct", "before_hi_pct", "after_pct",
            "after_lo_pct", "after_hi_pct", "change_pp", "change_lo_pp", "change_hi_pp",
            "mcnemar_p", "before_only", "after_only", "before_log", "after_log", "log"]
    out = pd.DataFrame(rows)
    out = out[[c for c in cols if c in out]]
    num = [c for c in out.columns if c != "mcnemar_p" and out[c].dtype.kind == "f"]
    out[num] = out[num].round(2)                    # percentages: 2 decimals
    if "mcnemar_p" in out:                          # p-values: 2 significant figures
        out["mcnemar_p"] = out["mcnemar_p"].map(lambda v: float(f"{v:.2g}") if pd.notna(v) else v)
    out.to_csv(Path(parent) / "overall_comparison.csv", index=False)
    (Path(parent) / "overall_comparison.txt").write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))
    print(f"\nwrote overall_comparison.csv and .txt to {Path(parent)}/")


def main(log_path, outdir=None, vs=None):
    # By default, write to analysis/ beside the log: evalrun puts each run in
    # its own folder, so the tables and figures belong in that folder. Pass an
    # explicit directory to override. The overview always goes next to the
    # run folders, i.e. the log's folder's parent.
    out = Path(log_path).parent / "analysis" if outdir is None else Path(outdir) / Path(log_path).stem
    out.mkdir(parents=True, exist_ok=True)
    say = Tee()
    rng = np.random.default_rng(SEED)

    header, df, n_err = load(log_path)
    tasks = sorted(df["task"].unique())
    states = sorted(df["state"].unique())
    max_rep = int(df.groupby(["task", "state"]).size().max())

    say(f"analyze.py — {Path(log_path).name}")
    say(f"  sha256 {hashlib.sha256(Path(log_path).read_bytes()).hexdigest()[:16]}  "
        f"seed {SEED}  draws {B:,}")
    if n_err:
        say(f"  [note] {n_err} error records in log — those episodes did not run")
    g, n = grid(df, tasks, states, max_rep, say, allow_single=max_rep < 2)

    say(f"\n{df['suite'].iloc[0]}: {len(tasks)} tasks x {len(states)} states x up to "
        f"{max_rep} repeats = {int(n.sum())} episodes")
    if header:
        m, p = header.get("machine", {}), header.get("policy", {})
        say(f"  {m.get('gpu')} | torch {m.get('torch')} | overrides {p.get('overrides')} "
            f"| horizon {header.get('env', {}).get('horizon')}")

    if max_rep >= 2:
        full_report(g, n, tasks, df, rng, out, say)
    else:
        rates_only(df, tasks, out, say)
    m = paired_vs(df, header, vs, tasks, out, say) if vs else None

    what = "2 tables and 5 figures" if max_rep >= 2 else "1 table and 1 figure"
    say(f"\nwrote summary.txt, {what}" + (" and the paired table" if vs else "") + f" to {out}/")
    say("Units are in the column names: _pct (0-100), _pp (a difference), "
        "_var (squared fraction).")
    say.save(out / "summary.txt")

    write_part(out, log_path, df, m, vs)
    combine(Path(log_path).resolve().parent.parent if outdir is None else Path(outdir))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Study 1 report from an evalrun.py log")
    ap.add_argument("log")
    ap.add_argument("outdir", nargs="?", default=None)
    ap.add_argument("--vs", default=None, metavar="BASE_LOG",
                    help="paired comparison against this baseline log (same suite)")
    a = ap.parse_args()
    main(a.log, a.outdir, a.vs)
