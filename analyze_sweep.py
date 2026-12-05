#!/usr/bin/env python3
"""
analyze_sweep.py — compare every n_action_steps level found under results/.

    python analyze_sweep.py          (no arguments; settings are below)

Reads    results/<model>/sweep_nas<N>/<run_set>/<run_set>.jsonl   (evalrun.py logs)
         for every model folder under results/ (or only those listed in MODELS),
         plus any logs listed in EXTRA below (e.g. Paper 1's n=10 runs)
Writes   sweep_analysis/<model>/  next to this script, one folder per model:
             summary.md          all tables in one readable file
             tables/*.csv        each table as shown, plus *_detail.csv with CIs and p-values
             tables/*.tex        the same tables, ready to \\input (needs \\usepackage{booktabs})
             figures/*.png|pdf

Pairing: episodes are matched on (suite, task, state, repeat). evalrun's seed is
f(suite, task, state, repeat), so two levels at the same key saw the same initial
state AND the same flow noise. Differences are therefore paired.
"""

import collections
import glob
import json
import math
import os
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── settings ─────────────────────────────────────────────────────────────────

MODELS = None
# Which model folders under results/ to analyse. None = every folder that holds
# sweep_nas* runs (results/smolvla, results/pi05, ...); or a list, e.g. ["pi05"].

NAMES = {"smolvla": ("SmolVLA", "SmolVLA"), "pi05": ("π0.5", r"$\pi_{0.5}$")}
# Display names: (Markdown, LaTeX tables + figures). Unlisted folders use their name.

TIMING = {
    "smolvla": ("6 shards in parallel",
                "measured with 6 evaluation shards running in parallel on one GPU, "
                "so compare horizons rather than absolute values"),
    "pi05": ("single process", "measured with a single evaluation process"),
}
# How each model's timing runs were made: (short form for the figure title, long form
# for captions). Edit if you re-time a model; unlisted models get no timing note.

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
OUT = HERE / "sweep_analysis"

REPEATS = {0}
# Which repeats to use. {0} keeps every level at 50 episodes per task and makes
# all comparisons paired on identical keys. Set to None to use every repeat.

REF = 10
# Reference level for the paired differences. Falls back to the smallest level
# present if this one is missing.

ALPHA = 0.05
# Level for the * markers. p-values are Holm-adjusted over all paired comparisons
# of this model (levels x suites + All), so the markers stay honest with ~50 tests.

SENS_TOP = 10
# The task-sensitivity table in summary.md and .tex lists this many tasks; the CSV
# keeps all of them.

Y_RANGE = "auto"
# Fig. 1 y-axis. "auto" zooms to the data (easier to read when a model sits near
# 100%, like π0.5); (0, 100) puts every model on the same scale for side-by-side use.

EXTRA = {}
# Logs outside results/, by model and level, relative to this script. Example —
# Paper 1's n=10 logs for SmolVLA:
#   EXTRA = {"smolvla": {10: ["../../paper1_eval_study/libero/results/*/*.jsonl"]}}
# Older logs without a per-episode "suite" field take it from their header.

BOOT = 2000          # bootstrap resamples
SEED = 0
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SHORT = {"libero_spatial": "Spatial", "libero_object": "Object",
         "libero_goal": "Goal", "libero_10": "Long"}
XLABEL = "Execution horizon (actions executed per chunk)"

# Colours: validated categorical slots 1-4 (light mode); each suite also gets
# its own marker, so identity never rests on colour alone.
COLOR = {"libero_spatial": "#257de0", "libero_object": "#f47230",
         "libero_goal": "#00b894", "libero_10": "#f2a600"}
MARKER = {"libero_spatial": "o", "libero_object": "s",
          "libero_goal": "^", "libero_10": "D"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 200, "savefig.bbox": "tight",
})


# ── load ─────────────────────────────────────────────────────────────────────

def read_log(path, nas, eps, secs, dups):
    suite_from_header = None
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue                              # truncated last line
        if r.get("record") == "header":
            suite_from_header = r.get("env", {}).get("suite")
            continue
        if "success" not in r:
            continue
        if REPEATS is not None and r["repeat"] not in REPEATS:
            continue
        suite = r.get("suite", suite_from_header)
        key = (suite, r["task"], r["state"], r["repeat"])
        if key in eps[nas]:
            dups[nas] += 1                        # logged twice: keep the last copy
        eps[nas][key] = int(r["success"])
        if r.get("sec") is not None and r.get("steps"):
            secs[nas][key] = 1000.0 * r["sec"] / r["steps"]   # ms per control step


def load(model):
    eps = collections.defaultdict(dict)     # nas -> {(suite,task,state,rep): 0/1}
    secs = collections.defaultdict(dict)    # nas -> {(suite,task,state,rep): ms per step}
    dups = collections.Counter()            # nas -> episodes seen more than once
    for path in glob.glob(str(RESULTS / model / "sweep_nas*" / "*" / "*.jsonl")):
        nas = int(Path(path).parts[-3].replace("sweep_nas", ""))
        read_log(path, nas, eps, secs, dups)
    for nas, patterns in EXTRA.get(model, {}).items():
        for pat in patterns:
            for path in glob.glob(str(HERE / pat)):
                read_log(path, nas, eps, secs, dups)
    return eps, secs, dups


# ── statistics ───────────────────────────────────────────────────────────────

def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def mcnemar_p(b, c):
    """Exact two-sided McNemar test on the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def holm(pvals):
    """Holm step-down adjustment; adjusted p-values in the input order."""
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj, running = [0.0] * len(pvals), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvals) - rank) * pvals[i]))
        adj[i] = running
    return adj


def boot_mean(groups, rng):
    """Mean of per-task means; CI by resampling episodes within each task
    (the tasks are the benchmark's fixed set, so they are not resampled)."""
    est = np.mean([g.mean() for g in groups])
    draws = np.empty(BOOT)
    for b in range(BOOT):
        draws[b] = np.mean([g[rng.integers(0, len(g), len(g))].mean() for g in groups])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return 100 * est, 100 * lo, 100 * hi


def by_task(ep_dict, suites):
    out = collections.defaultdict(list)
    for (s, t, st, r), v in ep_dict.items():
        if s in suites:
            out[(s, t)].append(v)
    return [np.array(v, float) for _, v in sorted(out.items())]


# ── tables ───────────────────────────────────────────────────────────────────

def write_csv(path, header, rows):
    def cell(x):
        if isinstance(x, float):
            return "" if math.isnan(x) else f"{x:.2f}"
        return str(x)
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(cell(x) for x in r) + "\n")


def write_md(path, header, rows, title, note=None):
    with open(path, "a") as f:
        f.write(f"\n## {title}\n\n")
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(str(x) for x in r) + " |\n")
        if note:
            f.write(f"\n{note}\n")


def write_tex(path, caption, label, colspec, head, body, rules=(), size=r"\small",
              sep="5pt", comment=None):
    """A booktabs table float, ready to \\input. head: header lines, each ending in \\\\."""
    lines = ["% Generated by analyze_sweep.py. Needs \\usepackage{booktabs}."]
    if comment:
        lines.append(f"% {comment}")
    lines += [r"\begin{table}[htbp]", r"\centering", size, r"\setlength{\tabcolsep}{" + sep + "}",
              r"\caption{" + caption + "}", r"\label{" + label + "}",
              r"\begin{tabular}{" + colspec + "}", r"\toprule", *head, r"\midrule"]
    for i, row in enumerate(body):
        lines.append(" & ".join(row) + r" \\")
        if i in rules:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    Path(path).write_text("\n".join(lines))


def level_head(first, levels, ref):
    """Two header lines: 'Execution horizon' spanning the level columns, then the
    levels themselves with the reference in bold."""
    k, n = len(first), len(levels)
    top = " & ".join([""] * k + [r"\multicolumn{" + str(n) + r"}{c}{Execution horizon "
                                 r"(actions per chunk)}"]) + r" \\"
    rule = r"\cmidrule(l){" + f"{k + 1}-{k + n}" + "}"
    cols = [r"\textbf{" + str(l) + "}" if l == ref else str(l) for l in levels]
    return [top, rule, " & ".join(first + cols) + r" \\"]


def tex_signed(x):
    """+1.9 / $-$21.2 for .tex cells."""
    return ("+" if x >= 0 else "$-$") + f"{abs(x):.1f}"


def span(values, fmt="{:.1f}", dash="–"):
    """'500' when all equal, else 'min–max'."""
    lo, hi = min(values), max(values)
    return fmt.format(lo) if lo == hi else fmt.format(lo) + dash + fmt.format(hi)


STAR_MD, STAR_TEX = "*", r"\rlap{$^{*}$}"     # \rlap keeps the decimals aligned


# ── main ─────────────────────────────────────────────────────────────────────

def analyze(model):
    """Every table and figure for one model folder under results/."""
    name, name_tex = NAMES.get(model, (model, model.replace("_", r"\_")))
    name_plot = name_tex if model in NAMES else model
    timing = TIMING.get(model, ("", ""))
    out = OUT / model
    tables, figures = out / "tables", out / "figures"
    rng = np.random.default_rng(SEED)        # per model, so results don't depend on which others exist
    eps, secs, dups = load(model)
    if not eps:
        print(f"WARNING {model}: no logs under {RESULTS / model}/sweep_nas*/ — skipped")
        return
    levels = sorted(eps)
    ref = REF if REF in eps else levels[0]
    suites = [s for s in SUITES if any(k[0] == s for d in eps.values() for k in d)]
    groups = [(SHORT[s], [s]) for s in suites] + [("All", suites)]
    os.makedirs(tables, exist_ok=True)
    os.makedirs(figures, exist_ok=True)

    # sanity checks: an episode logged twice, or a level with missing episodes
    warnings = [f"n={nas}: {k} episode(s) logged more than once — kept the last copy"
                for nas, k in sorted(dups.items())]
    counts = {nas: len(eps[nas]) for nas in levels}
    if len(set(counts.values())) > 1:
        warnings.append("unequal episode counts per level: " +
                        ", ".join(f"n={k}: {v}" for k, v in counts.items()))
    for w in warnings:
        print(f"WARNING {model} {w}")

    md = out / "summary.md"
    with open(md, "w") as f:
        f.write(f"# {name}: n_action_steps (execution horizon) sweep\n\n"
                f"Levels: {levels} · reference: n={ref} · repeats used: "
                f"{sorted(REPEATS) if REPEATS else 'all'} · episodes per level: "
                f"{span(list(counts.values()), '{:d}')}\n")
        for w in warnings:
            f.write(f"\n**Warning:** {w}\n")

    # 1. per task (success rate and Wilson interval per task and level)
    rate, task_detail, task_n, task_hw = {}, [], set(), []
    for nas in levels:
        tally = collections.defaultdict(lambda: [0, 0])
        for (s, t, st, r), v in eps[nas].items():
            tally[(s, t)][0] += v
            tally[(s, t)][1] += 1
        for (s, t), (k, n) in sorted(tally.items(), key=lambda x: (SUITES.index(x[0][0]), x[0][1])):
            lo, hi = wilson(k, n)
            rate[(s, t, nas)] = 100 * k / n
            task_detail.append([SHORT[s], t, nas, n, k, 100 * k / n, lo, hi])
            task_n.add(n)
            task_hw.append((hi - lo) / 2)
    tasks = sorted({(s, t) for (s, t, _) in rate}, key=lambda x: (SUITES.index(x[0]), x[1]))

    # 2. per suite and all suites (mean of per-task rates, bootstrap CI)
    suite_est, suite_n, suite_detail = {}, {}, []
    for nas in levels:
        for name, group in groups:
            g = by_task(eps[nas], group)
            if not g:
                continue
            est, lo, hi = boot_mean(g, rng)
            suite_est[(name, nas)] = (est, lo, hi)
            suite_n[(name, nas)] = sum(len(x) for x in g)
            suite_detail.append([name, nas, suite_n[(name, nas)], est, lo, hi])

    # 3. paired differences against the reference level (+ Holm over all of them)
    diff_est, diff_detail = {}, []
    for nas in levels:
        if nas == ref:
            continue
        for name, group in groups:
            keys = [k for k in eps[nas] if k in eps[ref] and k[0] in group]
            if not keys:
                continue
            per = collections.defaultdict(list)
            for k in keys:
                per[(k[0], k[1])].append(eps[nas][k] - eps[ref][k])
            g = [np.array(v, float) for v in per.values()]
            est, lo, hi = boot_mean(g, rng)
            b = sum(1 for k in keys if eps[nas][k] == 1 and eps[ref][k] == 0)
            c = sum(1 for k in keys if eps[nas][k] == 0 and eps[ref][k] == 1)
            diff_est[(name, nas)] = (est, lo, hi)
            diff_detail.append([name, nas, ref, len(keys), est, lo, hi, b, c, mcnemar_p(b, c)])
    sig = {}
    for row, p_adj in zip(diff_detail, holm([r[-1] for r in diff_detail])):
        sig[(row[0], row[1])] = p_adj < ALPHA
        row[-1] = f"{row[-1]:.2g}"
        row.append(f"{p_adj:.2g}")
    n_tests = len(diff_detail)

    # 4. per-task sensitivity: spread across levels, best and worst level
    sens = []
    for s, t in tasks:
        vals = {nas: rate[(s, t, nas)] for nas in levels if (s, t, nas) in rate}
        if len(vals) < 2:
            continue
        best = max(vals, key=vals.get)
        worst = min(vals, key=vals.get)
        sens.append([SHORT[s], t, vals[best] - vals[worst], best, vals[best], worst, vals[worst]])
    sens.sort(key=lambda r: -r[2])

    # 5. cost: time per control step (episode wall-clock / steps). Per step, not per
    # episode, because failed episodes run to the step cap. Synchronous execution: the
    # simulator waits for each inference call, so this is inference cost spread over the
    # steps a chunk covers, plus simulation time.
    cost = []
    for nas in levels:
        v = list(secs[nas].values())
        if v:
            cost.append([nas, len(v), float(np.median(v)), float(np.percentile(v, 25)),
                         float(np.percentile(v, 75)), float(np.mean(v))])
    ref_med = {c[0]: c[2] for c in cost}.get(ref)
    for c in cost:
        c.append(c[2] / ref_med if ref_med else float("nan"))

    # ── write tables ─────────────────────────────────────────────────────────
    names = [g[0] for g in groups]
    shown = {"All": "All suites"}
    star_note = (f"\\* differs from n={ref} (paired McNemar test, Holm-adjusted p < {ALPHA} "
                 f"over all {n_tests} comparisons).")

    def cell(name, nas, star):
        if (name, nas) not in suite_est:
            return "–"
        v = f"{suite_est[(name, nas)][0]:.1f}"
        return v + star if sig.get((name, nas)) else v

    # Success per suite — wide, one row per suite, one column per horizon
    write_csv(tables / "per_suite.csv", ["suite"] + [str(l) for l in levels],
              [[n] + [suite_est.get((n, l), (float("nan"),))[0] for l in levels] for n in names])
    write_csv(tables / "per_suite_detail.csv",
              ["suite", "nas", "episodes", "rate_pct", "ci_lo", "ci_hi"], suite_detail)
    hw_suite = [(hi - lo) / 2 for (n, l), (e, lo, hi) in suite_est.items() if n != "All"]
    hw_all = [(hi - lo) / 2 for (n, l), (e, lo, hi) in suite_est.items() if n == "All"]
    n_suite = span([v for (n, l), v in suite_n.items() if n != "All"], "{:,d}")
    n_all = span([v for (n, l), v in suite_n.items() if n == "All"], "{:,d}")
    write_md(md, ["Suite"] + [f"{l} (ref)" if l == ref else str(l) for l in levels],
             [[shown.get(n, n)] + [cell(n, l, STAR_MD) for l in levels] for n in names],
             "Success rate per suite (%)",
             f"{star_note} 95% CI half-width: {span(hw_suite)} pp per suite, "
             f"{span(hw_all)} pp for all suites. Episodes per cell: {n_suite} per suite, "
             f"{n_all} for all suites. Long = LIBERO-10.")
    write_tex(tables / "per_suite.tex",
              f"Success rate (\\%) of {name_tex} on the four LIBERO suites at each execution "
              f"horizon (actions executed per chunk before the model is queried again). Each "
              f"suite cell pools {n_suite.replace('–', '--')} episodes (50 per task); the "
              f"All-suites row pools {n_all.replace('–', '--')}. 95\\% bootstrap confidence "
              f"intervals are $\\pm${span(hw_suite, dash='--')}\\,pp for suites and "
              f"$\\pm${span(hw_all, dash='--')}\\,pp for all suites. Bold: reference horizon. "
              f"$^{{*}}$Differs from $n={ref}$ (paired McNemar test, Holm-adjusted "
              f"$p<{ALPHA}$). Long = LIBERO-10.",
              f"tab:{model}_per_suite", "l" + "r" * len(levels),
              level_head(["Suite"], levels, ref),
              [[shown.get(n, n)] + [cell(n, l, STAR_TEX) for l in levels] for n in names],
              rules={len(names) - 2})

    # Paired change vs the reference — wide, same layout
    others = [l for l in levels if l != ref]

    def dcell(name, nas, star, tex):
        if (name, nas) not in diff_est:
            return "–"
        e = diff_est[(name, nas)][0]
        v = tex_signed(e) if tex else f"{e:+.1f}"
        return v + star if sig.get((name, nas)) else v

    write_csv(tables / "paired_vs_ref.csv", ["suite"] + [str(l) for l in others],
              [[n] + [diff_est.get((n, l), (float("nan"),))[0] for l in others] for n in names])
    write_csv(tables / "paired_vs_ref_detail.csv",
              ["suite", "nas", "ref", "pairs", "diff_pp", "ci_lo", "ci_hi",
               "only_nas_wins", "only_ref_wins", "mcnemar_p", "p_holm"], diff_detail)
    pairs = span([r[3] for r in diff_detail if r[0] != "All"], "{:,d}")
    write_md(md, ["Suite"] + [str(l) for l in others],
             [[shown.get(n, n)] + [dcell(n, l, STAR_MD, False) for l in others] for n in names],
             f"Paired change in success vs n={ref} (percentage points)",
             f"Negative = lower success than at n={ref}. Episodes matched on task, initial state "
             f"and seed ({pairs} pairs per suite). {star_note} Bootstrap 95% CIs and exact "
             f"p-values: tables/paired_vs_ref_detail.csv.")
    write_tex(tables / "paired_vs_ref.tex",
              f"Paired change in success rate (percentage points) of {name_tex} relative to the "
              f"reference horizon $n={ref}$; negative values mean lower success than at "
              f"$n={ref}$. Episodes are matched on task, initial state and random seed "
              f"({pairs.replace('–', '--')} pairs per suite). $^{{*}}$McNemar test, "
              f"Holm-adjusted $p<{ALPHA}$ across all {n_tests} comparisons.",
              f"tab:{model}_paired", "l" + "r" * len(others),
              level_head(["Suite"], others, None),
              [[shown.get(n, n)] + [dcell(n, l, STAR_TEX, True) for l in others] for n in names],
              rules={len(names) - 2},
              comment="Bootstrap 95% CIs, discordant counts, exact and Holm p-values: "
                      "tables/paired_vs_ref_detail.csv")

    # Time per control step — one row per horizon
    if cost:
        write_csv(tables / "cost.csv", ["nas", "episodes", "median_ms_per_step", "q25_ms",
                                        "q75_ms", "mean_ms_per_step", "median_vs_ref"], cost)
        n_cost = span([c[1] for c in cost], "{:,d}")
        how = f", {timing[1]}" if timing[1] else ""
        write_md(md, ["Horizon", "Median ms/step", "25th–75th pct", f"Relative to n={ref}"],
                 [[c[0], f"{c[2]:.1f}", f"{c[3]:.1f}–{c[4]:.1f}", f"{c[6]:.1f}×"] for c in cost],
                 "Compute time per control step",
                 f"Episode wall-clock time / control steps, synchronous execution; {n_cost} "
                 f"episodes per horizon{how}.")
        write_tex(tables / "cost.tex",
                  f"Compute time per control step for {name_tex}: episode wall-clock time "
                  f"divided by its number of control steps. Execution is synchronous, so each "
                  f"step carries its share of model inference plus simulation. Median and "
                  f"interquartile range over {n_cost.replace('–', '--')} episodes per horizon"
                  f"{how}. Relative: median divided by the median at $n={ref}$.",
                  f"tab:{model}_cost", "rrrr",
                  [r"Horizon & Median (ms) & 25th--75th pct.\ (ms) & Relative \\"],
                  [[str(c[0]), f"{c[2]:.1f}", f"{c[3]:.1f}--{c[4]:.1f}",
                    f"{c[6]:.1f}$\\times$"] for c in cost])

    # Tasks that change most across horizons
    write_csv(tables / "task_sensitivity.csv",
              ["suite", "task", "range_pp", "best_nas", "best_pct", "worst_nas", "worst_pct"], sens)
    top = sens[:SENS_TOP]
    sens_note = ("Range = success at the best horizon minus success at the worst. With 50 "
                 "episodes per cell part of every range is noise (the range is biased upward), "
                 "so use it to rank tasks, not as an effect size.")
    write_md(md, ["Suite", "Task", "Best horizon", "Success %", "Worst horizon", "Success %",
                  "Range (pp)"],
             [[r[0], r[1], r[3], f"{r[4]:.0f}", r[5], f"{r[6]:.0f}", f"{r[2]:.0f}"] for r in top],
             f"The {len(top)} tasks that change most across horizons",
             sens_note + " Full list: tables/task_sensitivity.csv.")
    write_tex(tables / "task_sensitivity.tex",
              f"The {len(top)} tasks of {name_tex} whose success changes most across execution "
              f"horizons. Range = success at the best horizon minus success at the worst. With "
              f"50 episodes per cell, part of every range is noise (the range is biased upward), "
              f"so it is best used to rank tasks rather than as an effect size.",
              f"tab:{model}_task_sensitivity", "lrrrrrr",
              [r"Suite & Task & Best $n$ & Success (\%) & Worst $n$ & Success (\%) & "
               r"Range (pp) \\"],
              [[r[0], str(r[1]), str(r[3]), f"{r[4]:.0f}", str(r[5]), f"{r[6]:.0f}",
                f"{r[2]:.0f}"] for r in top])

    # Success per task — wide (appendix-size table); integers, since 50 episodes
    # per cell move in steps of 2 points
    write_csv(tables / "per_task.csv", ["suite", "task"] + [str(l) for l in levels],
              [[SHORT[s], t] + [rate.get((s, t, l), float("nan")) for l in levels]
               for s, t in tasks])
    write_csv(tables / "per_task_detail.csv",
              ["suite", "task", "nas", "episodes", "successes", "rate_pct", "wilson_lo",
               "wilson_hi"], task_detail)

    def tcell(s, t, l):
        return f"{rate[(s, t, l)]:.0f}" if (s, t, l) in rate else "–"

    write_md(md, ["Suite", "Task"] + [f"{l} (ref)" if l == ref else str(l) for l in levels],
             [[SHORT[s], t] + [tcell(s, t, l) for l in levels] for s, t in tasks],
             "Success rate per task (%)",
             f"{span(sorted(task_n), '{:d}')} episodes per cell; 95% Wilson intervals up to "
             f"±{max(task_hw):.0f} pp. Long = LIBERO-10.")
    body, rules = [], set()
    for i, (s, t) in enumerate(tasks):
        first = i == 0 or tasks[i - 1][0] != s
        if first and i > 0:
            rules.add(i - 1)
        body.append([SHORT[s] if first else "", str(t)] + [tcell(s, t, l) for l in levels])
    write_tex(tables / "per_task.tex",
              f"Success rate (\\%) of {name_tex} per task and execution horizon. Each cell is "
              f"{span(sorted(task_n), '{:d}', '--')} episodes (95\\% Wilson intervals up to "
              f"$\\pm${max(task_hw):.0f}\\,pp). Task numbers follow the task order within each "
              f"LIBERO suite; Long = LIBERO-10.",
              f"tab:{model}_per_task", "lr" + "r" * len(levels),
              level_head(["Suite", "Task"], levels, ref), body, rules=rules,
              size=r"\footnotesize", sep="4pt")

    # ── figures ──────────────────────────────────────────────────────────────

    color = {SHORT[s]: COLOR[s] for s in suites} | {"All": INK}
    marker = {SHORT[s]: MARKER[s] for s in suites} | {"All": "o"}
    sparse = [l for l in levels if l == levels[0] or l % 10 == 0]   # for narrow panels

    def save(fig, name):
        fig.savefig(figures / f"{name}.png")
        fig.savefig(figures / f"{name}.pdf")
        plt.close(fig)

    def xaxis(ax):
        ax.set_xticks(levels)
        ax.set_xlabel(XLABEL)
        ax.set_xlim(min(levels) - 2, max(levels) + 2)

    # Fig 1 — suite curves with CIs (legend + marker shape carry identity)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for n in names:
        pts = [(nas, *suite_est[(n, nas)]) for nas in levels if (n, nas) in suite_est]
        if not pts:
            continue
        x, y, lo, hi = map(np.array, zip(*pts))
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=color[n], ls="--" if n == "All" else "-",
                    lw=2, marker=marker[n], ms=6, mec="white", mew=1, capsize=0, elinewidth=1,
                    label=shown.get(n, n))
    xaxis(ax)
    ax.set_ylabel("Success rate (%)")
    if Y_RANGE == "auto":                     # lowest CI bound, rounded down to a multiple of 10
        low = min(v[1] for v in suite_est.values())
        ax.set_ylim(max(0, 10 * math.floor((low - 5) / 10)), 100)
    else:
        ax.set_ylim(*Y_RANGE)
    ax.set_title(f"{name_plot}: success rate by execution horizon (95% CI)", loc="left",
                 color=INK, pad=24)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, fontsize=8)
    save(fig, "fig1_suite_curves")

    # Fig 2 — per-task curves, one panel per suite; suite mean in colour
    fig, axes = plt.subplots(1, len(suites), figsize=(3.0 * len(suites), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, s in zip(axes, suites):
        for (ss, t) in tasks:
            if ss != s:
                continue
            xs = [nas for nas in levels if (s, t, nas) in rate]
            ax.plot(xs, [rate[(s, t, nas)] for nas in xs], color="#b8b8b8", lw=1)
        xs = [nas for nas in levels if (SHORT[s], nas) in suite_est]
        ax.plot(xs, [suite_est[(SHORT[s], n)][0] for n in xs], color=COLOR[s], lw=2.5,
                marker=MARKER[s], ms=6, mec="white", mew=1, label="suite mean")
        ax.set_title(SHORT[s], loc="left", color=INK)
        ax.set_xticks(sparse)
        ax.set_xlabel("Execution horizon")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Success rate (%)")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.suptitle(f"{name_plot}: success per task (grey lines; task ids in fig3) and suite mean",
                 x=0.01, y=1.06, ha="left", color=INK)
    save(fig, "fig2_task_curves")

    # Fig 3 — heatmap, tasks x levels (sequential blue, values printed)
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    M = np.array([[rate.get((s, t, nas), np.nan) for nas in levels] for s, t in tasks])
    fig, ax = plt.subplots(figsize=(1.0 + 0.7 * len(levels), 0.22 * len(tasks) + 1.2))
    ax.grid(False)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if M[i, j] > 55 else INK)
    ax.set_xticks(range(len(levels)), [str(l) for l in levels])
    ax.set_yticks(range(len(tasks)), [f"{SHORT[s]} {t}" for s, t in tasks], fontsize=7)
    for i in range(1, len(tasks)):
        if tasks[i][0] != tasks[i - 1][0]:
            ax.axhline(i - 0.5, color="white", lw=2)                 # suite boundaries
    ax.set_xlabel(XLABEL)
    ax.set_title(f"{name_plot}: success rate (%) per task", loc="left", color=INK)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).set_label("Success rate (%)")
    save(fig, "fig3_heatmap")

    # Fig 4 — paired difference vs reference, dodged per suite
    if diff_est:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        width = 0.8 * min(np.diff(levels)) / len(names) if len(levels) > 1 else 1
        for i, n in enumerate(names):
            pts = [(nas, *diff_est[(n, nas)]) for nas in levels if (n, nas) in diff_est]
            if not pts:
                continue
            x, y, lo, hi = map(np.array, zip(*pts))
            x = x + (i - (len(names) - 1) / 2) * width
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=marker[n], ms=6, color=color[n],
                        mec="white", mew=1, elinewidth=1.5, label=shown.get(n, n))
        ax.axhline(0, color=INK2, lw=1)
        ax.plot([ref], [0], marker="o", ms=7, mfc="white", mec=INK2, mew=1.2, zorder=3)
        ax.annotate("reference", (ref, 0), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=7, color=INK2)
        xaxis(ax)
        pad = (len(names) / 2 + 0.5) * width
        ax.set_xlim(min(levels) - pad, max(levels) + pad)
        ax.set_ylabel(f"Change vs n={ref} (percentage points)")
        ax.set_title(f"{name_plot}: paired change in success relative to n={ref} (95% CI)",
                     loc="left", color=INK, pad=24)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=5, fontsize=8)
        save(fig, "fig4_paired_diff")

    # Fig 5 — per-task spread across levels, sorted
    if sens:
        fig, ax = plt.subplots(figsize=(6.4, 0.16 * len(sens) + 1.0))
        rows = sens[::-1]
        suite_of = {v: k for k, v in SHORT.items()}
        ax.barh(range(len(rows)), [r[2] for r in rows], height=0.75,
                color=[COLOR[suite_of[r[0]]] for r in rows], edgecolor="white", linewidth=1)
        ax.set_yticks(range(len(rows)), [f"{r[0]} {r[1]}" for r in rows], fontsize=6.5)
        ax.set_xlabel("Best minus worst horizon (percentage points)")
        ax.set_title(f"{name_plot}: how much each task changes across horizons", loc="left",
                     color=INK)
        ax.grid(axis="y", visible=False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[s]) for s in suites]
        ax.legend(handles, [SHORT[s] for s in suites], loc="lower right", fontsize=8)
        save(fig, "fig5_task_spread")

    # Fig 6 — time per control step (median, with interquartile range)
    if cost:
        fig, ax = plt.subplots(figsize=(4.8, 3.0))
        x = np.array([c[0] for c in cost])
        med = np.array([c[2] for c in cost])
        q25 = np.array([c[3] for c in cost])
        q75 = np.array([c[4] for c in cost])
        ax.fill_between(x, q25, q75, color=COLOR["libero_spatial"], alpha=0.15, lw=0,
                        label="25th–75th percentile")
        ax.plot(x, med, color=COLOR["libero_spatial"], lw=2, marker="o", ms=6,
                mec="white", mew=1, label="median")
        for xi, m in zip(x, med):
            ax.annotate(f"{m:.0f} ms", (xi, m), xytext=(0, 7), textcoords="offset points",
                        ha="center", fontsize=7, color=INK)
        xaxis(ax)
        ax.set_ylabel("Time per control step (ms)")
        ax.set_ylim(0, 1.15 * max(q75.max(), med.max()))    # room for the top label
        ax.set_title(f"{name_plot}: compute time per control step" +
                     (f" ({timing[0]})" if timing[0] else ""), loc="left", color=INK)
        ax.legend(loc="upper right", fontsize=7)
        save(fig, "fig6_step_time")

    print(f"levels {levels}, reference n={ref}, {len(tasks)} tasks -> {out}/")
    for sub in ("", "tables", "figures"):
        for f in sorted(os.listdir(out / sub)):
            if (out / sub / f).is_file():
                print("  ", f"{sub}/{f}" if sub else f)



def find_models():
    """Model folders under results/ that hold sweep_nas* runs, filtered by MODELS."""
    found = sorted(p.name for p in RESULTS.iterdir()
                   if p.is_dir() and any(p.glob("sweep_nas*"))) if RESULTS.is_dir() else []
    if MODELS is None:
        return found
    for m in MODELS:
        if m not in found:
            print(f"WARNING {m}: listed in MODELS but no {RESULTS / m}/sweep_nas*/ found")
    return [m for m in MODELS if m in found]


def main():
    models = find_models()
    if not models:
        raise SystemExit(f"no model folders with sweep_nas* runs under {RESULTS}/")
    print("models:", ", ".join(models))
    for model in models:
        analyze(model)


if __name__ == "__main__":
    main()