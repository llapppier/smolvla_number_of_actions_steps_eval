#!/usr/bin/env python3
"""
analyze_sweep.py — compare every n_action_steps level found under results/.

    python analyze_sweep.py          (run from eval/, no arguments)

Reads    results/sweep_nas<N>/<run_set>/<run_set>.jsonl   (evalrun.py logs)
         plus any logs listed in EXTRA below (e.g. Paper 1's n=10 runs)
Writes   results/sweep_analysis/  — CSV + Markdown tables, PNG + PDF figures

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

MODEL = "pi05"
# smolvla | pi05 — reads results/<MODEL>/sweep_nas*/, writes results/<MODEL>/sweep_analysis/
NAME = {"smolvla": "SmolVLA", "pi05": "π0.5"}[MODEL]

RESULTS = f"results/{MODEL}"
OUT = f"{RESULTS}/sweep_analysis"

REPEATS = {0}
# Which repeats to use. {0} keeps every level at 50 episodes per task and makes
# all comparisons paired on identical keys. Set to None to use every repeat.

REF = 10
# Reference level for the paired differences. Falls back to the smallest level
# present if this one is missing.

EXTRA = {}
# Logs outside results/, by level. Example — Paper 1's n=10 logs:
#   EXTRA = {10: ["../../paper1_eval_study/libero/results/*/*.jsonl"]}
# Older logs without a per-episode "suite" field take it from their header.

BOOT = 2000          # bootstrap resamples
SEED = 0
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
SHORT = {"libero_spatial": "Spatial", "libero_object": "Object",
         "libero_goal": "Goal", "libero_10": "Long"}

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

def read_log(path, nas, eps, secs):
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
        eps[nas][(suite, r["task"], r["state"], r["repeat"])] = int(r["success"])
        if r.get("sec") is not None and r.get("steps"):
            secs[nas].append(1000.0 * r["sec"] / r["steps"])   # ms per control step


def load():
    eps = collections.defaultdict(dict)     # nas -> {(suite,task,state,rep): 0/1}
    secs = collections.defaultdict(list)    # nas -> [ms per control step, one per episode]
    for path in glob.glob(f"{RESULTS}/sweep_nas*/*/*.jsonl"):
        nas = int(Path(path).parts[-3].replace("sweep_nas", ""))
        read_log(path, nas, eps, secs)
    for nas, patterns in EXTRA.items():
        for pat in patterns:
            for path in glob.glob(pat):
                read_log(path, nas, eps, secs)
    return eps, secs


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
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(f"{x:.2f}" if isinstance(x, float) else str(x) for x in r) + "\n")


def write_md(path, header, rows, title=None):
    with open(path, "a") as f:
        if title:
            f.write(f"\n## {title}\n\n")
        f.write("| " + " | ".join(header) + " |\n")
        f.write("|" + "---|" * len(header) + "\n")
        for r in rows:
            f.write("| " + " | ".join(f"{x:.1f}" if isinstance(x, float) else str(x)
                                      for x in r) + " |\n")


# ── main ─────────────────────────────────────────────────────────────────────

def main():
    rng = np.random.default_rng(SEED)
    eps, secs = load()
    if not eps:
        raise SystemExit(f"no logs found under {RESULTS}/sweep_nas*/")
    levels = sorted(eps)
    ref = REF if REF in eps else levels[0]
    suites = [s for s in SUITES if any(k[0] == s for d in eps.values() for k in d)]
    os.makedirs(OUT, exist_ok=True)
    md = f"{OUT}/summary.md"
    open(md, "w").write(f"# n_action_steps sweep\n\nLevels: {levels} · reference: "
                        f"n={ref} · repeats used: {sorted(REPEATS) if REPEATS else 'all'}\n")

    # 1. per task, long and wide
    long_rows, rate = [], {}
    for nas in levels:
        tally = collections.defaultdict(lambda: [0, 0])
        for (s, t, st, r), v in eps[nas].items():
            tally[(s, t)][0] += v
            tally[(s, t)][1] += 1
        for (s, t), (k, n) in sorted(tally.items(), key=lambda x: (SUITES.index(x[0][0]), x[0][1])):
            lo, hi = wilson(k, n)
            rate[(s, t, nas)] = 100 * k / n
            long_rows.append([s, t, nas, n, k, 100 * k / n, lo, hi])
    write_csv(f"{OUT}/per_task.csv",
              ["suite", "task", "nas", "n", "successes", "rate_pct", "wilson_lo", "wilson_hi"],
              long_rows)
    tasks = sorted({(r[0], r[1]) for r in long_rows}, key=lambda x: (SUITES.index(x[0]), x[1]))
    wide = [[SHORT[s], t] + [rate.get((s, t, nas), float("nan")) for nas in levels]
            for s, t in tasks]
    write_csv(f"{OUT}/per_task_wide.csv", ["suite", "task"] + [f"nas{l}" for l in levels], wide)
    write_md(md, ["Suite", "Task"] + [f"n={l}" for l in levels], wide, "Success per task (%)")

    # 2. per suite and overall
    suite_rows, suite_est = [], {}
    for nas in levels:
        for name, group in [(s, [s]) for s in suites] + [("all", suites)]:
            g = by_task(eps[nas], group)
            if not g:
                continue
            est, lo, hi = boot_mean(g, rng)
            suite_est[(name, nas)] = (est, lo, hi)
            suite_rows.append([name, nas, sum(len(x) for x in g), est, lo, hi])
    write_csv(f"{OUT}/per_suite.csv", ["suite", "nas", "n", "rate_pct", "ci_lo", "ci_hi"],
              suite_rows)
    write_md(md, ["Suite", "n_action_steps", "Episodes", "Success %", "CI low", "CI high"],
             [[SHORT.get(r[0], "All")] + r[1:] for r in suite_rows], "Success per suite (95% CI)")

    # 3. paired differences against the reference level
    diff_rows, diff_est = [], {}
    for nas in levels:
        if nas == ref:
            continue
        for name, group in [(s, [s]) for s in suites] + [("all", suites)]:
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
            p = mcnemar_p(b, c)
            diff_est[(name, nas)] = (est, lo, hi)
            diff_rows.append([name, nas, ref, len(keys), est, lo, hi, b, c, f"{p:.2g}"])
    write_csv(f"{OUT}/paired_vs_ref.csv",
              ["suite", "nas", "ref", "pairs", "diff_pp", "ci_lo", "ci_hi",
               "only_nas_wins", "only_ref_wins", "mcnemar_p"], diff_rows)
    write_md(md, ["Suite", "n", "vs", "Pairs", "Δ pp", "CI low", "CI high",
                  "n wins only", "ref wins only", "McNemar p"],
             [[SHORT.get(r[0], "All")] + r[1:] for r in diff_rows],
             f"Paired difference vs n={ref} (positive = better than n={ref})")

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
    write_csv(f"{OUT}/task_sensitivity.csv",
              ["suite", "task", "range_pp", "best_nas", "best_pct", "worst_nas", "worst_pct"], sens)
    write_md(md, ["Suite", "Task", "Range pp", "Best n", "Best %", "Worst n", "Worst %"],
             sens, "Per-task spread across levels (largest first)")
    open(md, "a").write("\nNote: best-minus-worst of noisy rates is biased upward — with 50 "
                        "episodes per cell, part of every range is noise. Use it to rank tasks, "
                        "not as an effect size.\n")

    # 5. cost: time per control step (episode wall-clock / steps). Per step, not per
    # episode, because failed episodes run to the step cap. Synchronous execution: the
    # simulator waits for each inference call, so this is inference cost spread over the
    # steps a chunk covers, plus simulation time.
    cost = [[nas, len(secs[nas]), float(np.median(secs[nas])),
             float(np.percentile(secs[nas], 25)), float(np.percentile(secs[nas], 75)),
             float(np.mean(secs[nas]))]
            for nas in levels if secs[nas]]
    write_csv(f"{OUT}/cost.csv",
              ["nas", "episodes", "median_ms_per_step", "q25_ms", "q75_ms", "mean_ms_per_step"],
              cost)
    write_md(md, ["n_action_steps", "Episodes", "Median ms/step", "25th pct", "75th pct",
                  "Mean ms/step"], cost,
             "Time per control step, synchronous execution (measured on parallel sharded "
             "runs: compare levels, not absolute values)")

    # ── figures ──────────────────────────────────────────────────────────────

    def save(fig, name):
        fig.savefig(f"{OUT}/{name}.png")
        fig.savefig(f"{OUT}/{name}.pdf")
        plt.close(fig)

    def xaxis(ax):
        ax.set_xticks(levels)
        ax.set_xlabel("n_action_steps (actions executed per chunk)")
        ax.set_xlim(min(levels) - 2, max(levels) + 2)

    # Fig 1 — suite curves with CIs (legend + marker shape carry identity)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for s in suites + ["all"]:
        pts = [(nas, *suite_est[(s, nas)]) for nas in levels if (s, nas) in suite_est]
        if not pts:
            continue
        x, y, lo, hi = map(np.array, zip(*pts))
        c = COLOR.get(s, INK)
        ls = "--" if s == "all" else "-"
        ax.errorbar(x, y, yerr=[y - lo, hi - y], color=c, ls=ls, lw=2, marker=MARKER.get(s, "o"),
                    ms=6, mec="white", mew=1, capsize=0, elinewidth=1,
                    label=SHORT.get(s, "All suites"))
    xaxis(ax)
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"{NAME} success vs. action chunk execution length", loc="left", color=INK,
                 pad=24)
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
            ys = [rate[(s, t, nas)] for nas in xs]
            ax.plot(xs, ys, color="#b8b8b8", lw=1)
        xs = [nas for nas in levels if (s, nas) in suite_est]
        ax.plot(xs, [suite_est[(s, n)][0] for n in xs], color=COLOR[s], lw=2.5,
                marker=MARKER[s], ms=6, mec="white", mew=1, label="suite mean")
        ax.set_title(SHORT[s], loc="left", color=INK)
        ax.set_xticks(levels)
        ax.set_xlabel("n_action_steps")
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Success rate (%)")
    axes[0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Per-task success (grey; see fig3 for task ids) and suite mean",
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
    for k in range(1, len(suites)):
        ax.axhline(10 * k - 0.5, color="white", lw=2)
    ax.set_xlabel("n_action_steps")
    ax.set_title("Success rate (%) per task", loc="left", color=INK)
    fig.colorbar(im, ax=ax, fraction=0.05, pad=0.02).set_label("Success rate (%)")
    save(fig, "fig3_heatmap")

    # Fig 4 — paired difference vs reference, dodged per suite
    if diff_est:
        fig, ax = plt.subplots(figsize=(6.4, 3.6))
        names = suites + ["all"]
        width = 0.8 * min(np.diff(levels)) / len(names) if len(levels) > 1 else 1
        for i, s in enumerate(names):
            pts = [(nas, *diff_est[(s, nas)]) for nas in levels if (s, nas) in diff_est]
            if not pts:
                continue
            x, y, lo, hi = map(np.array, zip(*pts))
            x = x + (i - (len(names) - 1) / 2) * width
            ax.errorbar(x, y, yerr=[y - lo, hi - y], fmt=MARKER.get(s, "o"), ms=6,
                        color=COLOR.get(s, INK), mec="white", mew=1, elinewidth=1.5,
                        label=SHORT.get(s, "All suites"))
        ax.axhline(0, color=INK2, lw=1)
        xaxis(ax)
        pad = (len(names) / 2 + 0.5) * width
        ax.set_xlim(min(levels) - pad, max(levels) + pad)
        ax.set_ylabel(f"Δ success vs n={ref} (pp)")
        ax.set_title(f"Paired change relative to n={ref} (95% CI)", loc="left", color=INK,
                     pad=24)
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
        ax.set_xlabel("Best minus worst level (pp)")
        ax.set_title("How much each task moves across n_action_steps", loc="left", color=INK)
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
        ax.set_title("Compute cost per control step (synchronous execution)",
                     loc="left", color=INK)
        ax.legend(loc="upper right", fontsize=7)
        save(fig, "fig6_step_time")

    print(f"levels {levels}, reference n={ref}, {len(tasks)} tasks -> {OUT}/")
    for f in sorted(os.listdir(OUT)):
        print("  ", f)


if __name__ == "__main__":
    main()
