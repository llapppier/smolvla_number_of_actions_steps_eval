# rates.py — run from eval/:  python rates.py
import json, glob, collections

rates = collections.defaultdict(dict)   # (suite, task) -> {nas: (wins, n)}
secs = collections.defaultdict(list)
for path in glob.glob("results/sweep_nas*/*/*.jsonl"):
    nas = int(path.split("sweep_nas")[1].split("/")[0])
    for line in open(path):
        r = json.loads(line)
        if "success" not in r:
            continue                      # header line
        w, n = rates[(r["suite"], r["task"])].get(nas, (0, 0))
        rates[(r["suite"], r["task"])][nas] = (w + r["success"], n + 1)
        secs[nas].append(r["sec"])

levels = sorted({nas for d in rates.values() for nas in d})
print("suite            task  " + "  ".join(f"nas{l:>3}" for l in levels))
for (suite, task), d in sorted(rates.items()):
    cols = [f"{100 * d[l][0] / d[l][1]:6.0f}" if l in d else "     -" for l in levels]
    print(f"{suite:<16} {task:>4}  " + "  ".join(cols))
for l in levels:
    print(f"nas{l}: {len(secs[l])} episodes, {sum(secs[l]) / len(secs[l]):.1f} s/episode")
