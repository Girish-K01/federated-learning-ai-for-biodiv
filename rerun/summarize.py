"""Summarize results/*.json: mean ± std over seeds, plus paired differences with 95% CIs.

Primary metric: test_acc_original, the final-round accuracy on one un-augmented
spectrogram per held-out clip.
"""

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57}  # two-sided t, by degrees of freedom

runs = defaultdict(dict)  # (split, setup) -> seed -> result
for f in sorted((Path(__file__).parent / "results").glob("*_seed*.json")):
    r = json.loads(f.read_text())
    runs[(r["config"]["split"], r["setup"])][r["config"]["seed"]] = r


def pct(xs):
    xs = [100 * x for x in xs]
    return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f}" if len(xs) > 1 else f"{xs[0]:.1f}"


print("## Final-round accuracy (%), mean ± std over seeds\n")
print("| Split | Setup | Seeds | Test, originals (primary) | Test, all 9 variants | Validation, originals | Minutes per run |")
print("|---|---|---|---|---|---|---|")
order = [("source", "centralized"), ("source", "fedavg"), ("source", "local"), ("clip", "centralized")]
for key in order:
    rs = list(runs.get(key, {}).values())
    if not rs:
        continue
    f = [r["final"] for r in rs]
    print(
        f"| {key[0]} | {key[1]} | {len(rs)} | {pct([x['test_acc_original'] for x in f])} "
        f"| {pct([x['test_acc_all'] for x in f])} | {pct([x['val_acc_original'] for x in f])} "
        f"| {st.mean(r['wall_seconds'] for r in rs) / 60:.0f} |"
    )


def paired(a, b, label):
    ra, rb = runs.get(a, {}), runs.get(b, {})
    seeds = sorted(set(ra) & set(rb))
    if not seeds:
        return
    d = [100 * (ra[s]["final"]["test_acc_original"] - rb[s]["final"]["test_acc_original"]) for s in seeds]
    if len(d) > 1:
        half = T95[len(d) - 1] * st.stdev(d) / len(d) ** 0.5
        ci = f"[{st.mean(d) - half:+.1f}, {st.mean(d) + half:+.1f}]"
    else:
        ci = "n/a (1 seed)"
    print(f"| {label} | {len(d)} | {st.mean(d):+.1f} | {ci} |")


print("\n## Paired differences in test accuracy (originals), percentage points\n")
print("| Comparison | Seeds | Mean difference | 95% CI |")
print("|---|---|---|---|")
paired(("source", "fedavg"), ("source", "centralized"), "FedAvg − centralized (source split)")
paired(("source", "fedavg"), ("source", "local"), "FedAvg − local-only (source split)")
paired(("clip", "centralized"), ("source", "centralized"), "Clip split − source split (centralized)*")
print("\n*Different test sets, so this measures how much the clip-level split flatters the same model, not a paired effect on one test set.")
