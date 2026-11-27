"""
Checkpoint Reuse Can Be WRONG, Not Just Stale
Measuring silent corruption from under-approximate dependency tracking.

WHY THIS QUESTION
-----------------
The companion experiment (`experiment_reuse.py`) asks how much recomputation a
conservative invalidation policy WASTES. That is a performance question, and
being too conservative is at worst slow.

The dangerous direction is the other one. A dependency tracker that MISSES an
edge is too permissive, and then reuse is not stale -- it is WRONG. The session
restores, every cell shows a cached value, nothing errors, and the numbers are
silently incorrect.

Notebooks are full of edges a tracker can miss:
  * a cell mutates a shared object in place
  * a cell reads module-level or global state
  * a cell touches a file, clock or RNG
  * a library caches internally

  Q1  At a realistic rate of missed edges, how often does reuse return a
      SILENTLY WRONG value?
  Q2  How far does one missed edge propagate -- is it contained, or does it
      poison the downstream session?
  Q3  Can corruption be caught cheaply, without recomputing everything (which
      would defeat the point of reuse)?

Q3 decides whether the failure is acceptable. A system that is occasionally
wrong but can CHEAPLY DETECT it is usable; one that is silently wrong is not.

Runtime ~1 min CPU, no download.
"""

import json
import os
from collections import defaultdict

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(17)
OUT = os.path.dirname(os.path.abspath(__file__))


def make_session(n_cells=40, max_deps=3, p_hidden=0.0):
    """
    A notebook session.

    `deps` are the edges the TRACKER knows about. `hidden` are real
    dependencies it missed -- in-place mutation, global state, a file read.
    `p_hidden` is the per-cell probability of carrying one.
    """
    deps, hidden, cost = {}, {}, {}
    for i in range(n_cells):
        k = min(int(RNG.integers(0, max_deps + 1)), i)
        deps[i] = sorted(RNG.choice(i, k, replace=False).tolist()) if k else []
        hidden[i] = []
        if i > 0 and RNG.uniform() < p_hidden:
            cand = [j for j in range(i) if j not in deps[i]]
            if cand:
                hidden[i] = [int(RNG.choice(cand))]
        cost[i] = float(RNG.gamma(2.0, 1.5))
    return deps, hidden, cost


def closure(edges, start):
    children = defaultdict(list)
    for c, ds in edges.items():
        for d in ds:
            children[d].append(c)
    seen, stack = set(), [start]
    while stack:
        cur = stack.pop()
        for ch in children[cur]:
            if ch not in seen:
                seen.add(ch)
                stack.append(ch)
    return seen


def true_closure(deps, hidden, start):
    merged = {c: deps[c] + hidden[c] for c in deps}
    return closure(merged, start)


def main():
    print("=" * 78)
    print("Silent corruption from under-approximate dependency tracking")
    print("=" * 78)

    print("\n[1/4] Q1 -- how often is reused state silently WRONG?")
    print("      The tracker invalidates what it knows about. Anything that")
    print("      truly depended on the edit through a MISSED edge is reused")
    print("      while stale -- with no error raised.")
    print("      {:>10} {:>16} {:>16} {:>14}".format(
        "p_hidden", "sessions wrong", "mean bad cells", "worst session"))
    rows = []
    for p in [0.0, 0.02, 0.05, 0.10, 0.20]:
        wrong, bad_counts = 0, []
        for _ in range(300):
            deps, hidden, cost = make_session(p_hidden=p)
            edit = int(RNG.integers(0, len(deps) // 2))
            tracked = closure(deps, edit)
            actual = true_closure(deps, hidden, edit)
            silent = actual - tracked          # stale but reused
            if silent:
                wrong += 1
            bad_counts.append(len(silent))
        rows.append({"p_hidden": p, "frac_sessions_wrong": wrong / 300,
                     "mean_bad_cells": float(np.mean(bad_counts)),
                     "max_bad_cells": int(np.max(bad_counts))})
        print("      {:>10.2f} {:>15.1%} {:>16.2f} {:>14d}".format(
            p, wrong / 300, float(np.mean(bad_counts)), int(np.max(bad_counts))))

    r5 = [r for r in rows if r["p_hidden"] == 0.05][0]
    print(f"\n      At a 5% rate of missed edges -- a modest assumption for")
    print(f"      notebooks full of in-place mutation -- {r5['frac_sessions_wrong']:.0%} of")
    print(f"      sessions return at least one silently wrong value.")

    print("\n[2/4] Q2 -- how far does ONE missed edge propagate?")
    print("      {:>14} {:>18} {:>18}".format(
        "missed edges", "mean corrupted", "max corrupted"))
    prop = []
    for n_missed in [1, 2, 3]:
        sizes = []
        for _ in range(300):
            deps, hidden, cost = make_session(p_hidden=0.0)
            # inject exactly n_missed hidden edges
            for _ in range(n_missed):
                c = int(RNG.integers(1, len(deps)))
                cand = [j for j in range(c) if j not in deps[c]]
                if cand:
                    hidden[c] = hidden[c] + [int(RNG.choice(cand))]
            edit = int(RNG.integers(0, len(deps) // 2))
            silent = true_closure(deps, hidden, edit) - closure(deps, edit)
            sizes.append(len(silent))
        prop.append({"missed_edges": n_missed, "mean": float(np.mean(sizes)),
                     "max": int(np.max(sizes))})
        print("      {:>14} {:>18.2f} {:>18d}".format(
            n_missed, float(np.mean(sizes)), int(np.max(sizes))))
    print("      A single missed edge does not corrupt one cell -- it corrupts")
    print("      that cell and everything genuinely downstream of it.")

    print("\n[3/4] Q3 -- can corruption be caught cheaply?")
    print("      Policy: VERIFY a random sample of reused cells by recomputing")
    print("      them and comparing values. Cost is the sample, not the session.")
    print("      {:>12} {:>16} {:>18} {:>14}".format(
        "sample rate", "detection rate", "extra recompute", "cost ratio"))
    det = []
    for rate in [0.05, 0.10, 0.20, 0.40]:
        caught, totals, extra = 0, 0, []
        for _ in range(400):
            deps, hidden, cost = make_session(p_hidden=0.05)
            edit = int(RNG.integers(0, len(deps) // 2))
            tracked = closure(deps, edit)
            silent = true_closure(deps, hidden, edit) - tracked
            if not silent:
                continue
            totals += 1
            reused = [c for c in deps if c not in tracked]
            k = max(int(rate * len(reused)), 1)
            checked = set(RNG.choice(reused, min(k, len(reused)), replace=False).tolist())
            if checked & silent:
                caught += 1
            # Cost of verification as a fraction of a FULL session recompute.
            # An earlier version divided by the tracked-cell cost, which is
            # near zero whenever the tracker invalidates little -- producing
            # ratios in the billions. The full session is the honest baseline:
            # it is what you would pay to be certain.
            extra.append(sum(cost[c] for c in checked) /
                         max(sum(cost.values()), 1e-9))
        det.append({"sample_rate": rate, "detection": caught / max(totals, 1),
                    "extra_cost_ratio": float(np.mean(extra))})
        print("      {:>12.0%} {:>16.1%} {:>22.1%}".format(
            rate, caught / max(totals, 1), float(np.mean(extra))))

    good = [d for d in det if d["detection"] >= 0.5]
    if good:
        g = good[0]
        print(f"\n      Sampling {g['sample_rate']:.0%} of reused cells catches "
              f"{g['detection']:.0%} of corrupted sessions")
        print(f"      for {g['extra_cost_ratio']:.1%} of a full recompute.")
        print("      That is a dial a system can expose: pay a little compute")
        print("      to convert SILENT wrongness into a LOUD failure.")

    print("\n[4/4] Why this matters more than the speed result")
    print("      The companion experiment shows conservative invalidation")
    print("      wastes about a third of recomputation. That is a cost.")
    print("      This shows the opposite error produces WRONG ANSWERS with no")
    print("      error raised. For a checkpointing system the two failures are")
    print("      not symmetric, and only one of them is survivable.")

    with open(os.path.join(OUT, "results_silent.json"), "w") as f:
        json.dump({"corruption": rows, "propagation": prop,
                   "detection": det}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot([r["p_hidden"] for r in rows],
               [r["frac_sessions_wrong"] for r in rows], marker="o")
    ax[0].set_xlabel("probability a cell has a missed dependency")
    ax[0].set_ylabel("fraction of sessions silently wrong")
    ax[0].set_title("Under-approximate tracking corrupts state")
    ax[0].grid(alpha=0.3)

    ax[1].plot([d["sample_rate"] for d in det],
               [d["detection"] for d in det], marker="s", label="detection rate")
    ax[1].plot([d["sample_rate"] for d in det],
               [d["extra_cost_ratio"] for d in det], marker="o",
               label="extra recompute")
    ax[1].set_xlabel("fraction of reused cells verified")
    ax[1].set_title("Buying loud failures with a little compute")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_silent.png"), dpi=140)
    print("\nDone. Wrote results_silent.json and figure_silent.png")


if __name__ == "__main__":
    main()
