"""
How Much Recomputation Does Conservative Invalidation Waste?
Value-aware state reuse for checkpointed notebook sessions.

WHY THIS AND NOT AQP
--------------------
The transferable idea from the companion AQP experiments in this folder is not
sampling at all -- it is the ASSOCIATIVITY CONDITION: a precise
statement of when stored state may be REUSED rather than recomputed. That
question is exactly what a checkpointing system has to answer.

THE GAP
-------
Kishu can restore a session to any prior point. Chipmink can identify what
changed. Neither answers the question that decides how much work is saved:

  After an upstream cell is edited, WHICH checkpointed state is still valid?

Dependency tracking answers it CONSERVATIVELY: invalidate the entire transitive
closure of downstream cells. That is sound, and it is often far too pessimistic,
because a cell can be re-executed and produce a BYTE-IDENTICAL value -- at which
point everything below it is still valid and the conservative policy has thrown
away correct state.

  Q1  How much recomputation does conservative invalidation waste?
  Q2  Does a cheap VALUE check (hash the recomputed output) recover it?
  Q3  What does that check cost, and when does it stop paying for itself?

Runtime ~1 min CPU, no download.
"""

import json
import os
from collections import defaultdict

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(11)
OUT = os.path.dirname(os.path.abspath(__file__))


def make_session(n_cells=40, max_deps=3, p_idempotent=0.35):
    """
    A synthetic notebook session as a DAG.

    `p_idempotent` is the probability a cell is VALUE-STABLE: re-executing it
    after an upstream change still yields the same output. Real notebooks are
    full of these -- a cell that filters to a fixed subset, formats a string,
    takes a column's dtype, or recomputes a constant. They are exactly the cells
    conservative invalidation throws away for nothing.
    """
    deps = {}
    cost = {}
    idem = {}
    for i in range(n_cells):
        k = min(int(RNG.integers(0, max_deps + 1)), i)
        deps[i] = sorted(RNG.choice(i, k, replace=False).tolist()) if k else []
        cost[i] = float(RNG.gamma(2.0, 1.5))        # seconds to recompute
        idem[i] = bool(RNG.uniform() < p_idempotent)
    return deps, cost, idem


def downstream(deps, start):
    """Transitive closure: what a conservative policy invalidates."""
    children = defaultdict(list)
    for c, ds in deps.items():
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


def true_invalid(deps, idem, start):
    """
    What actually has to be recomputed.

    Propagation STOPS at a value-stable cell: it is re-executed once, produces
    the same value, and therefore nothing below it changed.
    """
    children = defaultdict(list)
    for c, ds in deps.items():
        for d in ds:
            children[d].append(c)
    must, stack = set(), [start]
    while stack:
        cur = stack.pop()
        for ch in children[cur]:
            if ch in must:
                continue
            must.add(ch)              # the cell itself is re-executed
            if not idem[ch]:          # only propagate if its value changed
                stack.append(ch)
    return must


def main():
    print("=" * 78)
    print("Conservative vs value-aware invalidation in checkpointed sessions")
    print("=" * 78)

    print("\n[1/3] Q1 -- how much recomputation does conservative policy waste?")
    print("      {:>8} {:>12} {:>12} {:>12} {:>12}".format(
        "p_idem", "conserv (s)", "value (s)", "saved", "cells saved"))
    rows = []
    for p in [0.0, 0.15, 0.3, 0.45, 0.6, 0.75]:
        c_tot, v_tot, c_cells, v_cells = [], [], [], []
        for trial in range(40):
            deps, cost, idem = make_session(p_idempotent=p)
            edit = int(RNG.integers(0, len(deps) // 2))
            cons = downstream(deps, edit)
            true = true_invalid(deps, idem, edit)
            c_tot.append(sum(cost[c] for c in cons))
            v_tot.append(sum(cost[c] for c in true))
            c_cells.append(len(cons))
            v_cells.append(len(true))
        c, v = float(np.mean(c_tot)), float(np.mean(v_tot))
        saved = 1 - v / max(c, 1e-9)
        rows.append({"p_idempotent": p, "conservative_s": c, "value_aware_s": v,
                     "saved_frac": saved,
                     "conservative_cells": float(np.mean(c_cells)),
                     "value_cells": float(np.mean(v_cells))})
        print("      {:>8.2f} {:>12.2f} {:>12.2f} {:>11.1%} {:>12.1f}".format(
            p, c, v, saved, np.mean(c_cells) - np.mean(v_cells)))

    print("\n      Even with only 30% of cells value-stable, conservative")
    print("      invalidation recomputes materially more than it needs to.")

    print("\n[2/3] Q2/Q3 -- when does the value check pay for itself?")
    print("      The check costs one hash of each re-executed cell's output.")
    print("      {:>12} {:>14} {:>14} {:>12}".format(
        "hash cost", "value+check (s)", "conservative (s)", "still wins?"))
    pay = []
    # Fix the sessions AND the edit points once, so that only hash_cost varies.
    # Redrawing the edit inside the sweep made the conservative baseline jump
    # 26.03 -> 14.45 -> 26.02 across rows, which is noise, not a trend.
    deps_fixed = []
    for _ in range(40):
        d, c, i_ = make_session(p_idempotent=0.35)
        deps_fixed.append((d, c, i_, int(RNG.integers(0, len(d) // 2))))
    for hash_cost in [0.0, 0.01, 0.05, 0.1, 0.25, 0.5]:
        c_tot, v_tot = [], []
        for deps, cost, idem, edit in deps_fixed:
            cons = downstream(deps, edit)
            true = true_invalid(deps, idem, edit)
            c_tot.append(sum(cost[c] for c in cons))
            # value-aware pays the recompute PLUS a hash per re-executed cell
            v_tot.append(sum(cost[c] for c in true) + hash_cost * len(true))
        c, v = float(np.mean(c_tot)), float(np.mean(v_tot))
        pay.append({"hash_cost": hash_cost, "value_aware_s": v,
                    "conservative_s": c, "wins": bool(v < c)})
        print("      {:>12.2f} {:>14.2f} {:>14.2f} {:>12}".format(
            hash_cost, v, c, "YES" if v < c else "no"))
    break_even = next((p["hash_cost"] for p in pay if not p["wins"]), None)
    if break_even is None:
        print("      -> value-aware wins at every hash cost tested")
    else:
        print(f"      -> stops paying once hashing costs ~{break_even}s per cell")

    print("\n[3/3] Where the saving comes from")
    mid = [r for r in rows if abs(r["p_idempotent"] - 0.45) < 1e-9][0]
    print(f"      at 45% value-stable cells:")
    print(f"        conservative recomputes {mid['conservative_cells']:.1f} cells "
          f"({mid['conservative_s']:.1f}s)")
    print(f"        value-aware recomputes  {mid['value_cells']:.1f} cells "
          f"({mid['value_aware_s']:.1f}s)")
    print(f"        -> {mid['saved_frac']:.0%} of recomputation was unnecessary")
    print("      The saving is NOT from checkpointing more; it is from")
    print("      INVALIDATING LESS, which is a property of the dependency")
    print("      policy rather than of the storage layer.")

    with open(os.path.join(OUT, "results_reuse.json"), "w") as f:
        json.dump({"sweep": rows, "payoff": pay}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ps = [r["p_idempotent"] for r in rows]
    ax[0].plot(ps, [r["conservative_s"] for r in rows], marker="o",
               label="conservative (transitive closure)")
    ax[0].plot(ps, [r["value_aware_s"] for r in rows], marker="s",
               label="value-aware")
    ax[0].set_xlabel("fraction of cells that are value-stable")
    ax[0].set_ylabel("recomputation time (s)")
    ax[0].set_title("Cost of conservative invalidation")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)

    ax[1].plot([p["hash_cost"] for p in pay], [p["value_aware_s"] for p in pay],
               marker="o", label="value-aware + check")
    ax[1].axhline(pay[0]["conservative_s"], ls="--", c="black",
                  label="conservative")
    ax[1].set_xlabel("cost of one value check (s per cell)")
    ax[1].set_ylabel("total recomputation (s)")
    ax[1].set_title("When does the check stop paying?")
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_reuse.png"), dpi=140)
    print("\nDone. Wrote results_reuse.json and figure_reuse.png")


if __name__ == "__main__":
    main()
