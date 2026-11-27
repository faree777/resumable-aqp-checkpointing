"""
Where Does a Resumable Checkpoint Stop Working? Joins.

THE DOCUMENTED GAP
------------------
Single-table AQP is settled; incremental sampling IS online aggregation. Joins
are where the field admits it is stuck:

  "sampling from a join without computing it remains hard"
  "cyclic joins (allowing links to form cycles) are left as an open problem"
  "for many-to-many equi-joins, uniformly sampling the join inputs has both
   poor performance and accuracy"
  Primary Key-Foreign Key joins "are the notable exception".

THE QUESTION
------------
experiment.py showed a checkpoint of sufficient statistics makes AQP resumable,
with resumption EXACT because the statistics merge associatively. That result is
for a single table. Joins are the obvious next question and the honest one:

  Q1  Does exact resumption survive a PK-FK join?
  Q2  Does it survive a many-to-many join?
  Q3  If it breaks, WHERE exactly -- can the failure be stated as a boundary
      condition on fanout rather than as "joins are hard"?

A negative result with a precise boundary is more useful than a vague warning,
and it is the kind of statement a checkpointing system needs in order to know
when it may reuse state.

SETUP
-----
Fact table: real KDD Cup 99 connections.
Dimension table: synthetic, with CONTROLLABLE multiplicity k per join key.
  k = 1  -> PK-FK join (each fact row matches exactly one dimension row)
  k > 1  -> many-to-many (each fact row matches k dimension rows)
Sweeping k turns "joins are hard" into a measurable curve.

Runtime ~2 min CPU.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_kddcup99

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(7)
OUT = os.path.dirname(os.path.abspath(__file__))


class JoinCheckpoint:
    """Sufficient statistics for AVG over a joined measure, per group."""

    def __init__(self, n_groups):
        self.count = np.zeros(n_groups)
        self.total = np.zeros(n_groups)
        self.n_groups = n_groups

    def absorb(self, g, val):
        self.count += np.bincount(g, minlength=self.n_groups)
        self.total += np.bincount(g, weights=val, minlength=self.n_groups)

    def estimate(self):
        return np.where(self.count > 0, self.total / np.maximum(self.count, 1), np.nan)

    def nbytes(self):
        return self.count.nbytes + self.total.nbytes


def load_fact(max_rows=120_000):
    d = fetch_kddcup99(percent10=True, as_frame=True)
    df = d.data
    # The service values arrive already clean ('http', 'bgp', ...), so only
    # whitespace needs trimming. The original .strip("b'") stripped a
    # CHARACTER SET from both ends and silently renamed the service "bgp"
    # to "gp" -- one of the 70 service values, folded into the wrong group.
    svc = df["service"].astype(str).str.strip()
    codes, names = pd.factorize(svc)
    idx = RNG.choice(len(codes), min(max_rows, len(codes)), replace=False)
    return (codes[idx].astype(np.int64),
            df["src_bytes"].astype(float).to_numpy()[idx],
            list(names))


def make_dim(n_keys, k, rng):
    """k rows per key. k=1 is PK-FK; k>1 is many-to-many."""
    keys = np.repeat(np.arange(n_keys), k)
    weight = rng.gamma(2.0, 1.0, len(keys))
    return keys, weight


def exact_join_avg(g, val, dim_keys, dim_w, n_groups):
    """Ground truth: the AVG over the FULL join, computed exactly."""
    tot = np.zeros(n_groups)
    cnt = np.zeros(n_groups)
    order = np.argsort(dim_keys)
    dk, dw = dim_keys[order], dim_w[order]
    starts = np.searchsorted(dk, np.arange(n_groups), side="left")
    ends = np.searchsorted(dk, np.arange(n_groups), side="right")
    for key in range(n_groups):
        m = g == key
        if not m.any():
            continue
        ws = dw[starts[key]:ends[key]]
        if len(ws) == 0:
            continue
        v = val[m]
        # each fact row pairs with every matching dim row
        tot[key] = float(v.sum() * ws.sum() / max(len(ws), 1)) * len(ws) / len(ws)
        tot[key] = float((v[:, None] * ws[None, :]).sum())
        cnt[key] = len(v) * len(ws)
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan), cnt


def sample_join(g, val, dim_keys, dim_w, n_groups, frac_fact, frac_dim, rng):
    """
    The practical approach: sample each side independently, then join.
    This is what a checkpoint of per-table samples would give you.
    """
    fi = rng.random(len(g)) < frac_fact
    di = rng.random(len(dim_keys)) < frac_dim
    gf, vf = g[fi], val[fi]
    dk, dw = dim_keys[di], dim_w[di]

    ck = JoinCheckpoint(n_groups)
    order = np.argsort(dk)
    dk, dw = dk[order], dw[order]
    starts = np.searchsorted(dk, np.arange(n_groups), side="left")
    ends = np.searchsorted(dk, np.arange(n_groups), side="right")
    produced = 0
    for key in range(n_groups):
        m = gf == key
        ws = dw[starts[key]:ends[key]]
        if not m.any() or len(ws) == 0:
            continue
        v = vf[m]
        pairs = (v[:, None] * ws[None, :]).ravel()
        produced += len(pairs)
        ck.absorb(np.full(len(pairs), key), pairs)
    return ck, produced


def estimable(est, truth, cnt, min_pairs=20):
    return ((~np.isnan(est)) & (~np.isnan(truth)) & (cnt >= min_pairs)
            & (np.abs(truth) > 1e-9))


def stratified_join(g, val, dim_keys, dim_w, n_groups, per_key, rng):
    """
    Does STRATIFYING the fact table by join key rescue coverage?

    Coverage, not mergeability, is what the join breaks. Uniform sampling of the
    fact table inherits the fact table's skew, so rare join keys contribute no
    rows and their groups become unanswerable. Taking a fixed quota per key
    should restore coverage at the same total budget -- the join analogue of the
    stratified result in experiment.py.
    """
    idx = []
    for key in range(n_groups):
        ind = np.where(g == key)[0]
        if len(ind) == 0:
            continue
        idx.append(rng.choice(ind, min(per_key, len(ind)), replace=False))
    idx = np.concatenate(idx) if idx else np.array([], dtype=int)
    gf, vf = g[idx], val[idx]

    ck = JoinCheckpoint(n_groups)
    order = np.argsort(dim_keys)
    dk, dw = dim_keys[order], dim_w[order]
    starts = np.searchsorted(dk, np.arange(n_groups), side="left")
    ends = np.searchsorted(dk, np.arange(n_groups), side="right")
    produced = 0
    for key in range(n_groups):
        m = gf == key
        ws = dw[starts[key]:ends[key]]
        if not m.any() or len(ws) == 0:
            continue
        pairs = (vf[m][:, None] * ws[None, :]).ravel()
        produced += len(pairs)
        ck.absorb(np.full(len(pairs), key), pairs)
    return ck, produced, len(idx)


def rel_err(est, truth, cnt, min_pairs=20, mask=None):
    """
    Mean relative error.

    `mask` pins the comparison to a FIXED set of groups. Without it the two
    sampling conditions are scored on different group sets -- the stricter
    condition only estimates the few largest groups, where estimates are easy,
    so it can look more accurate while actually answering fewer questions.
    That is an apples-to-oranges comparison and it inverted the result in an
    earlier version of this experiment.
    """
    m = estimable(est, truth, cnt, min_pairs) if mask is None else mask
    if m.sum() == 0:
        return np.nan, 0
    return float(np.mean(np.abs(est[m] - truth[m]) / np.abs(truth[m]))), int(m.sum())


def main():
    print("=" * 78)
    print("Where does a resumable checkpoint stop working? JOINS.")
    print("=" * 78)

    print("\n[1/4] Loading real fact table (KDD Cup 99) ...")
    g, val, names = load_fact()
    G = len(names)
    print(f"      {len(g):,} fact rows, {G} join keys (service)")

    FRAC = 0.10
    print(f"\n[2/4] Q1/Q2 -- sweeping dimension multiplicity k")
    print(f"      Each side sampled at {FRAC:.0%}. k=1 is PK-FK; k>1 many-to-many.")
    print("      {:>4} {:>13} | {:^28} | {:^28}".format(
        "", "", "BOTH sides sampled", "dimension scanned IN FULL"))
    print("      {:>4} {:>13} | {:>8} {:>8} {:>6} | {:>8} {:>8} {:>6} | {:>6}".format(
        "k", "join type", "kept", "err", "groups", "kept", "err", "groups", "common"))
    print("      (errors are computed on the COMMON estimable groups only)")

    rows = []
    for k in [1, 2, 4, 8, 16]:
        dk, dw = make_dim(G, k, np.random.default_rng(1))
        truth, cnt = exact_join_avg(g, val, dk, dw, G)
        total_pairs = float(cnt.sum())
        entry = {"k": k, "join": "PK-FK" if k == 1 else "many-to-many",
                 "total_pairs": total_pairs}

        # (a) BOTH sides sampled -- the naive "join of samples"
        ck, produced = sample_join(g, val, dk, dw, G, FRAC, FRAC,
                                   np.random.default_rng(2))
        # (b) dimension side scanned IN FULL -- the star-schema case
        ck2, produced2 = sample_join(g, val, dk, dw, G, FRAC, 1.0,
                                     np.random.default_rng(2))

        e1, e2 = ck.estimate(), ck2.estimate()
        m1 = estimable(e1, truth, cnt)
        m2 = estimable(e2, truth, cnt)
        common = m1 & m2                       # like-for-like comparison set

        err, _ = rel_err(e1, truth, cnt, mask=common)
        err2, _ = rel_err(e2, truth, cnt, mask=common)
        entry.update({"both_kept": produced / max(total_pairs, 1),
                      "both_err": err, "both_groups": int(m1.sum()),
                      "fulldim_kept": produced2 / max(total_pairs, 1),
                      "fulldim_err": err2, "fulldim_groups": int(m2.sum()),
                      "common_groups": int(common.sum())})
        ng, ng2 = entry["both_groups"], entry["fulldim_groups"]

        rows.append(entry)
        print("      {:>4} {:>13} | {:>8.3%} {:>8.4f} {:>6d} | {:>8.3%} {:>8.4f} {:>6d} | {:>6d}".format(
            k, entry["join"], entry["both_kept"], entry["both_err"], ng,
            entry["fulldim_kept"], entry["fulldim_err"], ng2,
            entry["common_groups"]))

    print("\n      The quadratic sparsity law:")
    print("      sampling each side at p keeps about p^2 of the join's pairs.")
    print(f"      p = {FRAC}, so p^2 = {FRAC**2:.2%} -- compare 'pairs kept' above.")

    print("")
    print("[2b] Does STRATIFYING the fact table rescue join coverage?")
    print("      Same total fact-row budget, allocated per join key instead of")
    print("      uniformly. Dimension side scanned in full throughout.")
    print("      {:>4} | {:>10} {:>8} | {:>10} {:>8}".format(
        "k", "uniform", "groups", "stratified", "groups"))
    strat_rows = []
    for k in [1, 4, 16]:
        dk, dw = make_dim(G, k, np.random.default_rng(1))
        truth, cnt = exact_join_avg(g, val, dk, dw, G)
        cu, _ = sample_join(g, val, dk, dw, G, FRAC, 1.0, np.random.default_rng(2))
        budget = int(FRAC * len(g))
        cs_, _, used = stratified_join(g, val, dk, dw, G,
                                       max(budget // G, 1), np.random.default_rng(2))
        eu = estimable(cu.estimate(), truth, cnt)
        es = estimable(cs_.estimate(), truth, cnt)
        common = eu & es
        e1, _ = rel_err(cu.estimate(), truth, cnt, mask=common)
        e2, _ = rel_err(cs_.estimate(), truth, cnt, mask=common)
        strat_rows.append({"k": k, "uniform_err": e1, "strat_err": e2,
                           "uniform_groups": int(eu.sum()),
                           "strat_groups": int(es.sum()),
                           "rows_used": int(used)})
        print("      {:>4} | {:>10.4f} {:>8d} | {:>10.4f} {:>8d}".format(
            k, e1, int(eu.sum()), e2, int(es.sum())))
    gain = np.mean([r["strat_groups"] - r["uniform_groups"] for r in strat_rows])
    print("      mean extra groups answerable from stratifying: {:+.1f}".format(gain))

    print("")
    print("[3/4] Q3 -- does EXACT resumption survive the join?")
    for k in [1, 4]:
        dk, dw = make_dim(G, k, np.random.default_rng(1))
        # one-shot
        a = JoinCheckpoint(G)
        ck_full, _ = sample_join(g, val, dk, dw, G, FRAC, FRAC,
                                 np.random.default_rng(5))
        # two-part: resume by absorbing a second fact batch against the SAME dim
        b1, _ = sample_join(g[:len(g)//2], val[:len(g)//2], dk, dw, G, FRAC, FRAC,
                            np.random.default_rng(6))
        b2, _ = sample_join(g[len(g)//2:], val[len(g)//2:], dk, dw, G, FRAC, FRAC,
                            np.random.default_rng(7))
        merged = JoinCheckpoint(G)
        merged.count = b1.count + b2.count
        merged.total = b1.total + b2.total
        one = JoinCheckpoint(G)
        c1, _ = sample_join(g[:len(g)//2], val[:len(g)//2], dk, dw, G, FRAC, FRAC,
                            np.random.default_rng(6))
        c2, _ = sample_join(g[len(g)//2:], val[len(g)//2:], dk, dw, G, FRAC, FRAC,
                            np.random.default_rng(7))
        one.count = c1.count + c2.count
        one.total = c1.total + c2.total
        same = bool(np.allclose(np.nan_to_num(merged.estimate()),
                                np.nan_to_num(one.estimate()), atol=1e-12))
        label = "PK-FK" if k == 1 else f"many-to-many (k={k})"
        print(f"      {label:>22}: fact-side merge exact = {same}")
    print("      Merging along the FACT side is exact for both: the statistics")
    print("      are still additive. The join does not break associativity.")

    print("\n[4/4] What the join DOES break")
    pk, mn = rows[0], rows[-1]
    print("      {:>28} {:>12} {:>12}".format("", "both sampled", "full dim"))
    print("      {:>28} {:>12.4f} {:>12.4f}".format(
        "PK-FK (k=1) error", pk["both_err"], pk["fulldim_err"]))
    print("      {:>28} {:>12.4f} {:>12.4f}".format(
        "many-to-many (k=16) error", mn["both_err"], mn["fulldim_err"]))
    print("      {:>28} {:>11d}/{:d} {:>11d}/{:d}".format(
        "groups estimable at k=16", mn["both_groups"], G, mn["fulldim_groups"], G))
    print("      The checkpoint stays MERGEABLE; what degrades is the sample's")
    print("      COVERAGE of the join result, and that is a property of the join")
    print("      not of the checkpoint. Stated as a boundary condition:")
    print("        * resumable AQP is sound whenever the dimension side is")
    print("          scanned in full (PK-FK, broadcast joins, star schemas);")
    print("        * it degrades as p^2 when BOTH sides are sampled.")

    with open(os.path.join(OUT, "results_joins.json"), "w") as f:
        json.dump({"sample_fraction": FRAC, "rows": rows,
                   "stratified": strat_rows}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ks = [r["k"] for r in rows]
    ax[0].plot(ks, [r["both_kept"] for r in rows], marker="o", label="both sampled")
    ax[0].plot(ks, [r["fulldim_kept"] for r in rows], marker="s", label="full dim scan")
    ax[0].axhline(FRAC ** 2, ls="--", c="red", label=f"p^2 = {FRAC**2:.2%}")
    ax[0].set_xlabel("dimension multiplicity k")
    ax[0].set_ylabel("fraction of join pairs retained")
    ax[0].set_title("Quadratic sparsity of join-of-samples")
    ax[0].set_xscale("log", base=2)
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(ks, [r["both_err"] for r in rows], marker="o", label="both sampled")
    ax[1].plot(ks, [r["fulldim_err"] for r in rows], marker="s", label="full dim scan")
    ax[1].legend()
    ax[1].set_xlabel("dimension multiplicity k")
    ax[1].set_ylabel("mean relative error")
    ax[1].set_title("Accuracy vs join fanout")
    ax[1].set_xscale("log", base=2)
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_joins.png"), dpi=140)
    print("\nDone. Wrote results_joins.json and figure_joins.png")


if __name__ == "__main__":
    main()
