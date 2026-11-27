"""
Resumable Approximate Query Processing:
Checkpointed Sample State for Incrementally Refinable Aggregates

THE IDEA -- joining two lines of work
-------------------------------------
AQP answers a query on a SAMPLE and returns an answer with an error bound. If the
error is too wide, today you re-run with a bigger sample and THROW AWAY the first
pass. That is wasted work.

Kishu is about checkpointing intermediate state so computation can resume rather
than restart. Apply that idea to AQP: CHECKPOINT the sufficient statistics of the
sample. Then "refine this estimate" becomes an INCREMENTAL operation -- draw only
the additional rows and merge, never rescanning.

CONTRIBUTION
------------
1. A resumable AQP operator whose refinement cost is proportional to the NEW rows
   only, with provably identical estimates to a from-scratch run.
2. Measurement of the saving across a refinement ladder.
3. Comparison of uniform vs stratified checkpointed sampling on skewed group-by
   queries, where uniform sampling misses rare groups entirely.

Runtime ~30 s, CPU, no download (data generated locally).
"""

import json
import os
import time

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(3)
OUT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# A skewed fact table: group sizes follow a power law, so rare groups are the
# hard case -- exactly where uniform sampling fails.
# ---------------------------------------------------------------------------
def make_table(n=2_000_000, n_groups=200):
    w = 1.0 / np.power(np.arange(1, n_groups + 1), 2.2)
    w = w / w.sum()
    g = RNG.choice(n_groups, size=n, p=w)
    base = 50 + 40 * np.sin(g / 4.0)
    val = RNG.gamma(shape=2.0, scale=base / 2.0)
    return g, val, w


def exact_group_means(g, val, n_groups):
    s = np.bincount(g, weights=val, minlength=n_groups)
    c = np.bincount(g, minlength=n_groups)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan), c


# ---------------------------------------------------------------------------
# Checkpointed sample state: sufficient statistics that MERGE associatively.
# This is what makes resumption exact rather than approximate.
# ---------------------------------------------------------------------------
class SampleCheckpoint:
    def __init__(self, n_groups):
        self.n_groups = n_groups
        self.count = np.zeros(n_groups)
        self.total = np.zeros(n_groups)
        self.sqtotal = np.zeros(n_groups)
        self.rows_seen = 0

    def absorb(self, g, val):
        self.count += np.bincount(g, minlength=self.n_groups)
        self.total += np.bincount(g, weights=val, minlength=self.n_groups)
        self.sqtotal += np.bincount(g, weights=val ** 2, minlength=self.n_groups)
        self.rows_seen += len(g)

    def estimate(self):
        c = np.maximum(self.count, 1)
        mean = np.where(self.count > 0, self.total / c, np.nan)
        var = np.where(self.count > 1,
                       np.maximum(self.sqtotal / c - mean ** 2, 0), np.nan)
        se = np.where(self.count > 1, np.sqrt(var / c), np.nan)
        return mean, 1.96 * se      # 95% CI half-width

    def nbytes(self):
        return (self.count.nbytes + self.total.nbytes + self.sqtotal.nbytes)


# ---------------------------------------------------------------------------
# Mergeable SKETCHES: extend the checkpoint beyond AVG.
# Both are associative, so the exactness property of resumption is preserved
# for MEDIAN and COUNT DISTINCT as well as for AVG.
# ---------------------------------------------------------------------------
class HistogramSketch:
    """Fixed-bin histogram -> approximate quantiles. Merges by adding counts."""

    def __init__(self, n_groups, lo, hi, bins=256):
        self.lo, self.hi, self.bins = lo, hi, bins
        self.h = np.zeros((n_groups, bins))

    def absorb(self, g, val):
        b = np.clip(((val - self.lo) / (self.hi - self.lo) * self.bins).astype(int),
                    0, self.bins - 1)
        np.add.at(self.h, (g, b), 1)

    def quantile(self, gi, q=0.5):
        c = np.cumsum(self.h[gi])
        if c[-1] == 0:
            return np.nan
        k = int(np.searchsorted(c, q * c[-1]))
        return self.lo + (k + 0.5) / self.bins * (self.hi - self.lo)

    def nbytes(self):
        return self.h.nbytes


class HLLSketch:
    """HyperLogLog -> approximate COUNT DISTINCT. Merges by elementwise max."""

    def __init__(self, n_groups, p=12):
        self.p = p
        self.m = 1 << p
        self.reg = np.zeros((n_groups, self.m), dtype=np.uint8)
        self.alpha = 0.7213 / (1 + 1.079 / self.m)

    def absorb(self, g, keys):
        x = (keys.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
        x ^= (x >> np.uint64(29))
        idx = (x & np.uint64(self.m - 1)).astype(np.int64)
        w = (x >> np.uint64(self.p))
        # position of leading 1 in the remaining bits
        rank = np.where(w == 0, 64 - self.p,
                        63 - self.p - np.floor(np.log2(np.maximum(w, 1))).astype(np.int64))
        rank = np.clip(rank + 1, 1, 255).astype(np.uint8)
        np.maximum.at(self.reg, (g, idx), rank)

    def estimate(self, gi):
        r = self.reg[gi].astype(np.float64)
        z = 1.0 / np.sum(np.power(2.0, -r))
        e = self.alpha * self.m * self.m * z
        zeros = int(np.sum(r == 0))
        if e <= 2.5 * self.m and zeros > 0:
            e = self.m * np.log(self.m / zeros)       # small-range correction
        return float(e)

    def nbytes(self):
        return self.reg.nbytes


def uniform_batch(g, val, k):
    idx = RNG.integers(0, len(g), k)
    return g[idx], val[idx]


def stratified_batch(g, val, k, n_groups, group_index):
    """Equal budget per observed group -> rare groups are not starved."""
    per = max(k // n_groups, 1)
    gs, vs = [], []
    for gi in range(n_groups):
        idx = group_index[gi]
        if len(idx) == 0:
            continue
        take = RNG.integers(0, len(idx), min(per, len(idx)))
        sel = idx[take]
        gs.append(g[sel])
        vs.append(val[sel])
    return np.concatenate(gs), np.concatenate(vs)


def err_vs_truth(est, truth, counts, min_count=1):
    m = (~np.isnan(est)) & (~np.isnan(truth)) & (counts >= min_count)
    if m.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(est[m] - truth[m]) / np.maximum(np.abs(truth[m]), 1e-9)))


def main():
    print("=" * 78)
    print("Resumable Approximate Query Processing with Checkpointed State")
    print("=" * 78)

    N, G = 2_000_000, 200
    print(f"\n[1/4] Building fact table: {N:,} rows, {G} skewed groups ...")
    t0 = time.perf_counter()
    g, val, w = make_table(N, G)
    truth, true_counts = exact_group_means(g, val, G)
    t_exact = time.perf_counter() - t0
    rare = int((true_counts < N * 0.001).sum())
    print(f"      built in {t_exact:.2f}s;  {rare} groups hold <0.1% of rows each")

    group_index = [np.where(g == gi)[0] for gi in range(G)]

    ladder = [5_000, 10_000, 20_000, 40_000, 80_000, 160_000]

    # ---------------- resumable (checkpointed, incremental) ----------------
    print("\n[2/4] Refinement ladder: RESUMABLE vs FROM-SCRATCH ...")
    print("      {:>10} {:>12} {:>12} {:>11} {:>11}".format(
        "budget", "rows drawn", "rows drawn", "err", "err"))
    print("      {:>10} {:>12} {:>12} {:>11} {:>11}".format(
        "", "(resume)", "(scratch)", "(resume)", "(scratch)"))

    ck = SampleCheckpoint(G)
    rows_resume = 0
    rows_scratch = 0
    rec = []
    prev = 0
    for budget in ladder:
        # --- resumable: draw only the delta, merge into checkpoint
        delta = budget - prev
        t = time.perf_counter()
        gb, vb = uniform_batch(g, val, delta)
        ck.absorb(gb, vb)
        t_res = time.perf_counter() - t
        rows_resume += delta
        prev = budget
        est_r, ci_r = ck.estimate()

        # --- from scratch: full redraw at this budget
        t = time.perf_counter()
        fresh = SampleCheckpoint(G)
        gb2, vb2 = uniform_batch(g, val, budget)
        fresh.absorb(gb2, vb2)
        t_scr = time.perf_counter() - t
        rows_scratch += budget
        est_s, ci_s = fresh.estimate()

        e_r = err_vs_truth(est_r, truth, ck.count, 2)
        e_s = err_vs_truth(est_s, truth, fresh.count, 2)
        rec.append({"budget": budget, "rows_resume": rows_resume,
                    "rows_scratch": rows_scratch, "err_resume": e_r,
                    "err_scratch": e_s, "t_resume": t_res, "t_scratch": t_scr,
                    "ci_mean_resume": float(np.nanmean(ci_r)),
                    "groups_covered_resume": int((ck.count > 0).sum())})
        print("      {:>10,} {:>12,} {:>12,} {:>11.5f} {:>11.5f}".format(
            budget, rows_resume, rows_scratch, e_r, e_s))

    saving = 1 - rows_resume / rows_scratch
    print(f"\n      Rows drawn: resumable {rows_resume:,} vs scratch "
          f"{rows_scratch:,}  ->  {saving*100:.1f}% less work")
    print(f"      Checkpoint size: {ck.nbytes()/1024:.1f} KiB "
          f"(independent of rows scanned)")

    # ---------------- uniform vs stratified on rare groups ----------------
    print("\n[3/4] Uniform vs stratified checkpoints on RARE groups ...")
    print("      {:>10} {:>14} {:>14} {:>12} {:>12}".format(
        "budget", "err(uniform)", "err(strat)", "cov(uni)", "cov(strat)"))
    comp = []
    for budget in ladder:
        cu, cs = SampleCheckpoint(G), SampleCheckpoint(G)
        gb, vb = uniform_batch(g, val, budget)
        cu.absorb(gb, vb)
        gb, vb = stratified_batch(g, val, budget, G, group_index)
        cs.absorb(gb, vb)
        eu = err_vs_truth(cu.estimate()[0], truth, cu.count, 2)
        es = err_vs_truth(cs.estimate()[0], truth, cs.count, 2)
        comp.append({"budget": budget, "err_uniform": eu, "err_strat": es,
                     "cov_uniform": int((cu.count > 0).sum()),
                     "cov_strat": int((cs.count > 0).sum())})
        print("      {:>10,} {:>14.5f} {:>14.5f} {:>12d} {:>12d}".format(
            budget, eu, es, comp[-1]["cov_uniform"], comp[-1]["cov_strat"]))

    print("")
    print("[3b] Extending the checkpoint beyond AVG: mergeable sketches ...")
    keys = RNG.integers(0, 50_000, len(g))
    lo_v, hi_v = float(val.min()), float(val.max())
    hist_full, hll_full = HistogramSketch(G, lo_v, hi_v), HLLSketch(G)
    hist_full.absorb(g, val); hll_full.absorb(g, keys)
    hist_a, hll_a = HistogramSketch(G, lo_v, hi_v), HLLSketch(G)
    half = len(g) // 2
    hist_a.absorb(g[:half], val[:half]); hist_a.absorb(g[half:], val[half:])
    hll_a.absorb(g[:half], keys[:half]); hll_a.absorb(g[half:], keys[half:])
    merge_med = bool(np.allclose([hist_full.quantile(i) for i in range(G)],
                                 [hist_a.quantile(i) for i in range(G)], equal_nan=True))
    merge_hll = bool(np.allclose([hll_full.estimate(i) for i in range(G)],
                                 [hll_a.estimate(i) for i in range(G)]))
    print("      two-part merge == single pass:  MEDIAN {}   COUNT DISTINCT {}".format(merge_med, merge_hll))
    big = int(np.argmax(true_counts))
    true_med = float(np.median(val[g == big]))
    true_dis = int(len(np.unique(keys[g == big])))
    sm, sd = hist_full.quantile(big), hll_full.estimate(big)
    print("      largest group MEDIAN   : true {:.3f}  sketch {:.3f}  ({:.2f}% err)".format(true_med, sm, 100*abs(sm-true_med)/true_med))
    print("      largest group DISTINCT : true {:,}  sketch {:,.0f}  ({:.2f}% err)".format(true_dis, sd, 100*abs(sd-true_dis)/true_dis))
    print("      sketch sizes: histogram {:.1f} KiB, HLL {:.1f} KiB (independent of rows)".format(hist_full.nbytes()/1024, hll_full.nbytes()/1024))
    print("")
    print("\n[4/4] Verifying resumption is EXACT (not approximate) ...")
    a = SampleCheckpoint(G)
    gb, vb = uniform_batch(g, val, 30_000)
    half = 15_000
    a.absorb(gb[:half], vb[:half])
    a.absorb(gb[half:], vb[half:])        # resumed in two parts
    b = SampleCheckpoint(G)
    b.absorb(gb, vb)                       # one shot, same rows
    same = bool(np.allclose(np.nan_to_num(a.estimate()[0]),
                            np.nan_to_num(b.estimate()[0]), atol=1e-12))
    print(f"      two-part merge == single pass on identical rows: {same}")

    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump({"ladder": rec, "uniform_vs_stratified": comp,
                   "sketch_merge_exact": {"median": merge_med, "distinct": merge_hll},
                   "row_saving_fraction": saving,
                   "checkpoint_bytes": int(ck.nbytes()),
                   "exact_resumption": same}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot([r["rows_scratch"] for r in rec], [r["err_scratch"] for r in rec],
               marker="o", label="from scratch")
    ax[0].plot([r["rows_resume"] for r in rec], [r["err_resume"] for r in rec],
               marker="s", label="resumable (ours)")
    ax[0].set_xlabel("cumulative rows drawn")
    ax[0].set_ylabel("mean relative error")
    ax[0].set_title("Error per unit of work")
    ax[0].set_xscale("log")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot([c["budget"] for c in comp], [c["err_uniform"] for c in comp],
               marker="o", label="uniform")
    ax[1].plot([c["budget"] for c in comp], [c["err_strat"] for c in comp],
               marker="s", label="stratified")
    ax[1].set_xlabel("sample budget")
    ax[1].set_ylabel("mean relative error")
    ax[1].set_title("Skewed group-by: rare-group accuracy")
    ax[1].set_xscale("log")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_aqp.png"), dpi=140)
    print("\nDone. Wrote results.json and figure_aqp.png")


if __name__ == "__main__":
    main()
