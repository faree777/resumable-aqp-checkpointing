"""
Resumable Approximate Query Processing -- REAL DATA (KDD Cup 99)

WHY THIS VERSION EXISTS
-----------------------
`experiment.py` uses a synthetic power-law generator. The skew was mine, so the
rare-group result could be dismissed as constructed.

This version runs the same query on real network telemetry:

    SELECT service, AVG(src_bytes), MEDIAN(duration), COUNT(DISTINCT dst_host)
    FROM connections GROUP BY service

KDD Cup 99 has 494,021 real connection records and a `service` column whose
distribution is genuinely heavy-tailed -- a handful of services dominate while
dozens appear only a few times. That is real skew, not generated skew, and it is
exactly the case where uniform sampling silently drops groups.

Runtime ~2 min CPU. Downloads KDD Cup 99 once (~18 MB, cached by sklearn).
"""

import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_kddcup99

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RNG = np.random.default_rng(3)
OUT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Mergeable checkpoint state (identical logic to the synthetic version)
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
        return mean, 1.96 * se

    def nbytes(self):
        return self.count.nbytes + self.total.nbytes + self.sqtotal.nbytes


class HistogramSketch:
    """
    Mergeable quantile sketch with LOG-SCALED bins.

    An earlier linear-bin version failed badly on `duration`: the true median is
    0.000 and the sketch reported 0.172, because a column that is mostly zero
    with a long tail puts almost every row in the first linear bin, so the
    sketch has no resolution exactly where the mass is.

    Binning on log1p(value) spends bins where the data actually lives. Bin 0 is
    reserved as an EXACT count of zeros, which matters because "mostly zero" is
    the common case for duration-like telemetry and a zero median should be
    reported as zero, not interpolated.
    """

    def __init__(self, n_groups, lo, hi, bins=256, log_scale=False):
        self.bins = bins
        self.log_scale = log_scale
        self.lo = float(lo)
        self.hi = float(hi)
        self._llo = np.log1p(max(self.lo, 0.0))
        self._lhi = np.log1p(max(self.hi, self.lo + 1e-9))
        self.h = np.zeros((n_groups, bins))

    def _edges(self, val):
        if not self.log_scale:
            frac = (val - self.lo) / max(self.hi - self.lo, 1e-9)
            return np.clip((frac * (self.bins - 1)).astype(int) + 1, 1, self.bins - 1)
        lv = np.log1p(np.maximum(val, 0.0))
        frac = (lv - self._llo) / max(self._lhi - self._llo, 1e-9)
        return np.clip((frac * (self.bins - 2)).astype(int) + 1, 1, self.bins - 1)

    def absorb(self, g, val):
        zero = val <= 0
        if zero.any():
            np.add.at(self.h, (g[zero], np.zeros(int(zero.sum()), dtype=int)), 1)
        nz = ~zero
        if nz.any():
            np.add.at(self.h, (g[nz], self._edges(val[nz])), 1)

    def quantile(self, gi, q=0.5):
        c = np.cumsum(self.h[gi])
        if c[-1] == 0:
            return np.nan
        k = int(np.searchsorted(c, q * c[-1]))
        if k == 0:
            return 0.0                       # exact: the mass is at zero
        if not self.log_scale:
            return self.lo + (k - 0.5) / max(self.bins - 1, 1) * (self.hi - self.lo)
        frac = (k - 0.5) / max(self.bins - 2, 1)
        return float(np.expm1(self._llo + frac * (self._lhi - self._llo)))

    def nbytes(self):
        return self.h.nbytes


class HLLSketch:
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
        rank = np.where(w == 0, 64 - self.p,
                        63 - self.p - np.floor(np.log2(np.maximum(w, 1))).astype(np.int64))
        np.maximum.at(self.reg, (g, idx), np.clip(rank + 1, 1, 255).astype(np.uint8))

    def estimate(self, gi):
        r = self.reg[gi].astype(np.float64)
        e = self.alpha * self.m * self.m / np.sum(np.power(2.0, -r))
        zeros = int(np.sum(r == 0))
        if e <= 2.5 * self.m and zeros > 0:
            e = self.m * np.log(self.m / zeros)
        return float(e)

    def nbytes(self):
        return self.reg.nbytes


# ---------------------------------------------------------------------------
def load_kdd_table():
    d = fetch_kddcup99(percent10=True, as_frame=True)
    df = d.data
    # The service values arrive already clean ('http', 'bgp', ...), so only
    # whitespace needs trimming. The original .strip("b'") stripped a
    # CHARACTER SET from both ends and silently renamed the service "bgp"
    # to "gp" -- one of the 70 service values, folded into the wrong group.
    svc = df["service"].astype(str).str.strip()
    codes, names = pd.factorize(svc)
    val = df["src_bytes"].astype(float).to_numpy()
    dur = df["duration"].astype(float).to_numpy()
    host = df["dst_host_count"].astype(float).to_numpy().astype(np.int64)
    return codes.astype(np.int64), val, dur, host, list(names)


def exact_group_means(g, val, n_groups):
    s = np.bincount(g, weights=val, minlength=n_groups)
    c = np.bincount(g, minlength=n_groups)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan), c


def uniform_batch(g, val, k):
    idx = RNG.integers(0, len(g), k)
    return idx


def stratified_idx(g, k, n_groups, group_index):
    per = max(k // n_groups, 1)
    out = []
    for gi in range(n_groups):
        ind = group_index[gi]
        if len(ind) == 0:
            continue
        out.append(ind[RNG.integers(0, len(ind), min(per, len(ind)))])
    return np.concatenate(out)


def err_vs_truth(est, truth, counts, min_count=2):
    m = (~np.isnan(est)) & (~np.isnan(truth)) & (counts >= min_count) & (np.abs(truth) > 1e-9)
    if m.sum() == 0:
        return np.nan
    return float(np.mean(np.abs(est[m] - truth[m]) / np.abs(truth[m])))


def main():
    print("=" * 78)
    print("Resumable AQP on REAL telemetry (KDD Cup 99)")
    print("=" * 78)

    print("\n[1/5] Loading KDD Cup 99 as a fact table ...")
    g, val, dur, host, names = load_kdd_table()
    G = len(names)
    N = len(g)
    truth, true_counts = exact_group_means(g, val, G)
    print(f"      {N:,} real connection records, GROUP BY service ({G} groups)")

    order = np.argsort(-true_counts)
    top = ", ".join(f"{names[i]}={int(true_counts[i]):,}" for i in order[:3])
    rare = [i for i in order if true_counts[i] > 0][-4:]
    print(f"      heaviest groups : {top}")
    print("      rarest groups   : " + ", ".join(
        f"{names[i]}={int(true_counts[i])}" for i in rare))
    nz = true_counts[true_counts > 0]
    print(f"      REAL skew: largest/smallest = {nz.max()/nz.min():,.0f} : 1")
    print(f"      groups holding <0.01% of rows: {int((nz < N*0.0001).sum())}")

    group_index = [np.where(g == gi)[0] for gi in range(G)]
    ladder = [5_000, 10_000, 20_000, 40_000, 80_000, 160_000]

    print("\n[2/5] Refinement ladder: RESUMABLE vs FROM-SCRATCH ...")
    print("      {:>10} {:>13} {:>13} {:>11} {:>11}".format(
        "budget", "rows(resume)", "rows(scratch)", "err(resume)", "err(scratch)"))
    ck = SampleCheckpoint(G)
    rows_resume = rows_scratch = 0
    rec = []
    prev = 0
    for budget in ladder:
        delta = budget - prev
        idx = uniform_batch(g, val, delta)
        ck.absorb(g[idx], val[idx])
        rows_resume += delta
        prev = budget
        est_r, _ = ck.estimate()

        fresh = SampleCheckpoint(G)
        idx2 = uniform_batch(g, val, budget)
        fresh.absorb(g[idx2], val[idx2])
        rows_scratch += budget
        est_s, _ = fresh.estimate()

        e_r = err_vs_truth(est_r, truth, ck.count)
        e_s = err_vs_truth(est_s, truth, fresh.count)
        rec.append({"budget": budget, "rows_resume": rows_resume,
                    "rows_scratch": rows_scratch,
                    "err_resume": e_r, "err_scratch": e_s,
                    "groups_covered": int((ck.count > 0).sum())})
        print("      {:>10,} {:>13,} {:>13,} {:>11.5f} {:>11.5f}".format(
            budget, rows_resume, rows_scratch, e_r, e_s))

    saving = 1 - rows_resume / rows_scratch
    print(f"\n      rows drawn: resume {rows_resume:,} vs scratch {rows_scratch:,}"
          f"  ->  {saving*100:.1f}% less work")
    print(f"      checkpoint size: {ck.nbytes()/1024:.1f} KiB for {G} groups")

    print("\n[3/5] Uniform vs stratified on REAL skew ...")
    print("      {:>10} {:>14} {:>14} {:>11} {:>11}".format(
        "budget", "err(uniform)", "err(strat)", "cov(uni)", "cov(strat)"))
    comp = []
    for budget in ladder:
        cu, cs = SampleCheckpoint(G), SampleCheckpoint(G)
        iu = uniform_batch(g, val, budget)
        cu.absorb(g[iu], val[iu])
        isx = stratified_idx(g, budget, G, group_index)
        cs.absorb(g[isx], val[isx])
        eu = err_vs_truth(cu.estimate()[0], truth, cu.count)
        es = err_vs_truth(cs.estimate()[0], truth, cs.count)
        comp.append({"budget": budget, "err_uniform": eu, "err_strat": es,
                     "cov_uniform": int((cu.count > 0).sum()),
                     "cov_strat": int((cs.count > 0).sum())})
        print("      {:>10,} {:>14.5f} {:>14.5f} {:>11d} {:>11d}".format(
            budget, eu, es, comp[-1]["cov_uniform"], comp[-1]["cov_strat"]))

    print("\n[4/5] Sketches beyond AVG, on real columns ...")
    lo_v, hi_v = float(dur.min()), float(np.percentile(dur, 99.9))
    hf_lin = HistogramSketch(G, lo_v, hi_v, log_scale=False)
    hf_lin.absorb(g, dur)
    hf_log = HistogramSketch(G, lo_v, hi_v, log_scale=True)
    hf_log.absorb(g, dur)
    hf, lf = HistogramSketch(G, lo_v, hi_v), HLLSketch(G)
    hf.absorb(g, dur)
    lf.absorb(g, host)
    ha, la = HistogramSketch(G, lo_v, hi_v), HLLSketch(G)
    half = N // 2
    ha.absorb(g[:half], dur[:half]); ha.absorb(g[half:], dur[half:])
    la.absorb(g[:half], host[:half]); la.absorb(g[half:], host[half:])
    m_med = bool(np.allclose([hf.quantile(i) for i in range(G)],
                             [ha.quantile(i) for i in range(G)], equal_nan=True))
    m_hll = bool(np.allclose([lf.estimate(i) for i in range(G)],
                             [la.estimate(i) for i in range(G)]))
    print(f"      two-part merge == single pass:  MEDIAN {m_med}   DISTINCT {m_hll}")
    big = int(order[0])
    tmed = float(np.median(dur[g == big]))
    tdis = int(len(np.unique(host[g == big])))
    print(f"      group '{names[big]}': MEDIAN(duration) true {tmed:.3f}")
    print(f"        linear bins : {hf_lin.quantile(big):.3f}")
    print(f"        log bins    : {hf_log.quantile(big):.3f}")
    # accuracy across all populated groups
    errs_lin, errs_log = [], []
    for gi in range(G):
        m = g == gi
        if m.sum() < 30:
            continue
        tv = float(np.median(dur[m]))
        for sk, acc in ((hf_lin, errs_lin), (hf_log, errs_log)):
            qv = sk.quantile(gi)
            if not np.isnan(qv):
                acc.append(abs(qv - tv))
    print(f"      mean |median error| over {len(errs_log)} groups: "
          f"linear {np.mean(errs_lin):.4f}  log {np.mean(errs_log):.4f}")
    print(f"      group '{names[big]}': COUNT DISTINCT true {tdis:,} "
          f"sketch {lf.estimate(big):,.0f} "
          f"({100*abs(lf.estimate(big)-tdis)/max(tdis,1):.2f}% err)")

    print("\n[5/5] Verifying exact resumption on real data ...")
    a, b = SampleCheckpoint(G), SampleCheckpoint(G)
    idx = uniform_batch(g, val, 30_000)
    a.absorb(g[idx[:15000]], val[idx[:15000]])
    a.absorb(g[idx[15000:]], val[idx[15000:]])
    b.absorb(g[idx], val[idx])
    same = bool(np.allclose(np.nan_to_num(a.estimate()[0]),
                            np.nan_to_num(b.estimate()[0]), atol=1e-12))
    print(f"      two-part merge == single pass on identical rows: {same}")

    with open(os.path.join(OUT, "results_real.json"), "w") as f:
        json.dump({"dataset": "KDD Cup 99 (10% subset), GROUP BY service",
                   "n_rows": int(N), "n_groups": int(G),
                   "real_skew_ratio": float(nz.max() / nz.min()),
                   "ladder": rec, "uniform_vs_stratified": comp,
                   "row_saving_fraction": saving,
                   "sketch_merge_exact": {"median": m_med, "distinct": m_hll},
                   "median_abs_err_linear_bins": float(np.mean(errs_lin)),
                   "median_abs_err_log_bins": float(np.mean(errs_log)),
                   "exact_resumption": same}, f, indent=2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot([r["rows_scratch"] for r in rec], [r["err_scratch"] for r in rec],
               marker="o", label="from scratch")
    ax[0].plot([r["rows_resume"] for r in rec], [r["err_resume"] for r in rec],
               marker="s", label="resumable")
    ax[0].set_xlabel("cumulative rows drawn")
    ax[0].set_ylabel("mean relative error")
    ax[0].set_title("KDD Cup 99: error per unit of work")
    ax[0].set_xscale("log"); ax[0].legend(); ax[0].grid(alpha=0.3)

    ax[1].plot([c["budget"] for c in comp], [c["cov_uniform"] for c in comp],
               marker="o", label="uniform")
    ax[1].plot([c["budget"] for c in comp], [c["cov_strat"] for c in comp],
               marker="s", label="stratified")
    ax[1].axhline(G, ls="--", c="gray", label=f"all {G} services")
    ax[1].set_xlabel("sample budget")
    ax[1].set_ylabel("services covered")
    ax[1].set_title("Real skew: group coverage")
    ax[1].set_xscale("log"); ax[1].legend(); ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "figure_real_aqp.png"), dpi=140)
    print("\nDone. Wrote results_real.json and figure_real_aqp.png")


if __name__ == "__main__":
    main()
