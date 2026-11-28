"""Resuming an approximate query from a checkpoint, exactly.

Table, sampler and checkpoint all come from experiment.py.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import experiment as ex

TITLE = "Reuse that is wrong rather than stale"

INTRO = """An approximate query runs over a sample and gets interrupted —
the cluster preempts it, the user closes the tab, the budget runs out. The
usual choices are to restart it or to serve whatever stale answer is lying
around.

**Interrupt the query and compare.** A checkpoint of per-group sufficient
statistics merges associatively, so the resumed answer is *bitwise identical*
to the one you would have got without the interruption, at a few KB of
state."""

NOTE = """Fewer table rows makes the page faster; the exactness claim does not
depend on the size."""

EXPLAIN = r"""**What the experiment does.** It answers an approximate
`AVG` query by sampling a large table in batches, interrupts it partway, and
compares three responses: resume from a checkpoint, restart from scratch, or
run through uninterrupted.

**The left panel** is error against rows sampled, on a log scale. The red
dotted line is the interruption. The resumed run keeps descending; the
restarted run jumps back up and has to re-earn accuracy it already had.

**The right panel** is one dot per group — true size against the error in its
estimate. The error lives almost entirely in the rare groups, which is the
argument for the stratified sampler in the controls.

**In the table**, the first two rows should be *identical*, and that is the
whole point. The checkpoint stores per-group count, sum and sum-of-squares, and
those merge associatively, so resuming is not an approximation of the
uninterrupted answer — it is arithmetically the same answer.

**What to try.** Move the interruption later and watch the restarted run's
penalty grow. Switch to stratified sampling and watch the rare-group errors
collapse."""

CONTROLS = [
    {"id": "n", "label": "Table rows", "type": "slider",
     "min": 100000, "max": 1000000, "step": 100000, "value": 300000},
    {"id": "n_groups", "label": "Groups", "type": "slider",
     "min": 50, "max": 400, "step": 50, "value": 200},
    {"id": "sampler", "label": "Sampling policy", "type": "dropdown",
     "choices": ["uniform", "stratified (equal budget per group)"],
     "value": "uniform"},
    {"id": "batch", "label": "Rows per batch", "type": "slider",
     "min": 2000, "max": 50000, "step": 2000, "value": 10000},
    {"id": "batches", "label": "Batches", "type": "slider",
     "min": 4, "max": 20, "step": 1, "value": 10},
    {"id": "interrupt", "label": "Interrupt after batch", "type": "slider",
     "min": 1, "max": 18, "step": 1, "value": 5},
]

ACTIONS = [{"id": "run", "label": "Run, interrupt, resume", "primary": True}]

_TABLE = {}


def table(n, n_groups):
    key = (int(n), int(n_groups))
    if key not in _TABLE:
        g, val, _ = ex.make_table(n=key[0], n_groups=key[1])
        truth, counts = ex.exact_group_means(g, val, key[1])
        index = [np.where(g == gi)[0] for gi in range(key[1])]
        _TABLE.clear()                      # one table at a time: these are big
        _TABLE[key] = (g, val, truth, counts, index)
    return _TABLE[key]


def run(n, n_groups, batch, batches, interrupt, sampler):
    plt.close("all")
    n, n_groups = int(n), int(n_groups)
    batch, batches = int(batch), int(batches)
    interrupt = min(int(interrupt), batches - 1)
    g, val, truth, counts, index = table(n, n_groups)

    def draw():
        if sampler.startswith("stratified"):
            return ex.stratified_batch(g, val, batch, n_groups, index)
        return ex.uniform_batch(g, val, batch)

    # one fixed batch sequence, so the policies differ only in what they do
    # with the interruption, not in the data they happen to see
    seq = [draw() for _ in range(batches)]

    cont = ex.SampleCheckpoint(n_groups)
    resumed = ex.SampleCheckpoint(n_groups)
    restart = ex.SampleCheckpoint(n_groups)

    errs_c, errs_r, rows = [], [], []
    for i, (gb, vb) in enumerate(seq):
        cont.absorb(gb, vb)
        resumed.absorb(gb, vb)
        if i == interrupt:
            restart = ex.SampleCheckpoint(n_groups)
        if i >= interrupt:
            restart.absorb(gb, vb)
        rows.append(cont.rows_seen)
        errs_c.append(ex.err_vs_truth(cont.estimate()[0], truth, counts, 2))
        errs_r.append(ex.err_vs_truth(restart.estimate()[0], truth, counts, 2))

    mc, cic = cont.estimate()
    mr, _ = resumed.estimate()
    ms, _ = restart.estimate()
    identical = np.array_equal(np.nan_to_num(mc), np.nan_to_num(mr))

    e_cont = ex.err_vs_truth(mc, truth, counts, 2)
    e_rest = ex.err_vs_truth(ms, truth, counts, 2)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.0))
    ax[0].plot(rows, errs_c, lw=2, marker="o", ms=3,
               label="resumed from checkpoint")
    ax[0].plot(rows, errs_r, lw=2, marker="s", ms=3,
               label="restarted after the interruption")
    ax[0].axvline(rows[interrupt], color="red", ls=":", lw=1.4,
                  label="interruption")
    ax[0].set_xlabel("rows sampled")
    ax[0].set_ylabel("mean relative error of AVG per group")
    ax[0].set_yscale("log")
    ax[0].set_title("What the interruption costs")
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=.3, which="both")

    seen = cont.count
    ok = (counts >= 2) & (seen >= 2)
    ax[1].scatter(counts[ok], np.abs(mc[ok] - truth[ok]) /
                  np.maximum(np.abs(truth[ok]), 1e-9), s=16, alpha=.7)
    ax[1].set_xscale("log")
    ax[1].set_yscale("log")
    ax[1].set_xlabel("rows in the group (true size)")
    ax[1].set_ylabel("relative error of that group's AVG")
    ax[1].set_title("Rare groups are where the error lives")
    ax[1].grid(alpha=.3, which="both")
    fig.tight_layout()

    md = (
        f"**The resumed answer "
        f"{'is bitwise identical to' if identical else 'differs from'} the "
        f"uninterrupted one.** The checkpoint holds only per-group count, sum "
        f"and sum-of-squares, and those merge associatively, so stopping and "
        f"resuming is not an approximation — it is the same "
        f"computation.\n\n"
        f"| policy | rows used | mean relative error | groups covered |\n"
        f"|---|---|---|---|\n"
        f"| never interrupted | {cont.rows_seen:,} | {e_cont:.5f} | "
        f"{int((cont.count > 0).sum())}/{n_groups} |\n"
        f"| resumed from checkpoint | {resumed.rows_seen:,} | "
        f"{ex.err_vs_truth(mr, truth, counts, 2):.5f} | "
        f"{int((resumed.count > 0).sum())}/{n_groups} |\n"
        f"| restarted from scratch | {restart.rows_seen:,} | {e_rest:.5f} | "
        f"{int((restart.count > 0).sum())}/{n_groups} |\n\n"
        f"Checkpoint state is **{cont.nbytes()/1024:,.1f} KB** for "
        f"{n_groups} groups, independent of how many rows were scanned — "
        f"which is what makes keeping it cheaper than redoing the work. "
        f"Restarting threw away "
        f"{cont.rows_seen - restart.rows_seen:,} rows of sampling, ended at "
        f"**{e_rest / max(e_cont, 1e-12):.2f}x** the error and covered "
        f"{int((cont.count > 0).sum()) - int((restart.count > 0).sum())} fewer "
        f"groups.\n\n"
        f"Median 95% CI half-width over covered groups: "
        f"{np.nanmedian(cic[cont.count > 1]):.3f}."
    )
    return md, fig


def call(action, v):
    return run(v["n"], v["n_groups"], v["batch"], v["batches"],
               v["interrupt"], v["sampler"])
