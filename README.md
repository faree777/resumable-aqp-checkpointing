# Reuse That Is Wrong Rather Than Stale

*Checkpointed sample state, and the price of correct dependency tracking.*

Notebook state-reuse systems skip recomputation by tracking which cells depend on
which. A tracker that **under**-approximates those dependencies returns stale
values with no error raised. This measures how often that is actually wrong, first
in simulation and then on real executed Python.

![Architecture diagram](architecture.png)

## The question

Most work on reuse asks how much a conservative invalidation policy wastes. Being
too conservative is, at worst, slow. The dangerous direction is the other one. A
tracker that misses an edge is too permissive, and then reuse is not stale, it is
**wrong**: the session restores, every cell shows a cached value, nothing errors,
and the numbers are silently incorrect.

Notebooks are full of edges a name-based tracker can miss: in-place mutation,
module-level state, a file read, an internal library cache.

## What it found

**In simulation, a modest miss rate corrupts a lot of sessions.**

| probability a cell has a missed dependency | sessions silently wrong | worst session |
|---|---|---|
| 0.00 | 0.0% | 0 cells |
| 0.02 | 7.0% | 7 cells |
| **0.05** | **19.3%** | **16 cells** |
| 0.10 | 29.7% | 18 cells |
| 0.20 | 50.7% | 12 cells |

At a 5% miss rate, one session in five returns at least one silently wrong value.
A single missed edge corrupts a mean of 0.17 cells and a maximum of six, so the
damage is usually small and occasionally severe.

**That miss rate is an assumption, so the second arm removes it.** Running actual
Python cells with a real AST read/write analysis, **9 of 10** watched values come
back silently wrong, and the causes are five nameable blind spots of name-based
analysis: aliasing, item assignment, attribute assignment, mutating method calls,
and `globals()` indirection.

**Repairing what is statically repairable is possible, and it costs.** Handling
the three tractable patterns takes corruption from 9 of 10 down to **4 of 10**,
and raises recomputation from **28% to 72%** of cells. Aliasing and `globals()`
defeat every static strategy for structural reasons, not for want of effort: the
information a sound analysis would need is not in the source text.

So correct reuse is not free and is not fully achievable statically. The useful
output is the map of which patterns are fixable and at what recomputation price.

![Silent corruption under real execution](figure_realexec.png)

## The approximate-query arm

The companion strand treats the sample itself as checkpointable state: a query's
sampling progress is saved, and a later query resumes from it rather than
restarting. On a 2M-row generated table and on KDD Cup 99 (494,021 rows, 66
service groups), resumption saves **49.2%** of rows drawn against a restart.

The honest framing is that "resume rather than restart" is standard practice in
online aggregation, so that saving is a property of incremental sampling and not
of this design. What the project adds is the **associativity condition**: a
precise statement of which aggregates can be resumed exactly and which cannot.
`SUM`, `COUNT` and `MEAN` merge exactly. `MEDIAN` and `COUNT DISTINCT` do not:
the histogram is bin-limited at 2.89% error and HyperLogLog is probabilistic at
0.03% here, with variance that grows for small groups.

## Scope

| | |
|---|---|
| **real-execution arm** | 5 hand-built sessions, 25 cells, real `exec` and real AST analysis |
| **simulation arm** | random dependency DAGs, 40 cells, 300 sessions per rate |
| **AQP arm** | 2M-row generated table, plus KDD Cup 99 (494,021 rows, 66 service groups) |
| **shows** | silent corruption is real, with concrete wrong values, and which patterns are statically fixable at what cost |
| **does not show** | behaviour in a real Jupyter kernel, or on notebooks from the wild |

## Running it

```bash
pip install numpy matplotlib
python experiment_realexec.py    # real execution, real AST analysis (start here)
python experiment_silent.py      # how often reuse is wrong rather than stale
python experiment.py             # resumable AQP checkpoint
python experiment_joins.py       # does the checkpoint survive joins
python experiment_real.py        # real-data arm
python experiment_reuse.py       # value-aware reuse
```

| script | runtime | outputs |
|---|---|---|
| `experiment_realexec.py` | **<10 s** | `results_realexec.json`, `figure_realexec.png` |
| `experiment_silent.py` | ~1 min | `results_silent.json`, `figure_silent.png` |
| `experiment.py` | ~30 s | `results.json`, `figure_aqp.png` |
| `experiment_joins.py` | ~2 min | `results_joins.json`, `figure_joins.png` |
| `experiment_real.py` | ~2 min | `results_real.json`, `figure_real_aqp.png` |
| `experiment_reuse.py` | ~1 min | `results_reuse.json`, `figure_reuse.png` |

CPU only. `experiment_realexec.py` needs only the standard library plus numpy and
gives the headline result in ten seconds.

## Full write-up

The complete report, with the five blind spots worked through in code, the
repair-cost analysis and the associativity condition, is in
**[report.pdf](report.pdf)**. The architecture diagram is also available as
[architecture.pdf](architecture.pdf). The report’s closing section states the limitations of every result in full.
