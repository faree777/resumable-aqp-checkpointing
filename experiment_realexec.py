"""
Silent corruption from REAL dependency analysis, on REAL executed code
======================================================================

`experiment_silent.py` answers "if a tracker misses p_hidden of its edges, how
often is reused state wrong?" -- but it never executes anything. It builds a
random DAG and flips a coin per edge. The miss rate is an assumption, and the
"corruption" is a graph property, not a wrong value.

That is the weakest thing about the project, and it is the first thing a systems
person would push on: *where does p_hidden come from, and is anything actually
wrong?*

This script removes the assumption. It runs real Python cells in a real
namespace, derives dependencies with a real AST analysis of the kind
state-reuse systems actually implement, and measures corruption by comparing
reused state against a full from-scratch re-execution. Every corrupted value is
a concrete wrong number, printed next to the right one.

The missed dependencies are not sampled. They are the **documented blind spots
of read/write name analysis**:

  A  aliasing + in-place write   b = a; b[0] = 9      -> writes a AND b, seen as a read of b
  B  container item assignment   cfg["k"] = v         -> writes cfg, seen as a read
  C  attribute assignment        obj.field = v        -> writes obj, seen as a read
  D  mutating method call        lst.append(x)        -> writes lst, seen as a read
  E  globals() indirection       globals()["z"] = 1   -> writes z, seen as nothing

Each is legal Python that appears constantly in real notebooks. In every case a
Name-based tracker records a READ where there is a WRITE, so a downstream cell
is never invalidated and silently keeps a stale value.

The script then tests the fix: a mutation-aware tracker that treats subscript
stores, attribute stores and method calls on names as writes. That turns the
under-approximation into an over-approximation -- correct, but at a cost in
recomputation, which is measured too.

Runtime <10 seconds. No dependencies beyond the standard library and numpy.
"""

import ast
import copy
import json
import os
import types

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# Sessions: real code. Each one hides a WRITE behind a pattern the naive
# tracker reads as a load. `edit` is the cell a user changes afterwards.
# --------------------------------------------------------------------------
SESSIONS = [
    {
        "name": "A: aliasing + in-place write",
        "cells": [
            "import numpy as np",
            "base = np.arange(6, dtype=float)",
            "view = base",
            "view[2] = 99.0",
            "total = float(base.sum())",
            "report = f'total={total:.1f}'",
        ],
        "edit": (3, "view[2] = 5.0"),
        "watch": ["total", "report"],
    },
    {
        "name": "B: container item assignment",
        "cells": [
            "cfg = {'scale': 1.0, 'offset': 0.0}",
            "data = [1.0, 2.0, 3.0]",
            "cfg['scale'] = 3.0",
            "scaled = [x * cfg['scale'] + cfg['offset'] for x in data]",
            "peak = max(scaled)",
        ],
        "edit": (2, "cfg['scale'] = 10.0"),
        "watch": ["scaled", "peak"],
    },
    {
        "name": "C: attribute assignment",
        "cells": [
            "class Model:\n    def __init__(self):\n        self.lr = 0.1",
            "model = Model()",
            "model.lr = 0.5",
            "schedule = [model.lr * (0.9 ** k) for k in range(4)]",
            "final_lr = schedule[-1]",
        ],
        "edit": (2, "model.lr = 0.01"),
        "watch": ["schedule", "final_lr"],
    },
    {
        "name": "D: mutating method call",
        "cells": [
            "log = []",
            "log.append(10)",
            "log.append(20)",
            "n_entries = len(log)",
            "mean_entry = sum(log) / len(log)",
        ],
        "edit": (2, "log.append(200)"),
        "watch": ["n_entries", "mean_entry"],
    },
    {
        "name": "E: globals() indirection",
        "cells": [
            "seed_value = 1",
            "globals()['threshold'] = 0.25",
            "flags = [v > threshold for v in [0.1, 0.3, 0.9]]",
            "n_flagged = sum(flags)",
        ],
        "edit": (1, "globals()['threshold'] = 0.95"),
        "watch": ["flags", "n_flagged"],
    },
]


# --------------------------------------------------------------------------
# Trackers
# --------------------------------------------------------------------------
def analyse_naive(src):
    """Name-based read/write analysis: what a straightforward tracker does.

    A Name node's ctx tells us load vs store. The blind spot is that in
    `b[0] = 1`, `obj.f = 1` and `lst.append(x)` the Name carries a LOAD ctx --
    the store belongs to the Subscript/Attribute/Call wrapping it -- so each
    reads as a pure read of an object that is in fact being mutated.
    """
    tree = ast.parse(src)
    reads, writes = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                writes.add(node.id)
            else:
                reads.add(node.id)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name):
            writes.add(node.target.id)
            reads.add(node.target.id)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            writes.add(node.name)
    return reads, writes


MUTATORS = {"append", "extend", "insert", "pop", "remove", "clear", "update",
            "add", "discard", "sort", "reverse", "setdefault", "popitem",
            "fill", "resize", "put", "itemset"}


def _root_name(node):
    while isinstance(node, (ast.Subscript, ast.Attribute)):
        node = node.value
    return node.id if isinstance(node, ast.Name) else None


def analyse_mutation_aware(src):
    """The fix: treat subscript/attribute stores and mutating methods as writes."""
    reads, writes = analyse_naive(src)
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, (ast.Subscript, ast.Attribute)):
                    r = _root_name(t)
                    if r:
                        writes.add(r)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in MUTATORS:
                r = _root_name(node.func.value)
                if r:
                    writes.add(r)
    return reads, writes


def is_definition_cell(src):
    """True if the cell only imports or defines functions/classes."""
    try:
        body = ast.parse(src).body
    except SyntaxError:
        return False
    return bool(body) and all(
        isinstance(n, (ast.Import, ast.ImportFrom,
                       ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for n in body)


def mutating_writes(src):
    """Names this cell mutates without rebinding (the mutation-aware extras)."""
    return analyse_mutation_aware(src)[1] - analyse_naive(src)[1]


def replay_from_definition(cells, recompute):
    """Extend a recompute set so mutating cells are replayed from scratch.

    A cell like `log.append(200)` is NOT idempotent: re-running it on a reused
    `log` that already holds the earlier appends gives three entries where a
    clean run gives two. Detecting the dependency is not enough -- the recovery
    strategy is wrong. To re-execute a mutating cell correctly you must also
    re-run the cell that last BOUND the object, so the mutation applies to a
    freshly built value.
    """
    naive_writes = [analyse_naive(c)[1] for c in cells]
    out = set(recompute)
    changed = True
    while changed:
        changed = False
        for j in sorted(out):
            for name in mutating_writes(cells[j]):
                for i in range(j - 1, -1, -1):
                    if name in naive_writes[i]:
                        if i not in out:
                            out.add(i)
                            changed = True
                        break
    return sorted(out)


def build_edges(cells, analyse):
    """cell j depends on cell i if j reads a name whose most recent writer is i."""
    infos = [analyse(c) for c in cells]
    last_writer, edges = {}, {j: set() for j in range(len(cells))}
    for j, (reads, writes) in enumerate(infos):
        for r in reads:
            if r in last_writer:
                edges[j].add(last_writer[r])
        for w in writes:
            last_writer[w] = j
    return edges


def downstream(edges, start, n):
    """Cells that must be recomputed if `start` changes (forward reachability)."""
    rev = {i: set() for i in range(n)}
    for j, deps in edges.items():
        for i in deps:
            rev[i].add(j)
    seen, stack = set(), [start]
    while stack:
        cur = stack.pop()
        for nxt in rev[cur]:
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


# --------------------------------------------------------------------------
# Execution
# --------------------------------------------------------------------------
def run(cells, indices, ns):
    for i in indices:
        exec(compile(cells[i], f"<cell {i}>", "exec"), ns)
    return ns


def snapshot(ns):
    """Deep-copy the user-visible namespace, skipping modules and classes.

    The copy uses ONE shared memo across all variables. Copying each value
    independently would give `base` and `view` separate arrays and silently
    destroy the aliasing that session A exists to test -- a checkpoint that
    does not preserve object identity is not a checkpoint of that namespace.
    (An earlier version of this script had exactly that bug: it reported
    total = 112.0, a value no correct reuse can produce.)
    """
    keep = {k: v for k, v in ns.items()
            if not k.startswith("__")
            and not isinstance(v, types.ModuleType)
            and not isinstance(v, type)}
    memo = {}
    out = {}
    for k, v in keep.items():
        try:
            out[k] = copy.deepcopy(v, memo)
        except Exception:
            out[k] = v
    return out


def same(a, b):
    try:
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b))
        return bool(a == b)
    except Exception:
        return repr(a) == repr(b)


def evaluate_session(sess, analyse, replay=False):
    """Returns (corrupted_watch_vars, n_recomputed, detail)."""
    cells = list(sess["cells"])
    e_idx, e_src = sess["edit"]

    # 1. original full run, then checkpoint
    ns0 = run(cells, range(len(cells)), {})
    checkpoint = snapshot(ns0)

    # 2. the user edits a cell
    edited = list(cells)
    edited[e_idx] = e_src

    # 3. ground truth: re-run everything from scratch
    truth = snapshot(run(edited, range(len(edited)), {}))

    # 4. reuse: recompute only the edited cell + what the tracker thinks depends
    edges = build_edges(edited, analyse)
    recompute = sorted({e_idx} | downstream(edges, e_idx, len(edited)))
    if replay:
        recompute = replay_from_definition(edited, recompute)
        # replaying a definition invalidates its own downstream too
        extra = set()
        for j in recompute:
            extra |= downstream(edges, j, len(edited))
        recompute = sorted(set(recompute) | extra)
    ns_reuse = dict(checkpoint)
    ns_reuse.setdefault("__builtins__", __builtins__)
    # Definition cells (imports, def, class) are not data state: the checkpoint
    # deliberately skips modules and classes, and real state-reuse systems
    # re-execute definitions rather than serialising them. So always replay
    # them -- otherwise replaying `model = Model()` fails with NameError
    # because `Model` was never checkpointed.
    recompute = sorted(set(recompute) | {
        i for i, src in enumerate(edited) if is_definition_cell(src)})
    run(edited, recompute, ns_reuse)
    reuse = snapshot(ns_reuse)

    bad = []
    for v in sess["watch"]:
        if v in truth and (v not in reuse or not same(reuse[v], truth[v])):
            bad.append((v, reuse.get(v, "<missing>"), truth[v]))
    return bad, len(recompute), recompute


def main():
    print("=" * 78)
    print("Silent corruption from REAL dependency analysis on REAL execution")
    print("=" * 78)
    print("\nNo simulated miss rate. Real cells, real AST analysis, real values.")

    results = {}
    for label, analyse, replay in (
            ("1. naive (name-based)", analyse_naive, False),
            ("2. mutation-aware", analyse_mutation_aware, False),
            ("3. mutation-aware + replay-from-definition",
             analyse_mutation_aware, True)):
        print("\n" + "-" * 78)
        print(f"[strategy] {label}")
        print("-" * 78)
        tot_bad, tot_recomp, tot_cells, per = 0, 0, 0, []
        for sess in SESSIONS:
            bad, n_recomp, which = evaluate_session(sess, analyse, replay)
            tot_bad += len(bad)
            tot_recomp += n_recomp
            tot_cells += len(sess["cells"])
            per.append({"session": sess["name"], "corrupted": len(bad),
                        "recomputed": n_recomp, "n_cells": len(sess["cells"]),
                        "detail": [(v, repr(g), repr(t)) for v, g, t in bad]})
            status = "OK" if not bad else f"{len(bad)} WRONG"
            print(f"\n  {sess['name']}")
            print(f"    recomputed {n_recomp}/{len(sess['cells'])} cells "
                  f"{which}  ->  {status}")
            for v, got, want in bad:
                print(f"      {v}: reused = {got!r}   truth = {want!r}")
        n_watch = sum(len(s["watch"]) for s in SESSIONS)
        print(f"\n  TOTAL: {tot_bad}/{n_watch} watched variables silently wrong "
              f"across {len(SESSIONS)} sessions")
        print(f"  recomputation cost: {tot_recomp}/{tot_cells} cells "
              f"({tot_recomp / tot_cells:.0%})")
        results[label] = {"corrupted": tot_bad, "watched": n_watch,
                          "recomputed": tot_recomp, "cells": tot_cells,
                          "per_session": per}

    print("\n" + "=" * 78)
    print("What this establishes")
    print("=" * 78)
    labels = list(results)
    print("  {:<44} {:>9} {:>14}".format("strategy", "wrong", "recomputed"))
    for lab in labels:
        r = results[lab]
        print("  {:<44} {:>5}/{:<3} {:>9}/{:<4}".format(
            lab, r["corrupted"], r["watched"], r["recomputed"], r["cells"]))

    print("\n  Per pattern (values still wrong under each strategy):")
    print("  {:<34} {:>8} {:>8} {:>8}".format("pattern", "naive", "+mut", "+replay"))
    for k, sess in enumerate(SESSIONS):
        cells = [results[lab]["per_session"][k]["corrupted"] for lab in labels]
        print("  {:<34} {:>8} {:>8} {:>8}".format(
            sess["name"][:34], *cells))

    first, last = results[labels[0]], results[labels[-1]]
    print("")
    print("  Static analysis fixes the patterns whose write is SYNTACTICALLY")
    print("  visible -- item assignment and attribute assignment -- and the")
    print("  replay rule additionally fixes non-idempotent mutating cells.")
    print("")
    print("  Two patterns survive every static strategy:")
    print("    * ALIASING (`view = base; view[2] = ...`). The write is to one")
    print("      name and the read is of another. No name-based analysis can")
    print("      connect them; this needs runtime object identity.")
    print("    * globals()/exec INDIRECTION. The written name never appears as")
    print("      a Name node at all, so it is invisible by construction.")
    print("")
    print(f"  Net: {first['corrupted']}/{first['watched']} wrong -> "
          f"{last['corrupted']}/{last['watched']} wrong, at a cost of "
          f"{first['recomputed']}/{first['cells']} -> "
          f"{last['recomputed']}/{last['cells']} cells recomputed.")
    print("")
    print("  This replaces the simulation's assumed p_hidden with five named,")
    print("  reproducible patterns and a measured cost for each repair. The")
    print("  residual is not a tuning problem -- it is the boundary where")
    print("  static dependency analysis stops working.")

    # ---- figure: correctness bought with recomputation ---------------------
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    short = ["naive", "mutation-aware", "+replay"]

    wrong = [results[l]["corrupted"] for l in labels]
    cost = [100.0 * results[l]["recomputed"] / results[l]["cells"] for l in labels]
    xs = np.arange(len(labels))

    a0 = ax[0]
    b1 = a0.bar(xs - 0.2, wrong, 0.4, label="values silently wrong",
                color="crimson")
    a0.set_ylabel("values silently wrong (of 10)", color="crimson")
    a0.set_ylim(0, 10)
    a0.set_xticks(xs)
    a0.set_xticklabels(short)
    a0.bar_label(b1, fontsize=8)
    a0r = a0.twinx()
    b2 = a0r.bar(xs + 0.2, cost, 0.4, label="% cells recomputed",
                 color="tab:blue")
    a0r.set_ylabel("% of cells recomputed", color="tab:blue")
    a0r.set_ylim(0, 100)
    a0r.bar_label(b2, fmt="%.0f%%", fontsize=8)
    a0.set_title("Correctness is bought with recomputation")

    a1 = ax[1]
    pats = [s["name"].split(":")[0] for s in SESSIONS]
    w = 0.26
    for k, (lab, sh) in enumerate(zip(labels, short)):
        vals = [results[lab]["per_session"][i]["corrupted"]
                for i in range(len(SESSIONS))]
        a1.bar(np.arange(len(pats)) + (k - 1) * w, vals, w, label=sh)
    a1.set_xticks(np.arange(len(pats)))
    a1.set_xticklabels(pats)
    a1.set_ylabel("values wrong")
    a1.set_title("A (aliasing) and E (globals) survive every static fix")
    a1.legend(fontsize=8)

    fig.suptitle("Silent corruption under real dependency analysis", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "figure_realexec.png"), dpi=130)

    with open(os.path.join(OUT, "results_realexec.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("\nDone. Wrote results_realexec.json and figure_realexec.png")


if __name__ == "__main__":
    main()
