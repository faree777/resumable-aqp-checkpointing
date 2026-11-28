"""Bridge between a project's demo_core and whatever is driving it.

Each project ships a `demo_core` module that declares CONTROLS and ACTIONS and
implements `call(action, values) -> (markdown, figure_or_None)`. That one
description drives both front ends:

  * the browser build, where Pyodide calls `dispatch()` and gets JSON back
  * a server build, where app.py builds the same controls as Gradio widgets

So the experiment is written once and the UI is generated, rather than kept in
step by hand.
"""

import base64
import io
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fig_png(fig, dpi=120):
    """PNG bytes for a matplotlib figure, base64 for handing to the page."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight",
                facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def defaults(core):
    return {c["id"]: c.get("value") for c in core.CONTROLS}


def spec(core):
    """The whole UI description, as JSON for the page."""
    return json.dumps({
        "title": getattr(core, "TITLE", ""),
        "intro": getattr(core, "INTRO", ""),
        "controls": core.CONTROLS,
        "actions": core.ACTIONS,
        "note": getattr(core, "NOTE", ""),
        "explain": getattr(core, "EXPLAIN", ""),
    })


def dispatch(core, action, values_json):
    """Run one action. Never raises: the page gets the traceback as text."""
    try:
        values = json.loads(values_json) if values_json else {}
        merged = defaults(core)
        merged.update(values)
        # sliders arrive as floats; hand ints to anything declared as a step-1
        for c in core.CONTROLS:
            if c.get("type") == "slider" and float(c.get("step", 1)) == 1.0:
                try:
                    merged[c["id"]] = int(round(float(merged[c["id"]])))
                except (TypeError, ValueError):
                    pass
        md, fig = core.call(action, merged)
        return json.dumps({
            "ok": True,
            "md": md or "",
            "png": fig_png(fig) if fig is not None else None,
        })
    except Exception:
        import traceback
        return json.dumps({"ok": False, "error": traceback.format_exc()})


def label_points(ax, xs, ys, labels, fontsize=8, color=None):
    """Annotate scatter points without letting the labels collide or escape.

    Each label is tried at a series of offsets and kept at the first one that
    is both inside the axes and clear of every label already placed. Points
    that coincide (two strategies that spent the same budget, say) therefore
    end up on opposite sides instead of printed on top of each other.
    """
    fig = ax.figure
    ax.margins(0.14)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    candidates = [(8, 5), (8, -12), (-8, 5), (-8, -12), (0, 12), (0, -16),
                  (16, 0), (-16, 0), (14, 12), (-14, -16)]
    placed = []
    for x, y, text in zip(xs, ys, labels):
        kept = None
        for dx, dy in candidates:
            ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
            ann = ax.annotate(text, (x, y), textcoords="offset points",
                              xytext=(dx, dy), fontsize=fontsize, ha=ha,
                              color=color)
            fig.canvas.draw()
            try:
                bb = ann.get_window_extent(renderer=renderer)
            except Exception:
                kept = ann
                break
            axbb = ax.get_window_extent()
            inside = (axbb.x0 <= bb.x0 and bb.x1 <= axbb.x1
                      and axbb.y0 <= bb.y0 and bb.y1 <= axbb.y1)
            if inside and not any(bb.overlaps(p) for p in placed):
                placed.append(bb.expanded(1.06, 1.25))
                kept = ann
                break
            ann.remove()
        if kept is None:
            # nothing fitted: keep it readable rather than dropping it
            kept = ax.annotate(text, (x, y), textcoords="offset points",
                               xytext=(8, 5), fontsize=fontsize, ha="left",
                               color=color)
            fig.canvas.draw()
            try:
                placed.append(kept.get_window_extent(renderer=renderer))
            except Exception:
                pass
    return placed
