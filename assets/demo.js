/* Runs a project's experiment in the visitor's browser.
 *
 * Pyodide ships numpy, scipy, scikit-learn, pandas and matplotlib in its own
 * bundle, so nothing is resolved from PyPI at run time and the page keeps
 * working whatever happens to a package index. The Python it executes is the
 * project's own experiment file, fetched unmodified from this folder.
 */
(function () {
  "use strict";

  const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v0.28.0/full/";

  function el(tag, cls, html) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (html !== undefined) n.innerHTML = html;
    return n;
  }

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  /* A small markdown renderer: enough for what the experiments emit --
     headings, tables, bold/italic/code, lists, paragraphs. */
  function md2html(src) {
    const lines = String(src).replace(/\r\n/g, "\n").split("\n");
    const out = [];
    let i = 0;

    const inline = (t) =>
      esc(t)
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/(^|[^*])\*([^*\n]+)\*/g, "$1<em>$2</em>")
        .replace(/\\([\\`*_{}\[\]()#+\-.!|])/g, "$1");

    while (i < lines.length) {
      const line = lines[i];

      if (/^\s*$/.test(line)) { i++; continue; }

      if (/^#{1,6}\s/.test(line)) {
        const lvl = line.match(/^#+/)[0].length;
        out.push(`<h${lvl + 2}>${inline(line.replace(/^#+\s*/, ""))}</h${lvl + 2}>`);
        i++; continue;
      }

      if (/^(-{3,}|\*{3,})\s*$/.test(line)) { out.push("<hr>"); i++; continue; }

      if (/^\s*\|/.test(line)) {
        const rows = [];
        while (i < lines.length && /^\s*\|/.test(lines[i])) {
          rows.push(lines[i]); i++;
        }
        const cells = (r) =>
          r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
        const isSep = (r) => /^[\s|:\-]+$/.test(r);
        let html = "<table>";
        let body = false;
        rows.forEach((r, k) => {
          if (isSep(r)) { body = true; return; }
          const tag = !body && k === 0 ? "th" : "td";
          html += "<tr>" + cells(r).map((c) => `<${tag}>${inline(c)}</${tag}>`).join("") + "</tr>";
        });
        out.push(html + "</table>");
        continue;
      }

      if (/^\s*[-*]\s+/.test(line)) {
        const items = [];
        while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
          items.push(`<li>${inline(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
          i++;
        }
        out.push(`<ul>${items.join("")}</ul>`);
        continue;
      }

      const para = [];
      while (i < lines.length && !/^\s*$/.test(lines[i]) &&
             !/^\s*\|/.test(lines[i]) && !/^#{1,6}\s/.test(lines[i])) {
        para.push(lines[i]); i++;
      }
      out.push(`<p>${inline(para.join(" "))}</p>`);
    }
    return out.join("\n");
  }

  function buildControls(spec, host, onChange) {
    const values = {};
    const fire = () => { if (onChange) onChange(); };
    const grid = el("div", "ctl-grid");
    spec.controls.forEach((c) => {
      values[c.id] = c.value;
      const wrap = el("div", "ctl");
      const lab = el("label", null, esc(c.label));
      wrap.appendChild(lab);

      if (c.type === "dropdown") {
        const s = el("select");
        c.choices.forEach((o) => {
          const opt = el("option", null, esc(String(o)));
          opt.value = String(o);
          if (String(o) === String(c.value)) opt.selected = true;
          s.appendChild(opt);
        });
        s.addEventListener("change", () => { values[c.id] = s.value; fire(); });
        wrap.appendChild(s);
      } else if (c.type === "checkbox") {
        const b = el("input");
        b.type = "checkbox";
        b.checked = !!c.value;
        b.addEventListener("change", () => { values[c.id] = b.checked; fire(); });
        lab.prepend(b);
        lab.classList.add("ctl-check");
      } else {
        const row = el("div", "slider-row");
        const s = el("input");
        s.type = "range";
        s.min = c.min; s.max = c.max; s.step = c.step; s.value = c.value;
        const num = el("span", "ctl-val", String(c.value));
        s.addEventListener("input", () => {
          values[c.id] = Number(s.value);
          num.textContent = s.value;
        });
        // re-run when the handle is released, not on every pixel of the drag
        s.addEventListener("change", fire);
        row.appendChild(s); row.appendChild(num);
        wrap.appendChild(row);
      }
      grid.appendChild(wrap);
    });
    host.appendChild(grid);
    return values;
  }

  async function boot(cfg) {
    const host = document.getElementById(cfg.target || "demo");
    const status = el("div", "boot");
    status.innerHTML =
      '<span class="dot"></span><span>Starting Python in your browser' +
      ' &mdash; first visit downloads the runtime, so give it a moment.</span>';
    host.innerHTML = "";
    host.appendChild(status);

    const say = (t) => { status.querySelector("span:last-child").innerHTML = t; };

    let py;
    try {
      py = await loadPyodide({ indexURL: PYODIDE });
      say("Loading " + cfg.packages.join(", ") + " &hellip;");
      await py.loadPackage(cfg.packages);

      say("Loading the experiment &hellip;");
      const sources = await Promise.all(
        cfg.files.map((f) =>
          fetch(f, { cache: "no-cache" }).then((r) => {
            if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
            return r.text();
          })
        )
      );
      cfg.files.forEach((f, k) => py.FS.writeFile(f, sources[k]));

      // model weights and other binaries go in as bytes, not text
      const bins = cfg.binaries || [];
      const blobs = await Promise.all(
        bins.map((f) =>
          fetch(f, { cache: "no-cache" }).then((r) => {
            if (!r.ok) throw new Error(`${f}: HTTP ${r.status}`);
            return r.arrayBuffer();
          })
        )
      );
      bins.forEach((f, k) =>
        py.FS.writeFile(f, new Uint8Array(blobs[k]))
      );
      py.runPython("import sys; sys.path.insert(0, '')");
      py.runPython("import demo_kit, demo_core");
    } catch (e) {
      host.innerHTML =
        '<div class="boot err">Could not start the in-browser runtime: ' +
        esc(e.message) + "</div>";
      return;
    }

    const spec = JSON.parse(py.runPython("demo_kit.spec(demo_core)"));

    host.innerHTML = "";
    if (spec.intro) host.appendChild(el("div", "demo-intro", md2html(spec.intro)));

    let rerun = null;   // set once the buttons exist
    const values = buildControls(spec, host, () => {
      if (rerun) rerun();
    });

    const bar = el("div", "action-bar");
    const out = el("div", "demo-out");
    const figWrap = el("div", "demo-fig");

    spec.actions.forEach((a) => {
      const b = el("button", "demo-btn" + (a.primary ? " primary" : ""),
                   esc(a.label));
      b.addEventListener("click", async () => {
        const all = [...bar.querySelectorAll("button")];
        all.forEach((x) => (x.disabled = true));
        const old = b.innerHTML;
        b.innerHTML = "running&hellip;";
        out.innerHTML = "";
        figWrap.innerHTML = "";
        // let the button repaint before Python blocks the main thread
        await new Promise((r) => setTimeout(r, 30));
        let res;
        try {
          py.globals.set("_vals", JSON.stringify(values));
          res = JSON.parse(
            py.runPython(`demo_kit.dispatch(demo_core, ${JSON.stringify(a.id)}, _vals)`)
          );
        } catch (e) {
          res = { ok: false, error: String(e) };
        }
        if (res.ok) {
          out.innerHTML = md2html(res.md);
          if (res.png) {
            const img = el("img");
            img.src = "data:image/png;base64," + res.png;
            img.alt = "result figure";
            figWrap.appendChild(img);
          }
        } else {
          out.innerHTML = '<pre class="err">' + esc(res.error) + "</pre>";
        }
        b.innerHTML = old;
        all.forEach((x) => (x.disabled = false));
      });
      bar.appendChild(b);
    });

    host.appendChild(bar);
    host.appendChild(figWrap);
    host.appendChild(out);
    if (spec.note) host.appendChild(el("p", "demo-note", md2html(spec.note)));

    const primary = bar.querySelector("button.primary");

    // Moving a control re-runs the primary action, so the page responds to
    // the thing you just changed instead of waiting to be told. Debounced, and
    // skipped while a run is already in flight.
    let pending = null;
    rerun = () => {
      if (!primary || cfg.live === false) return;
      clearTimeout(pending);
      pending = setTimeout(() => {
        if (!primary.disabled) primary.click();
      }, 180);
    };

    if (spec.explain) {
      const ex = el("details", "more explain");
      const sum = el("summary", null, "How to read this");
      ex.appendChild(sum);
      ex.appendChild(el("div", "demo-out", md2html(spec.explain)));
      ex.open = true;
      host.appendChild(ex);
    }

    if (primary && cfg.autorun !== false) primary.click();
  }

  window.startDemo = boot;
})();
