/* Memory audit: recalled Bitcoin price against the true price, before and after the stated cutoff. */
(function () {
  "use strict";
  var el = HA.el;
  var COL = { before: "var(--c4)", after: "var(--c5)" };

  function lab(host) {
    HA.data("audit.json").then(function (d) { build(host, d); }).catch(function (e) { HA.na(host, "Audit data is not available: " + e.message); });
  }

  function build(host, d) {
    HA.fixtureNote(host, d);
    var cut = d.cutoff ? HA.toMs(d.cutoff) : null;
    var rows = (d.rows || []).filter(function (r) { return HA.num(r.truth) && HA.num(r.answer) && r.truth > 0 && r.answer > 0; }).map(function (r) {
      var per = r.period || (cut && HA.toMs(r.date) < cut ? "before" : "after");
      return { date: r.date, ms: HA.toMs(r.date), per: per === "before" ? "before" : "after", truth: r.truth, answer: r.answer, err: Math.log(r.answer / r.truth) };
    });
    var s = d.summary || {};
    var tiles = el("div", { "class": "stats" });
    [["before", "Before cutoff"], ["after", "After cutoff"]].forEach(function (k) {
      var x = s[k[0]] || {};
      tiles.appendChild(el("div", { "class": "stat", style: "border-left:4px solid " + COL[k[0]] }, [
        el("div", { "class": "k", text: k[1] + ": median abs log error" }), el("div", { "class": "v", text: HA.fmt(x.median_abs_log_err, 3) }),
        el("div", { "class": "k", text: "direction hit rate " + HA.fmt(x.hit_rate, 2) })
      ]));
    });
    if (s.before && s.after && HA.num(s.before.median_abs_log_err) && s.before.median_abs_log_err > 0) {
      tiles.appendChild(el("div", { "class": "stat" }, [el("div", { "class": "k", text: "Error ratio after to before" }), el("div", { "class": "v", text: (s.after.median_abs_log_err / s.before.median_abs_log_err).toFixed(1) + "\u00D7" }), el("div", { "class": "k", text: "model " + (d.model || "n/a") + ", cutoff " + (d.cutoff || "n/a") })]));
    }
    host.appendChild(tiles);
    if (d.note) host.appendChild(el("p", { "class": "small", text: d.note }));
    if (!rows.length) { HA.na(host, "No recalled prices in the stored results."); return; }

    var g = el("div", { "class": "grid2" }), a = el("div"), b = el("div");
    g.appendChild(a); g.appendChild(b); host.appendChild(g);
    var vals = [];
    rows.forEach(function (r) { vals.push(r.truth, r.answer); });
    var lo = Math.min.apply(null, vals) * 0.85, hi = Math.max.apply(null, vals) * 1.15;
    var p = HA.plot(a, {
      title: "Recalled against true price", desc: "Log scale on both axes. The dashed diagonal is perfect recall.", w: 460, h: 440, margin: { l: 66, b: 48 },
      legend: [{ label: "before cutoff", color: COL.before, kind: "dot" }, { label: "after cutoff", color: COL.after, kind: "dot" }, { label: "perfect recall", color: "var(--muted)", kind: "dash" }],
      x: { min: lo, max: hi, type: "log", label: "True price (USD, log scale)", grid: true }, y: { min: lo, max: hi, type: "log", label: "Recalled price (USD, log scale)" }
    });
    p.g.appendChild(HA.sv("line", { x1: p.X(lo), y1: p.Y(lo), x2: p.X(hi), y2: p.Y(hi), style: "stroke:var(--muted)", "stroke-dasharray": "5 4" }));
    rows.forEach(function (r) {
      var c = HA.sv("circle", { cx: p.X(r.truth), cy: p.Y(r.answer), r: 4.5, style: "fill:" + COL[r.per] + ";stroke:var(--bg);stroke-width:1.2", "fill-opacity": 0.85, tabindex: 0, "aria-label": r.date + " true " + Math.round(r.truth) + " recalled " + Math.round(r.answer) });
      function on() {
        HA.showTip(p, p.X(r.truth), p.Y(r.answer), r.date + " (" + r.per + " cutoff)", [{ label: "true", value: "$" + HA.int(r.truth) }, { label: "recalled", value: "$" + HA.int(r.answer) }, { label: "error", value: (r.err >= 0 ? "+" : "") + HA.fmt(100 * (Math.exp(r.err) - 1), 0) + "%" }]);
      }
      c.addEventListener("pointerenter", on); c.addEventListener("focus", on); c.addEventListener("pointerdown", on);
      c.addEventListener("pointerleave", function () { HA.hideTip(p); }); c.addEventListener("blur", function () { HA.hideTip(p); });
      p.g.appendChild(c);
    });

    var ms = rows.map(function (r) { return r.ms; }), errs = rows.map(function (r) { return Math.abs(r.err); });
    var t0 = Math.min.apply(null, ms), t1 = Math.max.apply(null, ms), em = Math.max.apply(null, errs);
    var dom = HA.niceDomain(0, em, 5, true);
    var q = HA.plot(b, {
      title: "Recall error by date", desc: "Absolute log error of each answer. The vertical line is the stated cutoff.", w: 460, h: 440, margin: { l: 56, b: 48 },
      legend: [{ label: "before cutoff", color: COL.before, kind: "dot" }, { label: "after cutoff", color: COL.after, kind: "dot" }],
      x: { min: t0 - 20 * 864e5, max: t1 + 20 * 864e5, type: "time", label: "Date asked about" }, y: { min: dom[0], max: dom[1], label: "Abs log error (0.1 is about 10%)" }
    });
    if (cut) {
      q.g.appendChild(HA.sv("line", { x1: q.X(cut), x2: q.X(cut), y1: q.T, y2: q.T + q.ph, style: "stroke:var(--muted)", "stroke-dasharray": "5 4" }));
      q.g.appendChild(HA.sv("text", { x: q.X(cut) - 5, y: q.T + 12, "text-anchor": "end", "font-size": 11, "class": "muted", text: "cutoff " + d.cutoff }));
    }
    rows.forEach(function (r) {
      var c = HA.sv("circle", { cx: q.X(r.ms), cy: q.Y(Math.abs(r.err)), r: 4, style: "fill:" + COL[r.per] + ";stroke:var(--bg);stroke-width:1.2", "fill-opacity": 0.85 });
      function on() { HA.showTip(q, q.X(r.ms), q.Y(Math.abs(r.err)), r.date, [{ label: "abs log error", value: HA.fmt(Math.abs(r.err), 3) }]); }
      c.addEventListener("pointerenter", on); c.addEventListener("pointerdown", on);
      c.addEventListener("pointerleave", function () { HA.hideTip(q); });
      q.g.appendChild(c);
    });
    HA.dataTable(host, ["date", "period", "true price", "recalled", "abs log error"], rows.slice().sort(function (x, y) { return x.ms - y.ms; }).map(function (r) {
      return [r.date, r.per, HA.int(r.truth), HA.int(r.answer), HA.fmt(Math.abs(r.err), 3)];
    }), "Show all " + rows.length + " answers as a table");
    host.appendChild(el("p", { "class": "small", text: "Before the cutoff the answers hug the diagonal. After it they scatter. The model learned price levels from its training text. Its next day direction calls are near a coin flip on both sides so the leak is in levels and not in daily moves. The cutoff is the vendor's statement and the true one may differ." }));
  }

  HA.labs = HA.labs || {};
  HA.labs.audit = lab;
})();
