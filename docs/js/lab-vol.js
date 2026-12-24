/* Volatility lab: realised volatility against HAR and deep forecasts for one symbol and date range. */
(function () {
  "use strict";
  var el = HA.el;
  var NAMES = { realised: "Realised", har: "HAR", tcn: "TCN", s4d: "S4D", ewma: "EWMA", garch: "GARCH", lstm: "LSTM", patchtst: "PatchTST" };
  var COLORS = { realised: "var(--c0)", har: "var(--c2)", tcn: "var(--c1)", s4d: "var(--c3)", ewma: "var(--c4)", garch: "var(--c5)" };
  var DEFAULT_ON = { har: 1, tcn: 1, s4d: 1 };
  var MAXPTS = 1400;

  /* QLIKE on variance for forecasts of annualised vol in percent. */
  function qlike(real, fc, a, b) {
    var s = 0, n = 0;
    for (var i = a; i <= b; i++) {
      var r = real[i], f = fc[i];
      if (!HA.num(r) || !HA.num(f) || r <= 0 || f <= 0) continue;
      var q = (r * r) / (f * f);
      s += q - Math.log(q) - 1; n += 1;
    }
    return n ? s / n : null;
  }

  function lab(host) {
    HA.data("vol.json").then(function (d) { build(host, d); }).catch(function (e) { HA.na(host, "Volatility data is not available: " + e.message); });
  }

  function build(host, d) {
    HA.fixtureNote(host, d);
    var series = d.series || {}, syms = (HA.arr(d.symbols) ? d.symbols : Object.keys(series)).filter(function (s) { return series[s] && HA.arr(series[s].dates); });
    if (!syms.length) { HA.na(host, "No volatility series in the stored results."); summary(host, d); return; }
    var symSel = el("select", { id: "vol-sym" });
    syms.forEach(function (s) { symSel.appendChild(el("option", { value: s, text: s })); });
    var from = el("input", { type: "date", id: "vol-from" }), to = el("input", { type: "date", id: "vol-to" });
    if (syms.indexOf("BTCUSDT") >= 0) symSel.value = "BTCUSDT";
    var ctr = el("div", { "class": "controls" }, [
      el("label", { "for": "vol-sym" }, ["Symbol", symSel]), el("label", { "for": "vol-from" }, ["From", from]), el("label", { "for": "vol-to" }, ["To", to])
    ]);
    var quick = el("div", { "class": "seg", role: "group", "aria-label": "Quick range" });
    [["3M", 90], ["1Y", 365], ["All", 0]].forEach(function (q) {
      var b = el("button", { type: "button", "aria-pressed": "false", text: q[0] });
      b.addEventListener("click", function () {
        var s = series[symSel.value], last = s.dates[s.dates.length - 1];
        to.value = last.slice(0, 10);
        from.value = q[1] ? HA.dateStr(HA.toMs(last) - q[1] * 864e5) : s.dates[0].slice(0, 10);
        Array.prototype.forEach.call(quick.children, function (c) { c.setAttribute("aria-pressed", c === b ? "true" : "false"); });
        draw();
      });
      quick.appendChild(b);
    });
    ctr.appendChild(el("label", {}, ["Range", quick]));
    var toggles = el("div", { "class": "controls", role: "group", "aria-label": "Models shown" });
    var boxes = {};
    host.appendChild(ctr);
    host.appendChild(toggles);
    var chartHost = el("div"), stats = el("div", { "class": "stats" }), note = el("p", { "class": "small" });
    host.appendChild(chartHost); host.appendChild(stats); host.appendChild(note);

    function models(sym) { return ["har", "tcn", "s4d", "ewma", "garch", "lstm", "patchtst"].filter(function (m) { return HA.arr(series[sym][m]); }); }
    function setupToggles() {
      HA.clear(toggles);
      models(symSel.value).forEach(function (m) {
        var id = "vol-m-" + m, cb = el("input", { type: "checkbox", id: id });
        cb.checked = boxes[m] !== undefined ? boxes[m] : !!DEFAULT_ON[m];
        cb.addEventListener("change", function () { boxes[m] = cb.checked; draw(); });
        toggles.appendChild(el("label", { "for": id, style: "flex-direction:row;align-items:center;gap:.35rem;color:var(--fg);font-size:.9rem" }, [cb, NAMES[m] || m]));
      });
    }
    function resetRange() {
      var s = series[symSel.value], last = s.dates[s.dates.length - 1];
      from.min = to.min = s.dates[0].slice(0, 10); from.max = to.max = last.slice(0, 10);
      to.value = last.slice(0, 10);
      var start = HA.toMs(last) - 365 * 864e5;
      from.value = start > HA.toMs(s.dates[0]) ? HA.dateStr(start) : s.dates[0].slice(0, 10);
    }
    function draw() {
      var sym = symSel.value, s = series[sym], ms = s.dates.map(HA.toMs);
      var a = HA.bisect(ms, HA.toMs(from.value || s.dates[0])), b = HA.bisect(ms, HA.toMs(to.value || s.dates[s.dates.length - 1]) + 864e5 - 1);
      if (b < a) { var t = a; a = b; b = t; }
      if (b - a < 2) { a = Math.max(0, a - 2); b = Math.min(ms.length - 1, b + 2); }
      var stride = Math.max(1, Math.ceil((b - a + 1) / MAXPTS)), idx = [];
      for (var i = a; i <= b; i += stride) idx.push(i);
      var shown = models(sym).filter(function (m) { var cb = document.getElementById("vol-m-" + m); return cb && cb.checked; });
      var list = [{ key: "realised", label: "Realised", color: "var(--cn)", width: 1.3 }].concat(shown.map(function (m) {
        return { key: m, label: NAMES[m] || m, color: COLORS[m] || "var(--cn)", width: 2, dash: m === "ewma" || m === "garch" ? "5 4" : null };
      }));
      HA.clear(chartHost);
      HA.lineChart(chartHost, {
        title: sym + " annualised volatility", desc: "Realised volatility and model forecasts over the selected range.",
        xs: idx.map(function (i) { return ms[i]; }), xType: "time", yLabel: "Annualised vol (%)", h: 340,
        series: list.filter(function (l) { return HA.arr(s[l.key]); }).map(function (l) { return { label: l.label, color: l.color, width: l.width, opacity: l.opacity, dash: l.dash, values: idx.map(function (i) { return s[l.key][i]; }) }; }),
        tipFmt: function (v) { return v.toFixed(1) + "%"; }, xTip: function (v) { return HA.dateStr(v, !/^\d{4}-\d\d-\d\d$/.test(s.dates[0])); }
      });
      HA.clear(stats);
      var best = null, qs = {};
      models(sym).forEach(function (m) { qs[m] = qlike(s.realised || [], s[m], a, b); if (HA.num(qs[m]) && (!best || qs[m] < qs[best])) best = m; });
      models(sym).forEach(function (m) {
        if (!HA.num(qs[m])) return;
        var st = el("div", { "class": "stat", style: m === best ? "outline:2px solid var(--up)" : "" }, [el("div", { "class": "k", text: (NAMES[m] || m) + " QLIKE in range" }), el("div", { "class": "v", text: qs[m].toFixed(3) })]);
        stats.appendChild(st);
      });
      note.textContent = "QLIKE here is computed in your browser on the shown range" + (stride > 1 ? " (chart thinned to every " + stride + "th point, scores use all points)" : "") + ". Lower is better. The best model in range has a green outline.";
    }
    symSel.addEventListener("change", function () { setupToggles(); resetRange(); draw(); });
    from.addEventListener("change", draw); to.addEventListener("change", draw);
    setupToggles(); resetRange(); draw();
    summary(host, d);
  }

  function summary(host, d) {
    host.appendChild(el("h3", { text: "Pooled test results, 2024 to 2026" }));
    var s = d.summary;
    if (!s || (!s["1"] && !s["24"])) { HA.na(host, "The pooled summary is not available."); return; }
    var ms = {};
    ["1", "24"].forEach(function (h) { Object.keys(s[h] || {}).forEach(function (m) { ms[m] = 1; }); });
    var best = {};
    ["1", "24"].forEach(function (h) {
      Object.keys(s[h] || {}).forEach(function (m) { var q = s[h][m] && s[h][m].qlike; if (HA.num(q) && (!best[h] || q < s[h][best[h]].qlike)) best[h] = m; });
    });
    var rows = Object.keys(ms).sort(function (a, b) { var qa = (s["24"] && s["24"][a] || {}).qlike, qb = (s["24"] && s["24"][b] || {}).qlike; return (HA.num(qa) ? qa : 9) - (HA.num(qb) ? qb : 9); }).map(function (m) {
      var cells = [NAMES[m] || m];
      ["1", "24"].forEach(function (h) {
        var r = (s[h] || {})[m] || {};
        cells.push(HA.num(r.qlike) ? r.qlike.toFixed(4) + (best[h] === m ? " best" : "") : "n/a");
        cells.push(m === "har" ? "baseline" : HA.fmt(r.dm_t, 2));
        cells.push(r.in_mcs ? "yes" : "no");
      });
      return { cells: cells, cls: m === "har" ? "base" : best["24"] === m ? "best" : null };
    });
    host.appendChild(HA.table(["model", "QLIKE 1h", "DM t 1h", "MCS 1h", "QLIKE 24h", "DM t 24h", "MCS 24h"], rows));
    host.appendChild(el("p", { "class": "small", text: "Rows are sorted by 24 hour QLIKE. The highlighted row is the best model at 24 hours. A DM t below minus 2 means a significantly lower loss than HAR. MCS marks membership of the 10 percent model confidence set." }));
  }

  HA.labs = HA.labs || {};
  HA.labs.vol = lab;
})();
