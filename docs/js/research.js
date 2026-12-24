/* Research archive: stock look-through, volatility surface and the funding forward test. */
(function () {
  "use strict";
  var el = HA.el;
  var LABELS = {
    n_holders: ["Number of holding funds", "funds"], hhi: ["Concentration among holders (HHI)", "HHI"], breadth_change: ["Change in breadth", "change"],
    conviction_net_buying: ["Conviction weighted net buying", "net buying"], log_held: ["Log value held by funds", "log USD"],
    ret_3m: ["Return over the quarter", "return"], vol_3m: ["Daily volatility, trailing quarter", "daily vol"]
  };

  function stocks(d) {
    var host = document.getElementById("stock");
    var names = Object.keys(d.stocks || {}).sort();
    if (!names.length || !HA.arr(d.periods)) { HA.na(host, "Stock data is not available."); return; }
    var input = el("input", { type: "search", id: "tick", list: "ticks", value: names.indexOf("AAPL") >= 0 ? "AAPL" : names[0], autocomplete: "off", spellcheck: "false" });
    var dl = el("datalist", { id: "ticks" });
    names.forEach(function (t) { dl.appendChild(el("option", { value: t })); });
    host.appendChild(el("div", { "class": "controls" }, [el("label", { "for": "tick" }, ["Ticker (" + names.length + " largest by fund holdings)", input]), dl]));
    var out = el("div", { "class": "grid2" }), msg = el("p", { "class": "small", "aria-live": "polite" });
    host.appendChild(msg); host.appendChild(out);
    var xs = d.periods.map(HA.toMs), series = d.series || Object.keys(LABELS);
    function draw() {
      var t = input.value.toUpperCase().trim(), s = d.stocks[t];
      if (!s) { msg.textContent = t ? t + " is not among the " + names.length + " stocks with the largest fund holdings." : ""; return; }
      msg.textContent = t + ", quarterly from " + d.periods[0] + " to " + d.periods[d.periods.length - 1] + ".";
      HA.clear(out);
      series.forEach(function (k, i) {
        var c = el("div"), lab = LABELS[k] || [k, k];
        out.appendChild(c);
        var signed = ["breadth_change", "conviction_net_buying", "ret_3m"].indexOf(k) >= 0;
        HA.lineChart(c, {
          title: lab[0], xs: xs, xType: "time", series: [{ label: lab[1], color: i % 2 ? "var(--c3)" : "var(--c1)", values: s[k] || [] }],
          legend: false, w: 460, h: 220, margin: { l: 62, b: 36 }, zero: signed, refs: signed ? [{ v: 0 }] : [],
          tipFmt: function (v) { return Math.abs(v) >= 100 ? HA.int(v) : HA.fmt(v, 4); }, xTip: function (v) { return HA.dateStr(v); },
          empty: "No " + lab[0].toLowerCase() + " for this stock."
        });
      });
    }
    input.addEventListener("change", draw);
    input.addEventListener("input", function () { if (d.stocks[input.value.toUpperCase().trim()]) draw(); });
    draw();
  }

  function surface(S) {
    var host = document.getElementById("surf");
    if (!S || !HA.arr(S.expiries) || !HA.arr(S.grid)) { HA.na(host, "The surface snapshot is not available."); return; }
    var tiles = el("div", { "class": "stats" });
    [["Spot", HA.num(S.spot) ? "$" + HA.int(S.spot) : "n/a"], ["30 day implied vol", HA.pct(S.t30_iv)], ["DVOL index", HA.num(S.dvol) ? S.dvol.toFixed(1) : "n/a"], ["Realised vol", HA.pct(S.realised)]].forEach(function (t) {
      tiles.appendChild(el("div", { "class": "stat" }, [el("div", { "class": "k", text: t[0] }), el("div", { "class": "v", text: t[1] })]));
    });
    host.appendChild(tiles);
    var sel = el("select", { id: "exp" });
    S.expiries.forEach(function (e, i) { sel.appendChild(el("option", { value: i, text: e.expiry + " (" + Math.round(e.days) + " days)", selected: e.days > 25 && e.days < 40 ? "" : null })); });
    host.appendChild(el("div", { "class": "controls" }, [el("label", { "for": "exp" }, ["Expiry", sel])]));
    var g = el("div", { "class": "grid2" }), a = el("div"), b = el("div");
    g.appendChild(a); g.appendChild(b); host.appendChild(g);
    function draw() {
      HA.clear(a);
      var e = S.expiries[+sel.value];
      var all = (e.svi || []).concat(e.iv || []).filter(HA.num).map(function (v) { return v * 100; });
      if (!all.length) { HA.na(a, "No quotes for this expiry."); return; }
      var dom = HA.niceDomain(Math.min.apply(null, all), Math.max.apply(null, all), 5);
      var p = HA.lineChart(a, {
        title: "Smile for " + e.expiry, xs: S.grid, xLabel: "Log moneyness ln(K/F)", yLabel: "Implied vol (%)", w: 460, h: 340, yDomain: dom,
        series: [{ label: "SVI fit", color: "var(--c1)", values: (e.svi || []).map(function (v) { return v * 100; }) }],
        legend: false, tipFmt: function (v) { return v.toFixed(1) + "%"; }, xTip: function (v) { return "ln(K/F) " + HA.fmt(v, 2); }
      });
      if (!p) return;
      p.fig.insertBefore(HA.legend([{ label: "SVI fit", color: "var(--c1)" }, { label: "market quote", color: "var(--c2)", kind: "dot" }]), p.svg);
      (e.k || []).forEach(function (k, i) {
        var v = e.iv[i];
        if (!HA.num(v) || k < S.grid[0] || k > S.grid[S.grid.length - 1]) return;
        p.g.appendChild(HA.sv("circle", { cx: p.X(k), cy: p.Y(v * 100), r: 4, style: "fill:var(--c2);stroke:var(--bg);stroke-width:1.5" }));
      });
    }
    sel.addEventListener("change", draw);
    draw();
    var atm = S.expiries.map(function (e) { var i = HA.bisect(S.grid, 0); return [e.days, HA.num(e.svi && e.svi[i]) ? e.svi[i] * 100 : null]; }).filter(function (r) { return HA.num(r[1]); });
    HA.lineChart(b, {
      title: "At the money term structure", xs: atm.map(function (r) { return r[0]; }), xLabel: "Days to expiry", yLabel: "ATM implied vol (%)", w: 460, h: 340, legend: false,
      series: [{ label: "ATM vol", color: "var(--c4)", values: atm.map(function (r) { return r[1]; }) }],
      tipFmt: function (v) { return v.toFixed(1) + "%"; }, xTip: function (v) { return Math.round(v) + " days"; }
    });
  }

  function forward(F) {
    var host = document.getElementById("fwd");
    if (!HA.arr(F)) { host.appendChild(el("p", { "class": "pending", text: "No scored predictions yet. The forward test runs only when the optional forward-test job is started from the Actions tab. Each forecast is written at an OKX settlement and scored at the next one." })); return; }
    function mse(k) { var s = 0, n = 0; F.forEach(function (r) { var v = parseFloat(r[k]); if (isFinite(v)) { s += v * v; n += 1; } }); return n ? s / n : null; }
    var keys = Object.keys(F[0]).filter(function (k) { return /^err_/.test(k); });
    host.appendChild(HA.table(["forecast", "scored predictions", "mean squared error"], keys.map(function (k) {
      var m = mse(k);
      return [k.replace(/^err_/, ""), HA.int(F.length), HA.num(m) ? m.toExponential(3) : "n/a"];
    })));
    host.appendChild(el("p", { "class": "small", text: "Errors are forecast minus realised. Lower is better." }));
  }

  /* stocks.json was written with bare NaN values. They are read as null. */
  fetch("stocks.json").then(function (r) { if (!r.ok) throw new Error("HTTP " + r.status); return r.text(); })
    .then(function (t) { return JSON.parse(t.replace(/\bNaN\b|-?\bInfinity\b/g, "null")); }).then(stocks).catch(function (e) { if (window.console) console.warn(e); HA.na(document.getElementById("stock"), "Stock data is not available."); });
  HA.getJSON("surface.json").then(surface).catch(function () { HA.na(document.getElementById("surf"), "The surface snapshot is not available."); });
  HA.getJSON("forward.json").then(forward).catch(function () { forward([]); });
})();
