/* Report page. Numbers come from docs/data when present and fall back to the values in results/*.md. */
(function () {
  "use strict";
  var el = HA.el;
  var MODEL_NAMES = { har: "HAR", ewma: "EWMA", garch: "GARCH", lstm: "LSTM", tcn: "TCN", s4d: "S4D", patchtst: "PatchTST" };
  var DEEP = { lstm: 1, tcn: 1, s4d: 1, patchtst: 1 };

  /* Fallbacks copied from the results pages. */
  var V1 = {
    "1": { ewma: [0.3517, -3.33, 0], garch: [0.3919, -1.86, 0], har: [0.4681, null, 0], lstm: [0.2464, -4.76, 1], patchtst: [0.2574, -4.87, 0], s4d: [0.2432, -4.68, 1], tcn: [0.2450, -4.72, 1] },
    "24": { ewma: [0.4501, 4.26, 0], garch: [0.3271, 0.45, 1], har: [0.3147, null, 0], lstm: [0.2797, -4.61, 1], patchtst: [0.2907, -1.47, 1], s4d: [0.2709, -6.97, 1], tcn: [0.2659, -5.15, 1] }
  };
  var M1 = { BTCUSDT: { 1: [78.7, "boosting"], 5: [66.7, "OFI logit"], 10: [62.2, "transformer"], 60: [54.0, "DeepLOB"] },
             ETHUSDT: { 1: [74.7, "boosting"], 5: [62.0, "boosting"], 10: [58.2, "boosting"], 60: [52.6, "logit"] } };
  var D1 = { costs: [0, 2, 5, 10], es: { "BS delta": [11.473, 11.560, 11.689, 11.906], "No-trade band": [11.473, 11.437, 11.538, 11.674], "Deep hedge": [9.304, 9.361, 9.447, 9.588] } };
  var AUDIT = { before: { median_abs_log_err: 0.102, hit_rate: 0.48 }, after: { median_abs_log_err: 0.783, hit_rate: 0.56 } };
  var DESK = { "equal weight buy and hold": { sharpe: 0.21, ann_return: -0.062, max_dd: 0.694 }, "forecast no risk layer": { sharpe: -0.89, ann_return: -0.182, max_dd: 0.645 },
               "forecast with risk layer": { sharpe: -1.06, ann_return: -0.045, max_dd: 0.204 }, "agents (policy backend)": { sharpe: -1.15, ann_return: -0.044, max_dd: 0.200 } };

  function load(name) { return HA.data(name).catch(function () { return null; }); }
  function real(d) { return d && !d.fixture ? d : null; }

  function cards() {
    var host = document.getElementById("cards");
    var items = [
      { t: "Volatility forecasting", tag: "V1", big: "16% lower loss", sub: "QLIKE of the TCN against HAR at 24 hours. Diebold-Mariano t minus 5.2.", claims: [["V1-a", 1, "a deep model beats HAR at 24 hours"], ["V1-b", 1, "HAR leaves the model confidence set at 1 hour"], ["V1-c", 0, "the forecast improves desk risk control"]], href: "#vol" },
      { t: "Order flow", tag: "M1", big: "78.7% accuracy", sub: "Next second mid price direction on BTC test days. 74.7% on ETH.", claims: [["M1-a", 1, "accuracy above 55% at 1 second"], ["M1-b", 0, "both deep models beat the linear model"], ["M1-c", 1, "a taker rule loses money after fees"]], href: "#flow" },
      { t: "Deep hedging", tag: "D1", big: "2.3 points less tail loss", sub: "95% expected shortfall at 10 bps: 9.59 against 11.91 for Black-Scholes delta.", claims: [["D1-a", 1, "deep hedge beats delta at 2, 5 and 10 bps"], ["D1-b", 1, "the advantage grows with cost"]], href: "#hedge" },
      { t: "Look-ahead audit", tag: "Exploratory", big: "7.7 times", sub: "Price recall error after the model's cutoff against before it. The weights remember prices.", claims: [], href: "#audit" },
      { t: "Agentic desk", tag: "Engineering", big: "65% to 20%", sub: "Maximum drawdown without and with the risk limits in code. No forecaster beats costs.", claims: [], href: "#desk" }
    ];
    items.forEach(function (c) {
      var n = c.claims.filter(function (x) { return x[1]; }).length;
      var card = el("article", { "class": "card" });
      var head = el("div");
      if (c.claims.length) head.appendChild(el("span", { "class": "verdict " + (n === c.claims.length ? "yes" : n ? "mid" : "no"), text: n + " of " + c.claims.length + " supported" }));
      else head.appendChild(el("span", { "class": "verdict ex", text: c.tag }));
      card.appendChild(head);
      card.appendChild(el("h3", {}, [el("a", { href: c.href, text: c.t + (c.claims.length ? " (" + c.tag + ")" : "") })]));
      card.appendChild(el("div", { "class": "big", text: c.big }));
      card.appendChild(el("p", { "class": "small", text: c.sub }));
      if (c.claims.length) {
        var ul = el("ul", { "class": "claims" });
        c.claims.forEach(function (x) {
          ul.appendChild(el("li", {}, [el("span", { "class": "verdict " + (x[1] ? "yes" : "no"), text: x[1] ? "Supported" : "Not supported" }), x[0] + ": " + x[2]]));
        });
        card.appendChild(ul);
      }
      host.appendChild(card);
    });
  }

  function volCharts(vol) {
    ["1", "24"].forEach(function (h) {
      var host = document.getElementById("vol" + h);
      var s = vol && vol.summary && vol.summary[h];
      var rows = [];
      if (s) Object.keys(s).forEach(function (m) { var r = s[m] || {}; rows.push({ m: m, q: r.qlike, t: r.dm_t, mcs: r.in_mcs }); });
      else Object.keys(V1[h]).forEach(function (m) { var r = V1[h][m]; rows.push({ m: m, q: r[0], t: r[1], mcs: !!r[2] }); });
      rows.sort(function (a, b) { return a.q - b.q; });
      HA.hbar(host, {
        title: "QLIKE by model, " + h + " hour" + (h === "1" ? "" : "s") + " ahead",
        desc: "Lower is better. Bars are coloured by model family.",
        legend: [{ label: "deep", color: "var(--c1)", kind: "box" }, { label: "classical", color: "var(--cn)", kind: "box" }, { label: "HAR baseline", color: "var(--c2)", kind: "box" }],
        xLabel: "QLIKE (lower is better)", left: 78, right: 120, w: 440, xFmt: function (v) { return v.toFixed(2); },
        rows: rows.map(function (r) {
          var base = r.m === "har";
          return {
            label: MODEL_NAMES[r.m] || r.m, value: r.q, bold: base,
            color: base ? "var(--c2)" : DEEP[r.m] ? "var(--c1)" : "var(--cn)",
            text: HA.fmt(r.q, 3) + (HA.num(r.t) ? "  t " + HA.fmt(r.t, 1) : "  base"),
            tip: [{ label: "QLIKE", value: HA.fmt(r.q, 4) }, { label: "DM t vs HAR", value: HA.num(r.t) ? HA.fmt(r.t, 2) : "baseline" }, { label: "in 10% MCS", value: r.mcs ? "yes" : "no" }]
          };
        })
      });
      HA.dataTable(host, ["model", "QLIKE", "DM t vs HAR", "in 10% MCS"], rows.map(function (r) { return [MODEL_NAMES[r.m] || r.m, HA.fmt(r.q, 4), HA.num(r.t) ? HA.fmt(r.t, 2) : "baseline", r.mcs ? "yes" : "no"]; }));
    });
  }

  function flowChart(of) {
    var host = document.getElementById("flowchart"), hs = [1, 5, 10, 60], syms = ["BTCUSDT", "ETHUSDT"];
    var best = {};
    if (of && HA.arr(of.summary)) {
      of.summary.forEach(function (r) {
        if (!HA.num(r.accuracy)) return;
        var k = r.symbol + "|" + r.horizon_s, v = r.accuracy > 1 ? r.accuracy : r.accuracy * 100;
        if (!best[k] || v > best[k][0]) best[k] = [v, r.model];
      });
    }
    if (!Object.keys(best).length) syms.forEach(function (s) { hs.forEach(function (h) { best[s + "|" + h] = M1[s][h]; }); });
    var colors = ["var(--c1)", "var(--c3)"];
    HA.groupBars(host, {
      title: "Directional accuracy of the best model by horizon",
      desc: "Percent of nonzero moves called correctly on test days.",
      groups: hs.map(function (h) { return h + " s"; }), xLabel: "Prediction horizon",
      series: syms.map(function (s, i) { return { label: s, color: colors[i], values: hs.map(function (h) { var b = best[s + "|" + h]; return b ? b[0] : null; }) }; }),
      yLabel: "Accuracy (%)", domain: [0, 90], labels: true, labelFmt: function (v) { return v.toFixed(1); }, tipFmt: function (v) { return v.toFixed(1) + "%"; },
      refLine: { v: 50, label: "coin flip" }
    });
    var rows = [];
    syms.forEach(function (s) { hs.forEach(function (h) { var b = best[s + "|" + h]; if (b) rows.push([s, h + " s", b[0].toFixed(1) + "%", b[1]]); }); });
    HA.dataTable(host, ["symbol", "horizon", "accuracy", "best model"], rows);
  }

  function hedgeChart(hd) {
    var host = document.getElementById("hedgechart"), methods = ["BS delta", "No-trade band", "Deep hedge"], costs = D1.costs, es = D1.es;
    if (hd && HA.arr(hd.table)) {
      var cs = {}, m = {};
      hd.table.forEach(function (r) {
        var lc = String(r.method).toLowerCase(), k = lc.indexOf("deep") >= 0 ? "Deep hedge" : lc.indexOf("band") >= 0 ? "No-trade band" : "BS delta";
        cs[r.cost_bps] = 1; (m[k] = m[k] || {})[r.cost_bps] = r.es95;
      });
      costs = Object.keys(cs).map(Number).sort(function (a, b) { return a - b; });
      es = {};
      methods.forEach(function (k) { es[k] = costs.map(function (c) { return m[k] ? m[k][c] : null; }); });
    }
    HA.groupBars(host, {
      title: "Tail loss by transaction cost", desc: "95 percent expected shortfall of hedging PnL in percent of spot. Lower is better.",
      groups: costs.map(function (c) { return c + " bps"; }), xLabel: "Transaction cost per unit traded",
      series: methods.map(function (k, i) { return { label: k, color: ["var(--cn)", "var(--c5)", "var(--c1)"][i], values: es[k] }; }),
      yLabel: "ES 95 (% of spot)", labels: true, labelFmt: function (v) { return v.toFixed(1); }, tipFmt: function (v) { return v.toFixed(3) + "% of spot"; }
    });
    HA.dataTable(host, ["cost"].concat(methods), costs.map(function (c, i) { return [c + " bps"].concat(methods.map(function (k) { return HA.fmt(es[k][i], 3); })); }));
  }

  function auditCharts(au) {
    /* The report quotes results/lookahead_audit.md. The lab shows the exported rows. */
    var s = AUDIT;
    var model = (au && au.model) || "qwen2.5:7b", cut = (au && au.cutoff) || "2024-01-01";
    var col = { before: "var(--c4)", after: "var(--c5)" };
    HA.hbar(document.getElementById("audit1"), {
      title: "Median price error", desc: "Median absolute log error of the recalled Bitcoin price.", xLabel: "Median abs log error", w: 440, left: 120, right: 70,
      rows: ["before", "after"].map(function (k) { return { label: k + " cutoff", value: s[k].median_abs_log_err, color: col[k], text: HA.fmt(s[k].median_abs_log_err, 3) }; })
    });
    HA.hbar(document.getElementById("audit2"), {
      title: "Next day direction hit rate", desc: "Share of correct up or down calls. 0.5 is a coin flip.", xLabel: "Hit rate", w: 440, left: 120, right: 70, domain: [0, 1],
      rows: ["before", "after"].map(function (k) { return { label: k + " cutoff", value: s[k].hit_rate, color: col[k], text: HA.fmt(s[k].hit_rate, 2) }; })
    });
    document.getElementById("audit2").appendChild(el("p", { "class": "small", text: "Model " + model + ". Stated cutoff " + cut + "." }));
  }

  function deskChart(dk) {
    var host = document.getElementById("deskchart"), t = (dk && dk.table) || DESK;
    var names = Object.keys(t).filter(function (k) { return HA.num(t[k].max_dd); });
    var colors = { "equal weight buy and hold": "var(--cn)", "forecast no risk layer": "var(--c2)", "forecast with risk layer": "var(--c3)", "agents (policy backend)": "var(--c1)" };
    HA.hbar(host, {
      title: "Maximum drawdown by strategy", desc: "Peak to trough loss of equity. Lower is better.", xLabel: "Max drawdown (%)", w: 760, left: 200, right: 190,
      xFmt: function (v) { return Math.round(v * 100) + "%"; },
      rows: names.map(function (k) {
        var r = t[k];
        return { label: k, value: r.max_dd, color: colors[k] || "var(--c4)", text: HA.pct(r.max_dd) + "  Sharpe " + HA.fmt(r.sharpe, 2),
          tip: [{ label: "max drawdown", value: HA.pct(r.max_dd) }, { label: "Sharpe", value: HA.fmt(r.sharpe, 2) }, { label: "annual return", value: HA.pct(r.ann_return) }] };
      })
    });
    HA.dataTable(host, ["strategy", "Sharpe", "annual return", "max drawdown"], names.map(function (k) { return [k, HA.fmt(t[k].sharpe, 2), HA.pct(t[k].ann_return), HA.pct(t[k].max_dd)]; }));
  }

  function links() {
    var host = document.getElementById("links");
    [["preregistration.md", "Preregistration with every claim"], ["v1_volatility.md", "V1 volatility forecasting"], ["v1c_desk_vol.md", "V1-c volatility inside the desk"],
     ["m1_orderflow.md", "M1 order flow"], ["d1_deep_hedging.md", "D1 deep hedging"], ["lookahead_audit.md", "Look-ahead audit"],
     ["desk_backtest_gru.md", "Agentic desk backtest"], ["kronos_vs_gru.md", "Kronos against ridge and a GRU"]].forEach(function (f) {
      host.appendChild(el("li", {}, [HA.resultLink(f[0], f[1])]));
    });
  }

  cards();
  links();
  Promise.all(["vol.json", "orderflow.json", "hedging.json", "audit.json", "desk.json"].map(load)).then(function (d) {
    volCharts(real(d[0]));
    flowChart(real(d[1]));
    hedgeChart(real(d[2]));
    auditCharts(real(d[3]));
    deskChart(real(d[4]));
  });
})();
