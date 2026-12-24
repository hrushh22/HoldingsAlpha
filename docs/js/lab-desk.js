/* Agentic desk replay: decisions as cards linked to the equity curve. */
(function () {
  "use strict";
  var el = HA.el;
  var CURVE_COLORS = { "equal weight buy and hold": "var(--cn)", "forecast no risk layer": "var(--c2)", "forecast with risk layer": "var(--c3)", "agents (policy backend)": "var(--c1)" };
  var EXTRA = ["var(--c4)", "var(--c5)"];

  function lab(host) {
    HA.data("desk.json").then(function (d) { build(host, d); }).catch(function (e) { HA.na(host, "Desk data is not available: " + e.message); });
  }
  function numOf(v) {
    if (HA.num(v)) return v;
    if (v && typeof v === "object") { var k = ["score", "view", "value", "weight", "z"].filter(function (x) { return HA.num(v[x]); })[0]; return k ? v[k] : null; }
    var n = parseFloat(v);
    return isFinite(n) ? n : null;
  }
  function short(s) { return String(s).replace(/USDT$/, ""); }

  /* Diverging horizontal bars for a {symbol: value} map. */
  function divBars(host, obj, o) {
    var keys = Object.keys(obj || {}).filter(function (k) { return HA.num(numOf(obj[k])); });
    if (!keys.length) { HA.na(host, o.empty || "No values at this bar."); return; }
    var vals = keys.map(function (k) { return numOf(obj[k]); });
    var m = o.max || Math.max(o.minMax || 0, Math.max.apply(null, vals.map(Math.abs))) || 1;
    var W = 360, rowH = 22, L = 44, G = 48, R = 48, H = keys.length * rowH + 22, half = (W - L - G - R) / 2, mid = L + G + half;
    var svg = HA.sv("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": o.label + ": " + keys.map(function (k, i) { return short(k) + " " + o.fmt(vals[i]); }).join(", ") });
    svg.appendChild(HA.sv("line", { "class": "axis", x1: mid, x2: mid, y1: 0, y2: keys.length * rowH }));
    keys.forEach(function (k, i) {
      var v = vals[i], y = i * rowH + 3, w = Math.abs(v) / m * half, x = v >= 0 ? mid : mid - w;
      svg.appendChild(HA.sv("text", { x: L - 6, y: y + 13, "text-anchor": "end", "font-size": 12, text: short(k) }));
      if (w > 0.2) svg.appendChild(HA.sv("rect", { x: x, y: y, width: Math.max(1, w), height: rowH - 7, rx: 3, style: "fill:" + (v >= 0 ? "var(--c1)" : "var(--c2)") }));
      svg.appendChild(HA.sv("text", { x: v >= 0 ? mid + w + 4 : mid - w - 4, y: y + 13, "text-anchor": v >= 0 ? "start" : "end", "font-size": 11, "class": "muted", text: o.fmt(v) }));
    });
    var y2 = keys.length * rowH + 16;
    svg.appendChild(HA.sv("text", { x: L + G, y: y2, "font-size": 11, "class": "muted", text: o.negLabel || "short" }));
    svg.appendChild(HA.sv("text", { x: W - R, y: y2, "font-size": 11, "class": "muted", "text-anchor": "end", text: o.posLabel || "long" }));
    host.appendChild(svg);
  }

  function chip(dec) {
    var d = String(dec || "n/a").toLowerCase(), cls = d.indexOf("veto") >= 0 ? "veto" : d.indexOf("scale") >= 0 ? "scale" : d.indexOf("approve") >= 0 ? "approve" : "";
    return el("span", { "class": "chip " + cls, text: d });
  }

  function decisionCards(host, x, compact) {
    HA.clear(host);
    var risk = x.risk || {}, ex = x.execution || {};
    var res = el("div", { "class": "dcard" }, [el("h4", { text: "Research views" })]);
    divBars(res, x.views, { label: "Research views", fmt: function (v) { return HA.fmt(v, 2); }, minMax: 0.25, negLabel: "bearish", posLabel: "bullish" });
    res.appendChild(el("p", { text: x.rationale ? String(x.rationale) : "No rationale recorded." }));
    var rk = el("div", { "class": "dcard" }, [el("h4", { text: "Risk" }), el("p", {}, [chip(risk.decision), "  scale " + (HA.num(risk.scale) ? risk.scale.toFixed(2) : "n/a")])]);
    if (risk.reason) rk.appendChild(el("p", { text: String(risk.reason) }));
    if (HA.arr(risk.notes)) { var ul = el("ul"); risk.notes.forEach(function (n) { ul.appendChild(el("li", { text: String(n) })); }); rk.appendChild(ul); }
    else rk.appendChild(el("p", { "class": "small", text: "No limit was hit by the proposal." }));
    var exe = el("div", { "class": "dcard" }, [el("h4", { text: "Execution" }),
      el("p", {}, [el("span", { "class": "chip", style: "background:var(--pend-bg)", text: String(ex.style || "n/a") }), "  expected cost " + (HA.num(ex.cost_bps) ? ex.cost_bps.toFixed(2) + " bps" : "n/a")])]);
    if (ex.reason) exe.appendChild(el("p", { text: String(ex.reason) }));
    var deck = el("div", { "class": "deck" }, [res, rk, exe]);
    if (!compact) {
      var tg = el("div", { "class": "dcard" }, [el("h4", { text: "Target weights after limits" })]);
      divBars(tg, x.target, { label: "Target weights", fmt: function (v) { return (v * 100).toFixed(1) + "%"; }, minMax: 0.05 });
      var gross = 0;
      Object.keys(x.target || {}).forEach(function (k) { var v = numOf(x.target[k]); if (HA.num(v)) gross += Math.abs(v); });
      tg.appendChild(el("p", { "class": "small", text: "Gross exposure " + (gross * 100).toFixed(1) + "% of equity." }));
      deck.appendChild(tg);
    }
    host.appendChild(deck);
  }

  function build(host, d) {
    HA.fixtureNote(host, d);
    if (d.window_note) host.appendChild(el("p", { "class": "note", text: String(d.window_note) }));
    var decs = HA.arr(d.decisions) ? d.decisions.slice().sort(function (a, b) { return HA.toMs(a.time) - HA.toMs(b.time); }) : [];
    var curves = d.curves || {}, dates = HA.arr(curves.dates) ? curves.dates.map(HA.toMs) : null;
    var names = Object.keys(curves).filter(function (k) { return k !== "dates" && HA.arr(curves[k]); });
    var marker = null, chartP = null;
    var eqHost = el("div");
    host.appendChild(eqHost);
    if (dates && names.length) {
      var win = decs.length ? [HA.toMs(decs[0].time), HA.toMs(decs[decs.length - 1].time)] : null;
      chartP = HA.lineChart(eqHost, {
        title: "Equity by strategy, start = 1", desc: "Backtest equity of each strategy. The shaded band is the window of the decisions below.",
        xs: dates, xType: "time", yLabel: "Equity (start = 1)", h: 320,
        series: names.map(function (k, i) { return { label: k, color: CURVE_COLORS[k] || EXTRA[i % 2], values: curves[k], width: k.indexOf("agents") === 0 ? 2.4 : 1.8 }; }),
        bands: win ? [{ from: win[0], to: Math.max(win[1], win[0] + 864e5), color: "var(--c1)", opacity: 0.12 }] : [],
        refs: [{ v: 1 }], tipFmt: function (v) { return v.toFixed(3); }
      });
      if (chartP) {
        marker = HA.sv("line", { x1: 0, x2: 0, y1: chartP.T, y2: chartP.T + chartP.ph, style: "stroke:var(--c1)", "stroke-width": 2 });
        chartP.g.appendChild(marker);
      }
    } else HA.na(eqHost, "Equity curves are not available.");
    if (d.table) {
      var t = d.table, ks = Object.keys(t);
      var best = ks.reduce(function (a, k) { return !a || (t[k].max_dd < t[a].max_dd) ? k : a; }, null);
      host.appendChild(HA.table(["strategy", "Sharpe", "annual return", "max drawdown", "NW t"], ks.map(function (k) {
        return { cells: [k, HA.fmt(t[k].sharpe, 2), HA.pct(t[k].ann_return), HA.pct(t[k].max_dd), HA.fmt(t[k].t, 2)], cls: k === best ? "best" : null };
      })));
      host.appendChild(el("p", { "class": "small", text: "The highlighted row has the smallest drawdown. Sharpe is negative for every forecast based strategy because no forecaster beats costs." }));
    }

    host.appendChild(el("h3", { text: "Decisions" }));
    if (!decs.length) { HA.na(host, "No decisions in the stored results."); } else {
      var prev = el("button", { type: "button", text: "\u25C0 Previous", "aria-label": "Previous decision" });
      var play = el("button", { type: "button", "class": "primary", text: "Play" });
      var next = el("button", { type: "button", text: "Next \u25B6", "aria-label": "Next decision" });
      var scrub = el("input", { type: "range", min: 0, max: decs.length - 1, value: 0, "aria-label": "Decision" });
      var lab2 = el("span", { "class": "clock", "aria-live": "polite" });
      host.appendChild(el("div", { "class": "player" }, [prev, play, next, scrub, lab2]));
      var tiles = el("div", { "class": "stats" }), cards = el("div"), zoomHost = el("div");
      host.appendChild(tiles);
      var times = decs.map(function (x) { return HA.toMs(x.time); });
      var zoom = null, zMark = null;
      if (decs.some(function (x) { return HA.num(x.equity); })) {
        zoom = HA.lineChart(zoomHost, {
          title: "Desk equity over the decisions", desc: "Equity in dollars at each decision. The vertical line is the decision shown below.",
          xs: times, xType: "time", yLabel: "Equity (USD)", h: 220, legend: false,
          series: [{ label: "equity", color: "var(--c1)", values: decs.map(function (x) { return x.equity; }) }],
          tipFmt: function (v) { return "$" + HA.int(v); }, xTip: function (v) { return HA.dateStr(v, true); },
          onHover: null
        });
        if (zoom) {
          zMark = HA.sv("line", { y1: zoom.T, y2: zoom.T + zoom.ph, style: "stroke:var(--c2)", "stroke-width": 2 });
          zoom.g.appendChild(zMark);
          zoom.svg.addEventListener("click", function (ev) {
            var pt = HA.svgPoint(zoom, ev);
            stopPlay(); show(HA.bisect(times, times[0] + (pt.x - zoom.L) / zoom.pw * (times[times.length - 1] - times[0])));
          });
          zoomHost.appendChild(el("p", { "class": "small", text: "Click the chart to jump to a decision." }));
        }
      }
      host.appendChild(zoomHost); host.appendChild(cards);
      var cur = 0, timer = null;
      var show = function (i) {
        cur = Math.max(0, Math.min(decs.length - 1, i));
        var x = decs[cur], ms = HA.toMs(x.time);
        scrub.value = cur;
        lab2.textContent = "Decision " + (cur + 1) + " of " + decs.length + ", " + String(x.time) + " UTC";
        HA.clear(tiles);
        [["Bar", HA.num(x.bar) ? String(x.bar) : "n/a"], ["Equity", HA.num(x.equity) ? "$" + HA.int(x.equity) : "n/a"],
         ["Drawdown", HA.num(x.drawdown) ? HA.pct(x.drawdown) : "n/a"], ["Risk decision", String((x.risk || {}).decision || "n/a")]].forEach(function (s) {
          if (s[0] === "Drawdown" && !HA.num(x.drawdown)) return;
          tiles.appendChild(el("div", { "class": "stat" }, [el("div", { "class": "k", text: s[0] }), el("div", { "class": "v", text: s[1] })]));
        });
        decisionCards(cards, x, false);
        if (marker && chartP && isFinite(ms)) { var px = chartP.X(ms); marker.setAttribute("x1", px); marker.setAttribute("x2", px); }
        if (zMark && zoom && isFinite(ms)) { var zx = zoom.X(ms); zMark.setAttribute("x1", zx); zMark.setAttribute("x2", zx); }
      };
      var stopPlay = function () { if (timer) { clearInterval(timer); timer = null; play.textContent = "Play"; } };
      prev.addEventListener("click", function () { stopPlay(); show(cur - 1); });
      next.addEventListener("click", function () { stopPlay(); show(cur + 1); });
      scrub.addEventListener("input", function () { stopPlay(); show(+scrub.value); });
      play.addEventListener("click", function () {
        if (timer) { stopPlay(); return; }
        if (cur >= decs.length - 1) show(0);
        play.textContent = "Pause";
        timer = setInterval(function () { if (cur >= decs.length - 1) stopPlay(); else show(cur + 1); }, 900);
      });
      document.addEventListener("labchange", function (e) { if (e.detail !== "desk") stopPlay(); });
      if (chartP) {
        chartP.svg.addEventListener("click", function (ev) {
          var pt = HA.svgPoint(chartP, ev), v = dates[0] + (pt.x - chartP.L) / chartP.pw * (dates[dates.length - 1] - dates[0]);
          if (v < times[0] - 2 * 864e5 || v > times[times.length - 1] + 2 * 864e5) return;
          stopPlay(); show(HA.bisect(times, v));
        });
        eqHost.appendChild(el("p", { "class": "small", text: "Click inside the shaded band to jump to the nearest decision." }));
      }
      show(0);
    }

    localSample(host, d);
    explainer(host);
  }

  function localSample(host, d) {
    var ll = d.llm_decisions, w = d.llm_window;
    if (!HA.arr(ll) && !w) return;
    host.appendChild(el("h3", { text: "Local model sample" }));
    host.appendChild(el("p", { text: "The same desk also ran with Qwen2.5 7B through Ollama on a laptop in place of the deterministic policy. Same tools and same hard limits." }));
    if (w) {
      host.appendChild(HA.table(["backend", "final equity", "fallbacks", "agent calls"], [
        ["deterministic policy", "$" + HA.int(w.policy_final), "0", HA.int(w.calls)],
        ["local model", "$" + HA.int(w.llm_final), HA.int(w.llm_fallbacks), HA.int(w.calls)]
      ]));
      host.appendChild(el("p", { "class": "small", text: "Over a window of " + HA.int(w.bars) + " bars. A fallback is a reply that was not usable JSON. It falls back to no view or full risk scaling so the desk stays inside its limits. The window is too short to rank the two." }));
    }
    if (HA.arr(ll)) {
      ll.forEach(function (x) {
        var box = el("div", { style: "margin-top:.8rem" });
        box.appendChild(el("p", { "class": "small", text: "Local model decision at " + String(x.time) + " UTC" + (HA.num(x.bar) ? ", bar " + x.bar : "") }));
        var c = el("div");
        decisionCards(c, x, true);
        box.appendChild(c);
        host.appendChild(box);
      });
    }
  }

  function explainer(host) {
    var box = el("div", { "class": "explain" });
    box.appendChild(el("h3", { text: "Why the agents cannot cheat or blow up" }));
    var ul = el("ul");
    [
      "Look-ahead safe tools. Each tool reads data up to the decision bar and nothing later. A unit test changes every later bar and checks that no tool output moves.",
      "No dates or prices in prompts. The audit shows the language model remembers price history. So prompts carry only features cut at the decision bar.",
      "Risk limits in code. A cap per name, a 20 percent volatility target, a gross cap and a drawdown breaker are applied after the agents decide. An agent can only lower risk.",
      "Safe fallbacks. A reply that does not parse becomes no view or full scaling. The limits hold either way.",
      "Paper only. In live mode each decision is written with its sha256 before the outcome exists and scored on the next bar. No order is ever sent."
    ].forEach(function (t) { ul.appendChild(el("li", { text: t })); });
    box.appendChild(ul);
    host.appendChild(box);
  }

  HA.labs = HA.labs || {};
  HA.labs.desk = lab;
})();
