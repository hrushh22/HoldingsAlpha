/* Order flow replay: ten minutes of the top of the book with the model's next second calls. */
(function () {
  "use strict";
  var el = HA.el;

  function lab(host) {
    HA.data("orderflow.json").then(function (d) { build(host, d); }).catch(function (e) { HA.na(host, "Order flow data is not available: " + e.message); });
  }

  function clock(start, sec) {
    var p = String(start || "00:00:00").split(":").map(Number), s = (p[0] || 0) * 3600 + (p[1] || 0) * 60 + (p[2] || 0) + Math.floor(sec);
    function z(n) { return (n < 10 ? "0" : "") + n; }
    return z(Math.floor(s / 3600) % 24) + ":" + z(Math.floor(s / 60) % 60) + ":" + z(s % 60);
  }

  function build(host, d) {
    HA.fixtureNote(host, d);
    var r = d.replay;
    if (!r || !HA.arr(r.t) || !HA.arr(r.mid)) { HA.na(host, "The replay is not available in the stored results."); summary(host, d); return; }
    var n = r.t.length, hasP = HA.arr(r.p_up) && HA.arr(r.p_down), hasMove = HA.arr(r.next_move);
    host.appendChild(el("p", { "class": "small", text: (r.symbol || "") + " on " + (r.date || "a test day") + " from " + (r.start_utc || "") + " UTC. " + (r.note || "") }));

    var play = el("button", { type: "button", "class": "primary", text: "Play", "aria-pressed": "false" });
    var reset = el("button", { type: "button", text: "Restart" });
    var speed = el("select", { id: "of-speed", "aria-label": "Speed" });
    [1, 2, 5, 10, 30].forEach(function (s) { speed.appendChild(el("option", { value: s, text: s + "x", selected: s === 5 ? "" : null })); });
    var scrub = el("input", { type: "range", min: 0, max: n - 1, value: 0, step: 1, "aria-label": "Position in the replay" });
    var clk = el("span", { "class": "clock" });
    host.appendChild(el("div", { "class": "player" }, [play, reset, el("label", { "for": "of-speed", "class": "small" }, ["Speed "]), speed, scrub, clk]));

    var grid = el("div", { "class": "flowgrid" }), left = el("div"), right = el("div");
    grid.appendChild(left); grid.appendChild(right); host.appendChild(grid);

    // mid price chart with played and future parts
    var xs = r.t.map(Number), mids = r.mid;
    var lo = Infinity, hi = -Infinity;
    mids.forEach(function (v) { if (HA.num(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); } });
    var dom = HA.niceDomain(lo, hi, 5);
    var p = HA.plot(left, {
      title: "Mid price", desc: "Mid price over the ten minute window. Dots mark the model's calls: filled when right, hollow when wrong.", h: 330, margin: { l: 70 },
      legend: [{ label: "mid price", color: "var(--c0)" }, { label: "call right", color: "var(--up)", kind: "dot" }, { label: "call wrong", color: "var(--down)", kind: "dot" }],
      x: { min: xs[0], max: xs[n - 1], label: "Time (UTC)", fmt: function (v) { return clock(r.start_utc, v).slice(0, 5 + (xs[n - 1] - xs[0] < 120 ? 3 : 0)); }, n: 6 },
      y: { min: dom[0], max: dom[1], label: "Mid (USDT)", fmt: function (v) { return v.toLocaleString("en-US", { maximumFractionDigits: 1 }); } }
    });
    var future = HA.sv("path", { d: HA.pathOf(xs, mids, p.X, p.Y), fill: "none", style: "stroke:var(--muted)", "stroke-width": 1.2, "stroke-opacity": 0.35 });
    var past = HA.sv("path", { d: "", fill: "none", style: "stroke:var(--c0)", "stroke-width": 1.8 });
    var dots = HA.sv("g"), cursor = HA.sv("line", { "class": "cross", y1: p.T, y2: p.T + p.ph });
    var head = HA.sv("circle", { r: 5, style: "fill:var(--c1);stroke:var(--bg);stroke-width:2" });
    p.g.appendChild(future); p.g.appendChild(past); p.g.appendChild(dots); p.top.appendChild(cursor); p.top.appendChild(head);
    var hit = HA.sv("rect", { x: p.L, y: p.T, width: p.pw, height: p.ph, fill: "transparent", style: "cursor:pointer;touch-action:pan-y" });
    p.top.appendChild(hit);
    hit.addEventListener("click", function (ev) { var pt = HA.svgPoint(p, ev); stop(); seek(HA.bisect(xs, xs[0] + (pt.x - p.L) / p.pw * (xs[n - 1] - xs[0]))); });
    hit.addEventListener("pointermove", function (ev) {
      var pt = HA.svgPoint(p, ev), j = HA.bisect(xs, xs[0] + (pt.x - p.L) / p.pw * (xs[n - 1] - xs[0]));
      HA.showTip(p, p.X(xs[j]), pt.y, clock(r.start_utc, xs[j] - xs[0]) + " UTC", [{ label: "mid", value: HA.num(mids[j]) ? mids[j].toFixed(2) : "n/a" }, { label: "click to jump here" }]);
    });
    hit.addEventListener("pointerleave", function () { HA.hideTip(p); });

    // side panel
    var qiM = meter("Queue imbalance", "ask heavy", "bid heavy");
    right.appendChild(qiM.node);
    right.appendChild(el("p", { "class": "small", style: "margin:.2rem 0", text: "Model call for the next second" }));
    var split = el("div", { "class": "split", role: "img", "aria-label": "Model probabilities" });
    var sUp = el("div", { style: "background:var(--up)" }), sFlat = el("div", { style: "background:var(--cn)" }), sDn = el("div", { style: "background:var(--down)" });
    split.appendChild(sUp); split.appendChild(sFlat); split.appendChild(sDn);
    right.appendChild(split);
    right.appendChild(el("p", { "class": "small", style: "margin:.2rem 0 .8rem", text: "Green is up, grey is no move, red is down." }));
    var callBox = el("div", { "class": "stats" });
    var callV = el("div", { "class": "v moveflag" }), realV = el("div", { "class": "v moveflag" });
    callBox.appendChild(el("div", { "class": "stat" }, [el("div", { "class": "k", text: "Model call" }), callV]));
    callBox.appendChild(el("div", { "class": "stat" }, [el("div", { "class": "k", text: "Realised next move" }), realV]));
    right.appendChild(callBox);
    var hitV = el("div", { "class": "v" }), hitK = el("div", { "class": "k" }), sprV = el("div", { "class": "v" }), ofiV = el("div", { "class": "v" });
    right.appendChild(el("div", { "class": "stats" }, [
      el("div", { "class": "stat" }, [el("div", { "class": "k", text: "Running hit rate" }), hitV, hitK]),
      el("div", { "class": "stat" }, [el("div", { "class": "k", text: "Spread (bps)" }), sprV]),
      el("div", { "class": "stat" }, [el("div", { "class": "k", text: "Order flow imbalance, 1 s" }), ofiV])
    ]));
    var live = el("p", { "class": "sr", "aria-live": "polite" });
    right.appendChild(live);

    // precompute calls and running hits
    var call = [], hits = [], calls = [];
    var h = 0, c = 0;
    for (var i = 0; i < n; i++) {
      var pu = hasP ? r.p_up[i] : null, pd = hasP ? r.p_down[i] : null, mv = hasMove ? r.next_move[i] : null;
      var cl = HA.num(pu) && HA.num(pd) ? (pu >= pd ? 1 : -1) : 0;
      call.push(cl);
      if (cl && HA.num(mv) && mv !== 0) { c += 1; if (Math.sign(mv) === cl) h += 1; }
      hits.push(h); calls.push(c);
    }

    var idx = 0, drawn = -1, playing = false, last = 0, acc = 0;
    var step = n > 1 ? (xs[n - 1] - xs[0]) / (n - 1) : 1;
    function addDot(j) {
      var mv = hasMove ? r.next_move[j] : null;
      if (!call[j] || !HA.num(mv) || mv === 0 || !HA.num(mids[j])) return;
      var ok = Math.sign(mv) === call[j];
      dots.appendChild(HA.sv("circle", { cx: p.X(xs[j]), cy: p.Y(mids[j]), r: 2.6, style: ok ? "fill:var(--up)" : "fill:var(--bg);stroke:var(--down);stroke-width:1.3" }));
    }
    function seek(j) {
      idx = Math.max(0, Math.min(n - 1, j));
      if (idx < drawn) { HA.clear(dots); drawn = -1; }
      for (var k = drawn + 1; k <= idx - 1; k++) addDot(k);
      drawn = Math.max(drawn, idx - 1);
      render();
    }
    function render() {
      var j = idx;
      past.setAttribute("d", HA.pathOf(xs.slice(0, j + 1), mids.slice(0, j + 1), p.X, p.Y));
      var px = p.X(xs[j]);
      cursor.setAttribute("x1", px); cursor.setAttribute("x2", px);
      if (HA.num(mids[j])) { head.setAttribute("cx", px); head.setAttribute("cy", p.Y(mids[j])); }
      scrub.value = j;
      clk.textContent = clock(r.start_utc, xs[j] - xs[0]) + " UTC";
      qiM.set(HA.arr(r.qi) ? r.qi[j] : null);
      var pu = hasP ? r.p_up[j] : null, pd = hasP ? r.p_down[j] : null;
      if (HA.num(pu) && HA.num(pd)) {
        var pf = Math.max(0, 1 - pu - pd);
        sUp.style.flexBasis = (pu * 100) + "%"; sFlat.style.flexBasis = (pf * 100) + "%"; sDn.style.flexBasis = (pd * 100) + "%";
        sUp.textContent = pu >= 0.12 ? "up " + Math.round(pu * 100) + "%" : ""; sDn.textContent = pd >= 0.12 ? "down " + Math.round(pd * 100) + "%" : ""; sFlat.textContent = pf >= 0.12 ? Math.round(pf * 100) + "%" : "";
        split.setAttribute("aria-label", "P(up) " + Math.round(pu * 100) + " percent, P(down) " + Math.round(pd * 100) + " percent");
      } else { sUp.style.flexBasis = "0"; sDn.style.flexBasis = "0"; sFlat.style.flexBasis = "100%"; sFlat.textContent = "n/a"; }
      flag(callV, call[j]);
      // the realised move of the call made one step earlier
      var prev = j > 0 && hasMove ? r.next_move[j - 1] : null;
      flag(realV, HA.num(prev) ? Math.sign(prev) : null, j > 0 && call[j - 1] && HA.num(prev) && prev !== 0 ? (Math.sign(prev) === call[j - 1] ? " hit" : " miss") : "");
      var hh = j > 0 ? hits[j - 1] : 0, cc = j > 0 ? calls[j - 1] : 0;
      hitV.textContent = cc ? (100 * hh / cc).toFixed(1) + "%" : "n/a";
      hitK.textContent = hh + " of " + cc + " nonzero moves";
      sprV.textContent = HA.arr(r.spread_bps) && HA.num(r.spread_bps[j]) ? r.spread_bps[j].toFixed(3) : "n/a";
      ofiV.textContent = HA.arr(r.ofi_1s) && HA.num(r.ofi_1s[j]) ? HA.fmt(r.ofi_1s[j], 1) : "n/a";
      if (!playing) live.textContent = clk.textContent + ". Call " + (call[j] > 0 ? "up" : call[j] < 0 ? "down" : "none") + ". Hit rate " + hitV.textContent + ".";
    }
    function flag(node, v, extra) {
      node.className = "v moveflag" + (v > 0 ? " up" : v < 0 ? " down" : "");
      node.textContent = (v > 0 ? "\u25B2 up" : v < 0 ? "\u25BC down" : v === 0 ? "no move" : "n/a") + (extra || "");
    }
    function meter(title, l, rgt) {
      var fill = el("div", { "class": "fill" }), val = el("span");
      var node = el("div", { "class": "meter" }, [
        el("div", { "class": "lab" }, [el("span", { text: title }), val]),
        el("div", { "class": "track", role: "meter", "aria-label": title, "aria-valuemin": -1, "aria-valuemax": 1 }, [fill, el("div", { "class": "mid" })]),
        el("div", { "class": "lab" }, [el("span", { text: "\u22121 " + l }), el("span", { text: rgt + " +1" })])
      ]);
      return {
        node: node, set: function (v) {
          if (!HA.num(v)) { fill.style.width = "0"; val.textContent = "n/a"; return; }
          var q = Math.max(-1, Math.min(1, v));
          fill.style.left = (q < 0 ? 50 + q * 50 : 50) + "%"; fill.style.width = Math.abs(q) * 50 + "%";
          fill.style.background = q >= 0 ? "var(--up)" : "var(--down)";
          val.textContent = HA.fmt(v, 2);
          node.querySelector(".track").setAttribute("aria-valuenow", q.toFixed(2));
        }
      };
    }
    function frame(ts) {
      if (!playing) return;
      if (!last) last = ts;
      acc += (ts - last) / 1000 * (+speed.value) / step;
      last = ts;
      if (acc >= 1) {
        var k = Math.floor(acc); acc -= k;
        if (idx + k >= n - 1) { seek(n - 1); stop(); return; }
        seek(idx + k);
      }
      requestAnimationFrame(frame);
    }
    function start() { if (idx >= n - 1) seek(0); playing = true; last = 0; acc = 0; play.textContent = "Pause"; play.setAttribute("aria-pressed", "true"); requestAnimationFrame(frame); }
    function stop() { playing = false; play.textContent = "Play"; play.setAttribute("aria-pressed", "false"); render(); }
    play.addEventListener("click", function () { if (playing) stop(); else start(); });
    reset.addEventListener("click", function () { seek(0); });
    scrub.addEventListener("input", function () { stop(); seek(+scrub.value); });
    document.addEventListener("labchange", function (e) { if (e.detail !== "flow" && playing) stop(); });
    document.addEventListener("visibilitychange", function () { if (document.hidden && playing) stop(); });
    seek(0);
    if (n) { var total = calls[n - 2] || 0; host.appendChild(el("p", { "class": "small", text: "Over the full window the model calls " + (total ? (100 * hits[n - 2] / total).toFixed(1) + "% of " + total + " nonzero moves right" : "no moves") + ". A call is the more likely of up and down. Seconds with no move are left out as in the study." })); }
    summary(host, d);
  }

  function summary(host, d) {
    host.appendChild(el("h3", { text: "Accuracy on all test days" }));
    var rows = d.summary;
    if (!HA.arr(rows)) { HA.na(host, "The accuracy summary is not available."); return; }
    var models = [], syms = [], hs = [], cell = {};
    rows.forEach(function (r) {
      if (models.indexOf(r.model) < 0) models.push(r.model);
      if (syms.indexOf(r.symbol) < 0) syms.push(r.symbol);
      if (hs.indexOf(r.horizon_s) < 0) hs.push(r.horizon_s);
      cell[r.symbol + "|" + r.horizon_s + "|" + r.model] = r.accuracy;
    });
    hs.sort(function (a, b) { return a - b; });
    var out = [];
    syms.forEach(function (s) {
      hs.forEach(function (h) {
        var vals = models.map(function (m) { return cell[s + "|" + h + "|" + m]; }), best = Math.max.apply(null, vals.filter(HA.num));
        var tr = [s, h + " s"].concat(vals.map(function (v) {
          if (!HA.num(v)) return "n/a";
          var t = (v > 1 ? v : v * 100).toFixed(1);
          return v === best ? el("strong", { text: t }) : t;
        }));
        out.push(tr);
      });
    });
    host.appendChild(HA.table(["symbol", "horizon"].concat(models), out));
    host.appendChild(el("p", { "class": "small", text: "Directional accuracy in percent excluding zero moves. The best model in each row is in heavier type." }));
    var tr = d.tradability;
    if (HA.arr(tr)) {
      host.appendChild(el("h3", { text: "Tradability after fees" }));
      host.appendChild(HA.table(["symbol", "horizon", "rule", "trades", "gross bps per trade", "net bps per trade", "fill rate"], tr.map(function (x) {
        return [x.symbol, x.horizon_s + " s", x.rule, HA.int(x.trades), HA.fmt(x.gross_bps, 2), HA.fmt(x.net_bps, 2), HA.num(x.fill_rate) ? x.fill_rate.toFixed(1) + "%" : "taker"];
      })));
      host.appendChild(el("p", { "class": "small", text: "Taker pays 4 bps per side. Maker pays 2 bps to enter and 4 bps to exit and fills only when a later trade prints through the order. Every row loses money after fees." }));
    }
  }

  HA.labs = HA.labs || {};
  HA.labs.flow = lab;
})();
