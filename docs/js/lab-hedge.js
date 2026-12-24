/* Deep hedging simulator. Heston paths by full truncation Euler with a seeded RNG, then three hedgers:
   Black-Scholes delta, a Whalley-Wilmott no-trade band and the exported MLP policy.
   Features and PnL follow src/holdingsalpha/hedging/deep.py and benchmarks.py. */
(function () {
  "use strict";
  var el = HA.el;
  var METHODS = [
    { key: "bs", label: "BS delta", color: "var(--cn)" },
    { key: "band", label: "No-trade band", color: "var(--c5)" },
    { key: "deep", label: "Deep hedge", color: "var(--c1)" }
  ];
  var N_MANY = 2000, CHUNK = 100, ALPHA = 0.95;

  function methodKey(name) {
    var s = String(name).toLowerCase();
    if (s.indexOf("deep") >= 0) return "deep";
    if (s.indexOf("band") >= 0) return "band";
    return "bs";
  }
  function methodLabel(name) { var k = methodKey(name); for (var i = 0; i < METHODS.length; i++) if (METHODS[i].key === k) return METHODS[i].label; return name; }

  /* ---------- maths ---------- */
  function erfc(x) {
    var z = Math.abs(x), t = 1 / (1 + 0.5 * z);
    var r = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
      t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
    return x >= 0 ? r : 2 - r;
  }
  function ncdf(x) { return 0.5 * erfc(-x / Math.SQRT2); }
  function npdf(x) { return Math.exp(-0.5 * x * x) / Math.sqrt(2 * Math.PI); }
  function d1(S, K, sig, tau) { var v = sig * Math.sqrt(tau); return (Math.log(S / K) + 0.5 * v * v) / v; }
  function bsDelta(S, K, sig, tau) { return ncdf(d1(S, K, sig, tau)); }
  function bsGamma(S, K, sig, tau) { return npdf(d1(S, K, sig, tau)) / (S * sig * Math.sqrt(tau)); }
  function bsPrice(S, K, sig, tau) { var a = d1(S, K, sig, tau); return S * ncdf(a) - K * ncdf(a - sig * Math.sqrt(tau)); }

  /* mulberry32 uniforms with polar Box-Muller normals */
  function rng(seed) {
    var a = (seed >>> 0) || 1, spare = null;
    function u() {
      a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    }
    return function normal() {
      if (spare !== null) { var s = spare; spare = null; return s; }
      var r, x, y;
      do { x = 2 * u() - 1; y = 2 * u() - 1; r = x * x + y * y; } while (r >= 1 || r === 0);
      var f = Math.sqrt(-2 * Math.log(r) / r);
      spare = y * f;
      return x * f;
    };
  }

  /* ---------- policy ---------- */
  function keyFor(obj, cost) {
    if (!obj) return null;
    var ks = Object.keys(obj);
    for (var i = 0; i < ks.length; i++) if (Number(ks[i]) === Number(cost)) return ks[i];
    return null;
  }
  function compile(layers, nIn) {
    var out = [], d = nIn;
    for (var li = 0; li < layers.length; li++) {
      var L = layers[li], W = L.W || L.w || L.weight, b = L.b || L.bias;
      if (!HA.arr(W) || !HA.arr(b)) throw new Error("layer " + li + " has no weights");
      var nOut = b.length, flat = new Float64Array(nOut * d), o, j;
      if (W.length === nOut && W[0].length === d) { for (o = 0; o < nOut; o++) for (j = 0; j < d; j++) flat[o * d + j] = W[o][j]; }
      else if (W.length === d && W[0].length === nOut) { for (j = 0; j < d; j++) for (o = 0; o < nOut; o++) flat[o * d + j] = W[j][o]; }
      else throw new Error("layer " + li + " shape does not match");
      out.push({ W: flat, b: Float64Array.from(b), nIn: d, nOut: nOut, act: String(L.act || L.activation || "none").toLowerCase(), buf: new Float64Array(nOut) });
      d = nOut;
    }
    return out;
  }
  /* h = act(W h + b) per layer. silu(z) = z / (1 + exp(-z)). The last layer is linear. */
  function forward(net, x) {
    var h = x;
    for (var li = 0; li < net.length; li++) {
      var L = net[li], W = L.W, y = L.buf, n = L.nIn;
      for (var o = 0; o < L.nOut; o++) {
        var s = L.b[o], base = o * n;
        for (var j = 0; j < n; j++) s += W[base + j] * h[j];
        if (L.act === "silu" || L.act === "swish") s = s / (1 + Math.exp(-s));
        else if (L.act === "relu") s = s > 0 ? s : 0;
        else if (L.act === "tanh") s = Math.tanh(s);
        y[o] = s;
      }
      h = y;
    }
    return h[0];
  }
  /* test_vectors give the raw network output y for input x. */
  function checkPolicy(pol) {
    var tv = pol && pol.test_vectors, total = 0, ok = 0, worst = 0;
    if (!tv) return { total: 0, ok: 0, worst: 0 };
    Object.keys(tv).forEach(function (c) {
      var k = keyFor(pol.layers, c);
      if (!HA.arr(tv[c])) return;
      var net = null;
      try { if (k) net = compile(pol.layers[k], (tv[c][0].x || []).length); } catch (e) { net = null; }
      tv[c].forEach(function (v) {
        total += 1;
        if (!net) return;
        var y = Array.isArray(v.y) ? v.y[0] : v.y, e = Math.abs(forward(net, Float64Array.from(v.x)) - y);
        worst = Math.max(worst, e);
        if (e <= 1e-9 + 1e-7 * Math.abs(y)) ok += 1;
      });
    });
    return { total: total, ok: ok, worst: worst };
  }

  /* ---------- world ---------- */
  function world(d) {
    var h = d.heston || {}, n = d.steps || d.days || 30;
    var dt = d.dt || (d.days || 30) / 365 / n, S0 = d.s0 || 1, K = d.strike || S0;
    return {
      kappa: h.kappa, theta: h.theta, xi: h.xi, rho: h.rho, v0: h.v0,
      S0: S0, K: K, n: n, dt: dt, T: n * dt, sub: d.substeps || 4,
      sigma: d.bs_vol, lam: Math.pow(0.5, 1 / (d.rv_halflife_steps || 5)),
      premium: HA.num(d.premium) ? d.premium : bsPrice(S0, K, d.bs_vol, n * dt),
      premiumIsBs: !HA.num(d.premium), bandS0: d.band_s0 || 100
    };
  }
  function simPath(w, normal, S, V) {
    var h = w.dt / w.sub, x = Math.log(w.S0), v = w.v0, rc = Math.sqrt(1 - w.rho * w.rho);
    S[0] = w.S0; V[0] = v;
    for (var t = 0; t < w.n; t++) {
      for (var k = 0; k < w.sub; k++) {
        var z1 = normal(), z2 = w.rho * z1 + rc * normal(), vp = v > 0 ? v : 0, sq = Math.sqrt(vp * h);
        x += -0.5 * vp * h + sq * z1;
        v += w.kappa * (w.theta - vp) * h + w.xi * sq * z2;
      }
      S[t + 1] = Math.exp(x); V[t + 1] = v > 0 ? v : 0;
    }
  }
  function step(r, prev, next, s, ds, cost) {
    var tr = Math.abs(next - prev), c = cost * tr * s;
    r.pnl += next * ds - c; r.paid += c; r.turn += tr;
    if (r.pos) r.pos.push(next);
  }
  /* Hedge one path with all three methods. PnL and cost come back in percent of the initial spot. */
  function hedge(w, S, cost, band, net, keep) {
    var n = w.n, sig = w.sigma, K = w.K, sqT = Math.sqrt(w.T), x = new Float64Array(5);
    var pBs = 0, pBand = 0, pDeep = 0, res = {}, rv = sig * sig;
    METHODS.forEach(function (m) { res[m.key] = { pnl: w.premium, turn: 0, paid: 0, pos: keep ? [] : null }; });
    for (var t = 0; t < n; t++) {
      var s = S[t], tau = (n - t) * w.dt, dl = bsDelta(s, K, sig, tau), ds = S[t + 1] - s;
      if (t > 0) { var r = Math.log(S[t] / S[t - 1]); rv = w.lam * rv + (1 - w.lam) * r * r / w.dt; }
      /* The band width is not scale free. Its scale was tuned with spot starting at 100 so S and Gamma are taken in those units. */
      var u = w.bandS0 / w.S0, g = bsGamma(s, K, sig, tau) / u, hw = band * Math.cbrt(cost * s * u * g * g);
      var nband = Math.min(Math.max(pBand, dl - hw), dl + hw), nd = dl;
      if (net) {
        x[0] = Math.log(s / K) / (sig * sqT); x[1] = tau / w.T; x[2] = pDeep; x[3] = Math.sqrt(rv) / sig - 1; x[4] = dl;
        nd = dl + forward(net, x);
      }
      step(res.bs, pBs, dl, s, ds, cost); pBs = dl;
      step(res.band, pBand, nband, s, ds, cost); pBand = nband;
      step(res.deep, pDeep, nd, s, ds, cost); pDeep = nd;
    }
    var sT = S[n], pay = Math.max(sT - K, 0), k = 100 / w.S0;
    [["bs", pBs], ["band", pBand], ["deep", pDeep]].forEach(function (e) {
      var q = res[e[0]], c = cost * Math.abs(e[1]) * sT;
      q.pnl -= c + pay; q.paid += c; q.turn += Math.abs(e[1]);
      q.pnl *= k; q.paid *= k;
    });
    return res;
  }
  function es(pnl, alpha) {
    var loss = Array.prototype.map.call(pnl, function (v) { return -v; }).sort(function (a, b) { return b - a; });
    var k = Math.max(1, Math.ceil((1 - alpha) * loss.length - 1e-9)), s = 0;
    for (var i = 0; i < k; i++) s += loss[i];
    return s / k;
  }
  function moments(a) {
    var m = 0, v = 0, i;
    for (i = 0; i < a.length; i++) m += a[i];
    m /= a.length;
    for (i = 0; i < a.length; i++) v += (a[i] - m) * (a[i] - m);
    return { mean: m, std: Math.sqrt(v / Math.max(1, a.length - 1)) };
  }

  /* ---------- UI ---------- */
  function lab(host) {
    HA.data("hedging.json").then(function (d) { build(host, d); }).catch(function (e) { HA.na(host, "Hedging data is not available: " + e.message); });
  }

  function build(host, d) {
    HA.fixtureNote(host, d);
    var w = world(d);
    if (![w.kappa, w.theta, w.xi, w.rho, w.v0, w.sigma].every(HA.num)) { HA.na(host, "The Heston parameters are missing from the stored results."); return; }
    var costs = HA.arr(d.costs_bps) ? d.costs_bps : [0, 2, 5, 10];
    var pol = d.policy || {}, chk = checkPolicy(pol);
    var state = { cost: costs.indexOf(5) >= 0 ? 5 : costs[0], seed: 13, view: "one" };

    var passed = chk.total > 0 && chk.ok === chk.total;
    var badge = el("span", { "class": "badge " + (passed ? "ok" : "fail"), role: "status",
      title: chk.total ? "Largest absolute difference " + chk.worst.toExponential(2) : "" });
    badge.textContent = !chk.total ? "Policy check not available" : passed ? "\u2713 Policy check passed: " + chk.ok + " of " + chk.total + " test vectors" : "\u2717 Policy check failed: " + chk.ok + " of " + chk.total + " test vectors";
    host.appendChild(el("p", {}, [badge, " ", el("span", { "class": "small", text: "On load the page runs the network on the exported test vectors and compares the outputs." })]));

    var seg = el("div", { "class": "seg", role: "group", "aria-label": "Transaction cost" });
    costs.forEach(function (c) {
      var b = el("button", { type: "button", "aria-pressed": c === state.cost ? "true" : "false", text: c + " bps" });
      b.addEventListener("click", function () {
        state.cost = c;
        Array.prototype.forEach.call(seg.children, function (x) { x.setAttribute("aria-pressed", x === b ? "true" : "false"); });
        run();
      });
      seg.appendChild(b);
    });
    var seed = el("input", { type: "number", id: "h-seed", min: 1, max: 999999, value: state.seed });
    var dice = el("button", { type: "button", text: "New seed" });
    var one = el("button", { type: "button", "class": "primary", text: "Simulate 1 path" });
    var many = el("button", { type: "button", text: "Simulate " + N_MANY.toLocaleString("en-US") + " paths" });
    host.appendChild(el("div", { "class": "controls" }, [
      el("label", {}, ["Cost per unit traded", seg]), el("label", { "for": "h-seed" }, ["Seed", seed]), dice, one, many
    ]));
    var prog = el("div", { "class": "progress", hidden: "" }, [el("i")]);
    var status = el("p", { "class": "small", "aria-live": "polite" });
    var out = el("div"), stored = el("div");
    host.appendChild(prog); host.appendChild(status); host.appendChild(out); host.appendChild(stored);
    explainer(host, d, w);

    seed.addEventListener("change", function () { state.seed = Math.max(1, Math.round(+seed.value || 1)); seed.value = state.seed; run(); });
    dice.addEventListener("click", function () { state.seed = 1 + Math.floor(Math.random() * 999998); seed.value = state.seed; run(); });
    one.addEventListener("click", function () { setView("one"); run(); });
    many.addEventListener("click", function () { setView("many"); run(); });
    function setView(v) { state.view = v; one.className = v === "one" ? "primary" : ""; many.className = v === "many" ? "primary" : ""; }

    function policyNet() {
      var k = keyFor(pol.layers, state.cost);
      if (!k) return null;
      try { return compile(pol.layers[k], 5); } catch (e) { return null; }
    }
    function bandScale() { var k = keyFor(d.band_width, state.cost); return k ? +d.band_width[k] : 0; }

    var token = 0;
    function run() {
      token += 1;
      var my = token, net = policyNet(), cost = state.cost / 1e4, band = bandScale();
      var netNote = net ? "" : " The policy for this cost is missing so the deep hedge falls back to delta.";
      storedTable(stored, d, state.cost);
      if (state.view === "one") {
        var S = new Float64Array(w.n + 1), V = new Float64Array(w.n + 1);
        simPath(w, rng(state.seed), S, V);
        var r = hedge(w, S, cost, band, net, true);
        prog.hidden = true; many.disabled = false;
        status.textContent = "One path with seed " + state.seed + " at " + state.cost + " bps. It is the first path of the " + N_MANY.toLocaleString("en-US") + " path run with the same seed." + netNote;
        drawOne(out, w, S, V, r);
        return;
      }
      var normal = rng(state.seed), S2 = new Float64Array(w.n + 1), V2 = new Float64Array(w.n + 1);
      var acc = {};
      METHODS.forEach(function (m) { acc[m.key] = { pnl: new Float64Array(N_MANY), turn: 0, paid: 0 }; });
      var i = 0, t0 = performance.now();
      prog.hidden = false; many.disabled = true;
      (function chunk() {
        if (my !== token) return;
        var end = Math.min(N_MANY, i + CHUNK);
        for (; i < end; i++) {
          simPath(w, normal, S2, V2);
          var r2 = hedge(w, S2, cost, band, net, false);
          for (var j = 0; j < METHODS.length; j++) { var k = METHODS[j].key; acc[k].pnl[i] = r2[k].pnl; acc[k].turn += r2[k].turn; acc[k].paid += r2[k].paid; }
        }
        prog.firstChild.style.width = (100 * i / N_MANY).toFixed(0) + "%";
        status.textContent = "Simulating and hedging " + i.toLocaleString("en-US") + " of " + N_MANY.toLocaleString("en-US") + " paths.";
        if (i < N_MANY) { requestAnimationFrame(chunk); return; }
        many.disabled = false; prog.hidden = true;
        status.textContent = N_MANY.toLocaleString("en-US") + " paths with seed " + state.seed + " at " + state.cost + " bps in " + ((performance.now() - t0) / 1000).toFixed(1) + " s." + netNote;
        drawMany(out, acc);
      })();
    }
    run();
  }

  function drawOne(out, w, S, V, r) {
    HA.clear(out);
    var k = 100 / w.S0, days = [];
    for (var t = 0; t <= w.n; t++) days.push(t);
    var tiles = el("div", { "class": "stats" });
    METHODS.forEach(function (m) {
      tiles.appendChild(el("div", { "class": "stat", style: "border-left:4px solid " + m.color }, [
        el("div", { "class": "k", text: m.label + " PnL" }), el("div", { "class": "v", text: HA.fmt(r[m.key].pnl, 2) + "%" }),
        el("div", { "class": "k", text: "turnover " + HA.fmt(r[m.key].turn, 2) + ", cost " + HA.fmt(r[m.key].paid, 3) + "%" })
      ]));
    });
    tiles.appendChild(el("div", { "class": "stat" }, [el("div", { "class": "k", text: "Spot at expiry" }), el("div", { "class": "v", text: HA.fmt(S[w.n] * k, 1) }),
      el("div", { "class": "k", text: "strike " + HA.fmt(w.K * k, 0) + ", premium " + HA.fmt(w.premium * k, 2) })]));
    out.appendChild(tiles);
    var g = el("div", { "class": "grid2" }), a = el("div"), b = el("div");
    g.appendChild(a); g.appendChild(b); out.appendChild(g);
    var dayTip = function (v) { return "Day " + v; };
    HA.lineChart(a, {
      title: "Price path", desc: "Simulated spot by day with the strike as a dashed line.", xs: days, xLabel: "Day", yLabel: "Spot (start = 100)", w: 460, h: 300, legend: false,
      series: [{ label: "Spot", color: "var(--c0)", values: Array.prototype.map.call(S, function (v) { return v * k; }) }],
      refs: [{ v: w.K * k, label: "strike" }], tipFmt: function (v) { return v.toFixed(2); }, xTip: dayTip
    });
    HA.lineChart(a, {
      title: "Instant volatility", desc: "Square root of the simulated Heston variance, annualised.", xs: days, xLabel: "Day", yLabel: "Vol (%)", w: 460, h: 190, legend: false, zero: true,
      series: [{ label: "Vol", color: "var(--c4)", width: 1.5, values: Array.prototype.map.call(V, function (v) { return 100 * Math.sqrt(v); }) }],
      tipFmt: function (v) { return v.toFixed(1) + "%"; }, xTip: dayTip
    });
    HA.lineChart(b, {
      title: "Hedge position", desc: "Units of the underlying held over each day by each method.", xs: days.slice(0, w.n), xMax: w.n, xLabel: "Day", yLabel: "Units held", w: 460, h: 520, zero: true,
      series: METHODS.map(function (m) { return { label: m.label, color: m.color, values: r[m.key].pos, step: { end: w.n }, width: m.key === "deep" ? 2.4 : 2 }; }),
      tipFmt: function (v) { return v.toFixed(3); }, xTip: function (v) { return "Held from day " + v + " to " + (v + 1); }
    });
  }

  function drawMany(out, acc) {
    HA.clear(out);
    var stats = {}, pooled = [];
    METHODS.forEach(function (m) {
      var a = acc[m.key].pnl, mo = moments(a);
      stats[m.key] = { mean: mo.mean, std: mo.std, es: es(a, ALPHA), turn: acc[m.key].turn / a.length, paid: acc[m.key].paid / a.length };
      Array.prototype.push.apply(pooled, Array.prototype.slice.call(a));
    });
    pooled.sort(function (x, y) { return x - y; });
    var lo = pooled[Math.floor(pooled.length * 0.003)], hi = pooled[Math.floor(pooled.length * 0.997)];
    var nb = 44, bw = (hi - lo) / nb || 1, edges = [], counts = {}, i;
    for (i = 0; i <= nb; i++) edges.push(lo + i * bw);
    METHODS.forEach(function (m) {
      var c = [], a = acc[m.key].pnl;
      for (i = 0; i < nb; i++) c.push(0);
      for (var j = 0; j < a.length; j++) { var q = Math.floor((a[j] - lo) / bw); c[q < 0 ? 0 : q >= nb ? nb - 1 : q] += 1; }
      counts[m.key] = c.map(function (v) { return 100 * v / a.length; });
    });
    var bestEs = Math.min.apply(null, METHODS.map(function (m) { return stats[m.key].es; }));
    var tiles = el("div", { "class": "stats" });
    METHODS.forEach(function (m) {
      tiles.appendChild(el("div", { "class": "stat", style: "border-left:4px solid " + m.color + (stats[m.key].es === bestEs ? ";outline:2px solid var(--up)" : "") }, [
        el("div", { "class": "k", text: m.label + " ES 95" }), el("div", { "class": "v", text: HA.fmt(stats[m.key].es, 2) + "%" }),
        el("div", { "class": "k", text: "mean " + HA.fmt(stats[m.key].mean, 2) + ", sd " + HA.fmt(stats[m.key].std, 2) })
      ]));
    });
    out.appendChild(tiles);
    var ymax = 0;
    METHODS.forEach(function (m) { counts[m.key].forEach(function (v) { if (v > ymax) ymax = v; }); });
    var dom = HA.niceDomain(0, ymax, 5, true);
    var p = HA.plot(out, {
      title: "Hedging PnL over " + N_MANY.toLocaleString("en-US") + " paths", desc: "Outline histograms per method. Dashed lines mark minus the 95 percent expected shortfall.",
      legend: METHODS.map(function (m) { return { label: m.label, color: m.color, kind: "box" }; }).concat([{ label: "dashed: minus ES 95", color: "var(--muted)", kind: "dash" }]),
      h: 340, x: { min: lo, max: hi, label: "PnL at expiry (% of initial spot), left is worse" }, y: { min: dom[0], max: dom[1], label: "Share of paths (%)" }
    });
    METHODS.forEach(function (m) {
      var d = "M" + p.X(lo).toFixed(1) + " " + p.Y(0).toFixed(1);
      counts[m.key].forEach(function (v, q) { d += "L" + p.X(edges[q]).toFixed(1) + " " + p.Y(v).toFixed(1) + "H" + p.X(edges[q + 1]).toFixed(1); });
      d += "L" + p.X(hi).toFixed(1) + " " + p.Y(0).toFixed(1);
      p.g.appendChild(HA.sv("path", { d: d, style: "fill:" + m.color + ";stroke:" + m.color, "fill-opacity": 0.08, "stroke-width": m.key === "deep" ? 2.2 : 1.8, "stroke-linejoin": "round" }));
      var ex = p.X(Math.max(lo, -stats[m.key].es));
      p.g.appendChild(HA.sv("line", { x1: ex, x2: ex, y1: p.T, y2: p.T + p.ph, style: "stroke:" + m.color, "stroke-width": 1.5, "stroke-dasharray": "5 4" }));
    });
    var cross = HA.sv("line", { "class": "cross", y1: p.T, y2: p.T + p.ph, visibility: "hidden" });
    var hit = HA.sv("rect", { x: p.L, y: p.T, width: p.pw, height: p.ph, fill: "transparent", style: "touch-action:pan-y" });
    p.top.appendChild(cross); p.top.appendChild(hit);
    function move(ev) {
      var pt = HA.svgPoint(p, ev), q = Math.max(0, Math.min(nb - 1, Math.floor((pt.x - p.L) / p.pw * nb)));
      var cx = p.X(edges[q] + bw / 2);
      cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
      HA.showTip(p, cx, pt.y, "PnL " + HA.fmt(edges[q], 2) + " to " + HA.fmt(edges[q + 1], 2) + "%", METHODS.map(function (m) { return { color: m.color, label: m.label, value: counts[m.key][q].toFixed(1) + "% of paths" }; }));
    }
    hit.addEventListener("pointermove", move); hit.addEventListener("pointerdown", move);
    hit.addEventListener("pointerleave", function () { cross.setAttribute("visibility", "hidden"); HA.hideTip(p); });
    out.appendChild(HA.table(["method", "mean PnL", "std", "ES 95", "turnover", "cost paid"], METHODS.map(function (m) {
      var s = stats[m.key];
      return { cells: [m.label, HA.fmt(s.mean, 3), HA.fmt(s.std, 3), HA.fmt(s.es, 3), HA.fmt(s.turn, 3), HA.fmt(s.paid, 4)], cls: s.es === bestEs ? "best" : null };
    })));
    out.appendChild(el("p", { "class": "small", text: "Units are percent of the initial spot. ES 95 is the mean loss over the worst 5 percent of paths. The highlighted row has the smallest tail loss. Two thousand paths give a noisy estimate. The stored results use 100,000 held out paths." }));
  }

  function storedTable(host, d, cost) {
    HA.clear(host);
    host.appendChild(el("h3", { text: "Stored results at " + cost + " bps on 100,000 held out paths" }));
    var rows = (d.table || []).filter(function (r) { return Number(r.cost_bps) === Number(cost) && HA.num(r.es95); });
    if (!rows.length) { HA.na(host, "No stored results for this cost."); return; }
    var best = Math.min.apply(null, rows.map(function (r) { return r.es95; }));
    host.appendChild(HA.table(["method", "mean PnL", "std", "ES 95", "turnover"], rows.map(function (r) {
      return { cells: [methodLabel(r.method), HA.fmt(r.mean, 3), HA.fmt(r.std, 3), HA.fmt(r.es95, 3), HA.fmt(r.turnover, 3)], cls: r.es95 === best ? "best" : null };
    })));
  }

  function explainer(host, d, w) {
    var h = d.heston || {}, inputs = (d.policy && d.policy.inputs) || [], k = 100 / w.S0;
    var box = el("div", { "class": "explain" });
    box.appendChild(el("h3", { text: "How the simulator works" }));
    var ul = el("ul");
    [
      "Heston world calibrated to a stored Deribit surface: kappa " + HA.fmt(h.kappa, 3) + ", theta " + HA.fmt(h.theta, 4) + ", xi " + HA.fmt(h.xi, 3) + ", rho " + HA.fmt(h.rho, 3) + ", v0 " + HA.fmt(h.v0, 4) + ".",
      "Paths use a full truncation Euler scheme with " + w.sub + " steps a day and a seeded generator. The study used the Andersen QE scheme so small gaps to the stored numbers are expected.",
      "The option is a " + w.n + " day at the money call. Its premium is " + HA.fmt(w.premium * k, 3) + " percent of spot" + (w.premiumIsBs ? " from Black-Scholes at the Heston 30 day vol. That is within 0.001 of the Heston price used in the study." : ".") + " It is hedged once a day. Costs apply to every trade including the opening trade and the unwind at expiry.",
      "BS delta uses a fixed vol of " + HA.fmt(100 * w.sigma, 2) + " percent. The no-trade band trades back to the nearest edge of delta plus or minus a Whalley-Wilmott width.",
      "The neural policy is an MLP with three hidden layers of 64 trained to minimise the 95 percent CVaR. Its output is added to the BS delta with no clamp."
    ].forEach(function (t) { ul.appendChild(el("li", { text: t })); });
    box.appendChild(ul);
    if (inputs.length) {
      box.appendChild(el("p", { text: "Policy inputs as exported:" }));
      var ol = el("ol");
      inputs.forEach(function (s) { ol.appendChild(el("li", {}, [el("span", { "class": "mono", text: String(s) })])); });
      box.appendChild(ol);
    }
    host.appendChild(box);
  }

  HA.labs = HA.labs || {};
  HA.labs.hedge = lab;
  HA.hedgeCore = { rng: rng, compile: compile, forward: forward, checkPolicy: checkPolicy, world: world, simPath: simPath, hedge: hedge, es: es, ncdf: ncdf, methodLabel: methodLabel };
})();
