/* Shared helpers for the HoldingsAlpha site: DOM, data loading, formatting, theme and small SVG charts.
   Colours come from CSS variables so light and dark need no redraw. Legends are HTML above the plot. */
(function (root) {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var REPO = "https://github.com/hrushh22/HoldingsAlpha";
  var cache = {};

  function el(tag, attrs, kids) {
    var n = document.createElement(tag);
    setAttrs(n, attrs);
    (kids || []).forEach(function (c) { if (c != null) n.appendChild(typeof c === "string" ? document.createTextNode(c) : c); });
    return n;
  }
  function sv(tag, attrs, kids) {
    var n = document.createElementNS(NS, tag);
    setAttrs(n, attrs);
    (kids || []).forEach(function (c) { if (c != null) n.appendChild(c); });
    return n;
  }
  function setAttrs(n, attrs) {
    Object.keys(attrs || {}).forEach(function (k) {
      var v = attrs[k];
      if (v === undefined || v === null) return;
      if (k === "text") n.textContent = v;
      else if (k === "html") n.innerHTML = v;
      else n.setAttribute(k, v);
    });
  }
  function clear(n) { while (n.firstChild) n.removeChild(n.firstChild); return n; }
  function $(s, r) { return (r || document).querySelector(s); }

  function getJSON(path) {
    if (!cache[path]) {
      cache[path] = fetch(path).then(function (r) {
        if (!r.ok) throw new Error(path + " returned HTTP " + r.status);
        return r.json();
      });
    }
    return cache[path];
  }
  function data(name) { return getJSON("data/" + name); }

  function na(host, msg) {
    host.appendChild(el("p", { "class": "na", text: msg || "Not available in the stored results." }));
  }
  function num(v) { return typeof v === "number" && isFinite(v); }
  function arr(v) { return Array.isArray(v) && v.length > 0; }

  function minus(s) { return String(s).replace(/^-/, "\u2212"); }
  function fmt(v, d) { return num(v) ? minus(v.toFixed(d === undefined ? 2 : d)) : "n/a"; }
  function pct(v, d) { return num(v) ? minus((v * 100).toFixed(d === undefined ? 1 : d)) + "%" : "n/a"; }
  function int(v) { return num(v) ? minus(Math.round(v).toLocaleString("en-US")) : "n/a"; }

  /* Fixture banner: the data writers set "fixture": true on placeholder files. */
  function fixtureNote(host, d) {
    if (d && d.fixture) host.appendChild(el("p", { "class": "synthetic", text: "Placeholder data. This view is showing a sample file with the right shape. It is replaced by the stored results when they are exported." }));
  }

  function theme() {
    var b = document.getElementById("theme");
    var saved = null;
    try { saved = localStorage.getItem("theme"); } catch (e) { saved = null; }
    if (saved) document.documentElement.setAttribute("data-theme", saved);
    if (!b) return;
    b.addEventListener("click", function () {
      var dark = getComputedStyle(document.documentElement).colorScheme === "dark";
      var next = dark ? "light" : "dark";
      document.documentElement.setAttribute("data-theme", next);
      try { localStorage.setItem("theme", next); } catch (e) { /* private mode */ }
      document.dispatchEvent(new CustomEvent("themechange"));
    });
  }

  /* ---------- scales and ticks ---------- */
  function niceTicks(lo, hi, n) {
    var span = hi - lo || 1, step = Math.pow(10, Math.floor(Math.log10(span / n)));
    [1, 2, 2.5, 5, 10].some(function (m) { if (span / (step * m) <= n) { step *= m; return true; } return false; });
    var out = [];
    for (var t = Math.ceil(lo / step - 1e-9) * step; t <= hi + step * 1e-9; t += step) out.push(+t.toFixed(10));
    return out;
  }
  function niceDomain(lo, hi, n, zero) {
    if (zero) { lo = Math.min(0, lo); hi = Math.max(0, hi); }
    if (lo === hi) { lo -= 1; hi += 1; }
    var t = niceTicks(lo, hi, n || 5), step = t.length > 1 ? t[1] - t[0] : 1;
    var a = t[0] > lo ? t[0] - step : t[0], b = t[t.length - 1] < hi ? t[t.length - 1] + step : t[t.length - 1];
    return [a, b];
  }
  function logTicks(lo, hi) {
    var out = [];
    for (var e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
      [1, 2, 5].forEach(function (m) { var v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); });
    }
    return out;
  }
  var MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  function timeTicks(lo, hi) {
    var days = (hi - lo) / 864e5, out = [], d = new Date(lo), step;
    if (days < 3) {
      var hstep = days < 1 ? 3 : 12;
      var t = Math.ceil(lo / (hstep * 36e5)) * hstep * 36e5;
      for (; t <= hi; t += hstep * 36e5) out.push({ v: t, s: new Date(t).toISOString().slice(5, 16).replace("T", " ") });
      return out;
    }
    if (days <= 90) {
      step = days <= 20 ? 2 : 7;
      var s = Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate() + 1);
      for (; s <= hi; s += step * 864e5) { var x = new Date(s); out.push({ v: s, s: MON[x.getUTCMonth()] + " " + x.getUTCDate() }); }
      return out;
    }
    step = days <= 240 ? 1 : days <= 500 ? 2 : days <= 1100 ? 6 : 12;
    var y = d.getUTCFullYear(), m = d.getUTCMonth() + 1;
    for (;;) {
      if (m >= 12) { y += 1; m -= 12; }
      var v = Date.UTC(y, m, 1);
      if (v > hi) break;
      if (m % step === 0) out.push({ v: v, s: m === 0 ? String(y) : MON[m] + " " + String(y).slice(2) });
      m += 1;
    }
    return out;
  }
  function tickFmt(v) {
    var a = Math.abs(v);
    if (a >= 1e6) return minus((v / 1e6).toFixed(a >= 1e7 ? 0 : 1)) + "M";
    if (a >= 1e4) return minus((v / 1e3).toFixed(0)) + "k";
    return minus(String(+v.toPrecision(4)));
  }
  function toMs(s) {
    if (typeof s === "number") return s;
    s = String(s).trim().replace(" ", "T");
    if (s.length <= 10) s += "T00:00:00";
    if (/^\d{4}-\d\d-\d\dT\d\d:\d\d$/.test(s)) s += ":00";
    return Date.parse(/[zZ]$|[+-]\d\d:?\d\d$/.test(s) ? s : s + "Z");
  }
  function dateStr(ms, withTime) {
    var s = new Date(ms).toISOString();
    return withTime ? s.slice(0, 16).replace("T", " ") + " UTC" : s.slice(0, 10);
  }

  /* ---------- figure scaffold ---------- */
  var uid = 0;
  /* opts: title, desc, legend:[{label,color,kind}], w, h, margin, x:{min,max,type:'num'|'time'|'log',label,fmt,ticks}, y:{...} */
  function plot(host, o) {
    uid += 1;
    var W = o.w || 760, H = o.h || 320, M = o.margin || {}, L = M.l || 60, R = M.r || 16, T = M.t || 12, B = M.b || 46;
    var fig = el("figure");
    if (o.title) fig.appendChild(el("p", { "class": "fig-title", id: "ft" + uid, text: o.title }));
    if (arr(o.legend)) fig.appendChild(legend(o.legend));
    var svg = sv("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": (o.title || "") + (o.desc ? ". " + o.desc : "") });
    fig.appendChild(svg);
    if (o.caption) fig.appendChild(el("figcaption", { text: o.caption }));
    host.appendChild(fig);
    var pw = W - L - R, ph = H - T - B;
    function scale(a, lo, hi, px0, px1) {
      if (a.type === "log") {
        var l0 = Math.log10(lo), l1 = Math.log10(hi);
        return function (v) { return px0 + (Math.log10(v) - l0) / (l1 - l0 || 1) * (px1 - px0); };
      }
      return function (v) { return px0 + (v - lo) / (hi - lo || 1) * (px1 - px0); };
    }
    var xa = o.x || {}, ya = o.y || {};
    var X = scale(xa, xa.min, xa.max, L, L + pw), Y = scale(ya, ya.min, ya.max, T + ph, T);
    var gGrid = sv("g"), gAxis = sv("g"), gData = sv("g"), gTop = sv("g");
    svg.appendChild(gGrid); svg.appendChild(gData); svg.appendChild(gAxis); svg.appendChild(gTop);
    // y ticks
    var yt = ya.ticks || (ya.type === "log" ? logTicks(ya.min, ya.max) : niceTicks(ya.min, ya.max, ya.n || 5));
    yt.forEach(function (t) {
      var v = typeof t === "object" ? t.v : t, s = typeof t === "object" ? t.s : (ya.fmt || tickFmt)(v), py = Y(v);
      if (py < T - 0.5 || py > T + ph + 0.5) return;
      gGrid.appendChild(sv("line", { "class": "grid", x1: L, x2: L + pw, y1: py, y2: py }));
      gAxis.appendChild(sv("text", { "class": "muted", x: L - 8, y: py + 4, "text-anchor": "end", "font-size": 12, text: s }));
    });
    if (!xa.noAxis) {
      var xt = xa.ticks || (xa.type === "time" ? timeTicks(xa.min, xa.max) : xa.type === "log" ? logTicks(xa.min, xa.max) : niceTicks(xa.min, xa.max, xa.n || 6));
      xt.forEach(function (t) {
        var v = typeof t === "object" ? t.v : t, s = typeof t === "object" ? t.s : (xa.fmt || tickFmt)(v), px = X(v);
        if (px < L - 0.5 || px > L + pw + 0.5) return;
        if (xa.grid) gGrid.appendChild(sv("line", { "class": "grid", x1: px, x2: px, y1: T, y2: T + ph }));
        gAxis.appendChild(sv("line", { "class": "axis", x1: px, x2: px, y1: T + ph, y2: T + ph + 5 }));
        gAxis.appendChild(sv("text", { "class": "muted", x: px, y: T + ph + 19, "text-anchor": "middle", "font-size": 12, text: s }));
      });
      gAxis.appendChild(sv("line", { "class": "axis", x1: L, x2: L + pw, y1: T + ph, y2: T + ph }));
    }
    if (xa.label) gAxis.appendChild(sv("text", { "class": "muted", x: L + pw / 2, y: H - 6, "text-anchor": "middle", "font-size": 12, text: xa.label }));
    if (ya.label) gAxis.appendChild(sv("text", { "class": "muted", transform: "translate(14," + (T + ph / 2) + ") rotate(-90)", "text-anchor": "middle", "font-size": 12, text: ya.label }));
    var tip = el("div", { "class": "tip", hidden: "" });
    fig.appendChild(tip);
    return { fig: fig, svg: svg, g: gData, top: gTop, X: X, Y: Y, L: L, T: T, pw: pw, ph: ph, W: W, H: H, tip: tip };
  }

  function legend(items) {
    var box = el("div", { "class": "legend" });
    items.forEach(function (it) {
      var sw = el("i", { "class": it.kind || "", style: "background:" + it.color });
      box.appendChild(el("span", {}, [sw, it.label]));
    });
    return box;
  }

  /* Show the tooltip near a point given in SVG units. rows: [{color,label,value}] or html string. */
  function showTip(p, sx, sy, title, rows) {
    var tip = p.tip, rect = p.svg.getBoundingClientRect(), fr = p.fig.getBoundingClientRect();
    var k = rect.width / p.W;
    clear(tip);
    if (title) tip.appendChild(el("b", { text: title }));
    (rows || []).forEach(function (r) {
      var line = el("div");
      if (r.color) line.appendChild(el("i", { style: "background:" + r.color }));
      line.appendChild(document.createTextNode(r.label + (r.value !== undefined ? ": " + r.value : "")));
      tip.appendChild(line);
    });
    tip.hidden = false;
    var x = rect.left - fr.left + sx * k, y = rect.top - fr.top + sy * k;
    var tw = tip.offsetWidth, th = tip.offsetHeight;
    var left = x + 14 + tw > fr.width ? x - tw - 14 : x + 14;
    tip.style.left = Math.max(0, left) + "px";
    tip.style.top = Math.max(0, Math.min(y - th / 2, fr.height - th)) + "px";
  }
  function hideTip(p) { p.tip.hidden = true; }

  function svgPoint(p, ev) {
    var r = p.svg.getBoundingClientRect(), k = p.W / r.width;
    return { x: (ev.clientX - r.left) * k, y: (ev.clientY - r.top) * k };
  }
  function bisect(xs, v) {
    var lo = 0, hi = xs.length - 1;
    while (hi - lo > 1) { var m = (lo + hi) >> 1; if (xs[m] < v) lo = m; else hi = m; }
    return Math.abs(xs[lo] - v) <= Math.abs(xs[hi] - v) ? lo : hi;
  }

  function pathOf(xs, ys, X, Y, step) {
    var d = "", up = false;
    for (var i = 0; i < xs.length; i++) {
      var v = ys[i];
      if (!num(v)) { up = false; continue; }
      if (up && step) d += "H" + X(xs[i]).toFixed(1);
      d += (up ? "L" : "M") + X(xs[i]).toFixed(1) + " " + Y(v).toFixed(1);
      up = true;
    }
    if (up && step && o_stepEnd(step)) d += "H" + X(step.end).toFixed(1);
    return d;
  }
  function o_stepEnd(step) { return typeof step === "object" && num(step.end); }

  /* Line chart with a hover crosshair. o.xs: numbers (ms for time), o.series: [{label,color,values,dash,width}] */
  function lineChart(host, o) {
    var xs = o.xs, ss = o.series.filter(function (s) { return arr(s.values); });
    if (!arr(xs) || !ss.length) { na(host, o.empty); return null; }
    var all = [];
    ss.forEach(function (s) { s.values.forEach(function (v) { if (num(v) && (o.yType !== "log" || v > 0)) all.push(v); }); });
    if (!all.length) { na(host, o.empty); return null; }
    var lo = Math.min.apply(null, all), hi = Math.max.apply(null, all), dom;
    if (o.yType === "log") dom = [lo * 0.9, hi * 1.1];
    else dom = o.yDomain || niceDomain(lo, hi, 5, o.zero);
    var p = plot(host, {
      title: o.title, desc: o.desc, caption: o.caption, h: o.h, margin: o.margin, w: o.w,
      legend: o.legend === false ? null : ss.map(function (s) { return { label: s.label, color: s.color, kind: s.dash ? "dash" : "" }; }),
      x: { min: o.xMin !== undefined ? o.xMin : xs[0], max: o.xMax !== undefined ? o.xMax : xs[xs.length - 1], type: o.xType || "num", label: o.xLabel, fmt: o.xFmt },
      y: { min: dom[0], max: dom[1], type: o.yType, label: o.yLabel, fmt: o.yFmt }
    });
    (o.bands || []).forEach(function (b) {
      p.g.appendChild(sv("rect", { x: p.X(b.from), y: p.T, width: Math.max(0, p.X(b.to) - p.X(b.from)), height: p.ph, style: "fill:" + b.color, opacity: b.opacity || 0.12 }));
    });
    ss.forEach(function (s) {
      p.g.appendChild(sv("path", { d: pathOf(xs, s.values, p.X, p.Y, s.step), fill: "none", style: "stroke:" + s.color, "stroke-width": s.width || 2, "stroke-dasharray": s.dash || null, "stroke-linejoin": "round", "stroke-opacity": s.opacity || 1 }));
    });
    (o.refs || []).forEach(function (r) {
      p.g.appendChild(sv("line", { x1: p.L, x2: p.L + p.pw, y1: p.Y(r.v), y2: p.Y(r.v), style: "stroke:var(--muted)", "stroke-dasharray": "5 4" }));
      if (r.label) p.g.appendChild(sv("text", { x: p.L + p.pw - 4, y: p.Y(r.v) - 5, "text-anchor": "end", "font-size": 11, "class": "muted", text: r.label }));
    });
    if (o.crosshair !== false) crosshair(p, xs, ss, o);
    return p;
  }

  function crosshair(p, xs, ss, o) {
    var line = sv("line", { "class": "cross", y1: p.T, y2: p.T + p.ph, visibility: "hidden" });
    var dots = ss.map(function (s) { return sv("circle", { r: 4, style: "fill:" + s.color + ";stroke:var(--bg);stroke-width:2", visibility: "hidden" }); });
    p.top.appendChild(line); dots.forEach(function (d) { p.top.appendChild(d); });
    var hit = sv("rect", { x: p.L, y: p.T, width: p.pw, height: p.ph, fill: "transparent", style: "cursor:crosshair;touch-action:pan-y" });
    p.top.appendChild(hit);
    function move(ev) {
      var pt = svgPoint(p, ev), xv = xs[0] + (pt.x - p.L) / p.pw * (xs[xs.length - 1] - xs[0]);
      var i = bisect(xs, xv), px = p.X(xs[i]);
      line.setAttribute("x1", px); line.setAttribute("x2", px); line.setAttribute("visibility", "visible");
      var rows = [];
      ss.forEach(function (s, j) {
        var v = s.values[i];
        if (num(v)) { dots[j].setAttribute("cx", px); dots[j].setAttribute("cy", p.Y(v)); dots[j].setAttribute("visibility", "visible"); }
        else dots[j].setAttribute("visibility", "hidden");
        rows.push({ color: s.color, label: s.label, value: num(v) ? (o.tipFmt || o.yFmt || tickFmt)(v) : "n/a" });
      });
      showTip(p, px, pt.y, (o.xTip || (o.xType === "time" ? function (v) { return dateStr(v); } : tickFmt))(xs[i]), rows);
      if (o.onHover) o.onHover(i);
    }
    function leave() {
      line.setAttribute("visibility", "hidden");
      dots.forEach(function (d) { d.setAttribute("visibility", "hidden"); });
      hideTip(p);
    }
    hit.addEventListener("pointermove", move);
    hit.addEventListener("pointerdown", move);
    hit.addEventListener("pointerleave", leave);
  }

  /* Horizontal bars. rows: [{label,value,color,text,tip}] */
  function hbar(host, o) {
    var rows = (o.rows || []).filter(function (r) { return num(r.value); });
    if (!rows.length) { na(host, o.empty); return null; }
    var rowH = o.rowH || 30, L = o.left || 110, R = o.right || 150;
    var vals = rows.map(function (r) { return r.value; });
    var dom = o.domain || niceDomain(Math.min.apply(null, vals), Math.max.apply(null, vals), 4, true);
    var p = plot(host, {
      title: o.title, desc: o.desc, caption: o.caption, legend: o.legend, w: o.w || 520, h: 14 + rows.length * rowH + 46,
      margin: { l: L, r: R, t: 8, b: 46 },
      x: { min: dom[0], max: dom[1], label: o.xLabel, fmt: o.xFmt, grid: true, n: 4 }, y: { min: 0, max: rows.length, ticks: [] }
    });
    rows.forEach(function (r, i) {
      var y = p.T + (rows.length - i - 1) / rows.length * p.ph + 4, h = p.ph / rows.length - 8;
      var x0 = p.X(Math.max(dom[0], Math.min(0, r.value))), x1 = p.X(Math.max(0, r.value));
      var g = sv("g", { tabindex: 0, role: "listitem", "aria-label": r.label + " " + (r.text || r.value) });
      g.appendChild(sv("rect", { x: x0, y: y, width: Math.max(1, x1 - x0), height: h, rx: 3, style: "fill:" + r.color }));
      g.appendChild(sv("text", { x: L - 8, y: y + h / 2 + 4, "text-anchor": "end", "font-size": 13, "font-weight": r.bold ? 700 : 400, text: r.label }));
      g.appendChild(sv("text", { x: Math.max(x1, p.X(0)) + 6, y: y + h / 2 + 4, "font-size": 12, "class": "muted", text: r.text || tickFmt(r.value) }));
      var hit = sv("rect", { x: L, y: y - 3, width: p.pw + R - 4, height: h + 6, fill: "transparent" });
      g.appendChild(hit);
      function on(ev) { var pt = svgPoint(p, ev); showTip(p, pt.x, pt.y, r.label, r.tip || [{ label: o.xLabel || "value", value: r.text || tickFmt(r.value) }]); }
      hit.addEventListener("pointermove", on); hit.addEventListener("pointerdown", on);
      hit.addEventListener("pointerleave", function () { hideTip(p); });
      p.g.appendChild(g);
    });
    if (dom[0] < 0) p.g.appendChild(sv("line", { "class": "axis", x1: p.X(0), x2: p.X(0), y1: p.T, y2: p.T + p.ph }));
    return p;
  }

  /* Grouped vertical bars. o.groups: labels, o.series: [{label,color,values}] */
  function groupBars(host, o) {
    var gs = o.groups || [], ss = (o.series || []).filter(function (s) { return arr(s.values); });
    if (!gs.length || !ss.length) { na(host, o.empty); return null; }
    var vals = [];
    ss.forEach(function (s) { s.values.forEach(function (v) { if (num(v)) vals.push(v); }); });
    if (!vals.length) { na(host, o.empty); return null; }
    var dom = o.domain || niceDomain(Math.min.apply(null, vals), Math.max.apply(null, vals), 5, o.zero !== false);
    var p = plot(host, {
      title: o.title, desc: o.desc, caption: o.caption, h: o.h || 300, w: o.w,
      legend: ss.map(function (s) { return { label: s.label, color: s.color, kind: "box" }; }),
      x: { min: 0, max: gs.length, ticks: gs.map(function (g, i) { return { v: i + 0.5, s: g }; }), label: o.xLabel },
      y: { min: dom[0], max: dom[1], label: o.yLabel, fmt: o.yFmt }
    });
    var gw = p.pw / gs.length, bw = Math.min(46, gw * 0.78 / ss.length);
    gs.forEach(function (g, i) {
      ss.forEach(function (s, j) {
        var v = s.values[i];
        if (!num(v)) return;
        var x = p.L + i * gw + (gw - bw * ss.length) / 2 + j * bw, y0 = p.Y(Math.max(dom[0], 0)), y1 = p.Y(v);
        var r = sv("rect", { x: x + 1, y: Math.min(y0, y1), width: bw - 2, height: Math.max(1, Math.abs(y1 - y0)), rx: 3, style: "fill:" + s.color, tabindex: 0, "aria-label": g + " " + s.label + " " + (o.tipFmt || tickFmt)(v) });
        function on(ev) { var pt = svgPoint(p, ev); showTip(p, pt.x, pt.y, g, [{ color: s.color, label: s.label, value: (o.tipFmt || tickFmt)(v) }]); }
        r.addEventListener("pointermove", on); r.addEventListener("pointerdown", on);
        r.addEventListener("pointerleave", function () { hideTip(p); });
        p.g.appendChild(r);
        if (o.labels) p.g.appendChild(sv("text", { x: x + bw / 2, y: Math.min(y0, y1) - 4, "text-anchor": "middle", "font-size": 11, "class": "muted", text: (o.labelFmt || tickFmt)(v) }));
      });
    });
    if (o.refLine !== undefined) {
      p.g.appendChild(sv("line", { x1: p.L, x2: p.L + p.pw, y1: p.Y(o.refLine.v), y2: p.Y(o.refLine.v), style: "stroke:var(--muted)", "stroke-dasharray": "5 4" }));
      if (o.refLine.label) p.g.appendChild(sv("text", { x: p.L + 4, y: p.Y(o.refLine.v) - 5, "text-anchor": "start", "font-size": 11, "class": "muted", text: o.refLine.label }));
    }
    return p;
  }

  function dataTable(host, cols, rows, summary) {
    var d = el("details");
    d.appendChild(el("summary", { text: summary || "Show the data as a table" }));
    d.appendChild(table(cols, rows));
    host.appendChild(d);
    return d;
  }
  /* rows: arrays of cells, or {cells, cls} */
  function table(cols, rows) {
    var t = el("table"), head = el("tr");
    cols.forEach(function (c) { head.appendChild(el("th", { scope: "col", text: c })); });
    t.appendChild(el("thead", {}, [head]));
    var body = el("tbody");
    rows.forEach(function (r) {
      var cells = Array.isArray(r) ? r : r.cells, tr = el("tr", { "class": Array.isArray(r) ? null : r.cls });
      cells.forEach(function (c) { tr.appendChild(c && c.nodeType ? el("td", {}, [c]) : el("td", { text: String(c) })); });
      body.appendChild(tr);
    });
    t.appendChild(body);
    return el("div", { "class": "scroll" }, [t]);
  }

  function resultLink(file, text) {
    return el("a", { href: REPO + "/blob/main/results/" + file, text: text || file });
  }

  root.HA = {
    REPO: REPO, el: el, sv: sv, $: $, clear: clear, getJSON: getJSON, data: data, na: na, num: num, arr: arr,
    fmt: fmt, pct: pct, int: int, minus: minus, tickFmt: tickFmt, toMs: toMs, dateStr: dateStr, fixtureNote: fixtureNote,
    niceTicks: niceTicks, niceDomain: niceDomain, plot: plot, legend: legend, showTip: showTip, hideTip: hideTip,
    svgPoint: svgPoint, bisect: bisect, pathOf: pathOf, lineChart: lineChart, crosshair: crosshair, hbar: hbar,
    groupBars: groupBars, table: table, dataTable: dataTable, resultLink: resultLink
  };
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", theme); else theme();
})(window);
