/* Tabs for the labs page. Each lab registers HA.labs[id] = function (host) and is started on first view. */
(function () {
  "use strict";
  var tabs = Array.prototype.slice.call(document.querySelectorAll('[role="tab"]'));
  var started = {};
  function show(id, focus) {
    if (!document.getElementById(id)) id = "vol";
    tabs.forEach(function (t) {
      var on = t.getAttribute("data-lab") === id;
      t.setAttribute("aria-selected", on ? "true" : "false");
      t.tabIndex = on ? 0 : -1;
      if (on && focus) t.focus();
      document.getElementById(t.getAttribute("data-lab")).hidden = !on;
    });
    document.dispatchEvent(new CustomEvent("labchange", { detail: id }));
    if (!started[id] && HA.labs && HA.labs[id]) {
      started[id] = true;
      var host = document.querySelector("#" + id + " .body");
      try { HA.labs[id](host); } catch (e) { HA.na(host, "This lab could not start: " + e.message); }
    }
  }
  tabs.forEach(function (t, i) {
    t.addEventListener("click", function () { history.replaceState(null, "", "#" + t.getAttribute("data-lab")); show(t.getAttribute("data-lab")); });
    t.addEventListener("keydown", function (e) {
      var j = e.key === "ArrowRight" ? i + 1 : e.key === "ArrowLeft" ? i - 1 : e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : null;
      if (j === null) return;
      e.preventDefault();
      var n = tabs[(j + tabs.length) % tabs.length];
      history.replaceState(null, "", "#" + n.getAttribute("data-lab"));
      show(n.getAttribute("data-lab"), true);
    });
  });
  window.addEventListener("hashchange", function () { show(location.hash.slice(1)); });
  show(location.hash.slice(1) || "vol");
})();
