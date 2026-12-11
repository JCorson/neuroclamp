// Multi-sweep hover readout.
//
// A table of every quantity for every sweep is too large to show at the
// cursor without hiding the plot, so multi-sweep figures disable Plotly's own
// tooltip (every trace has hoverinfo "skip") and this module shows a compact
// box instead: the quantity of the trace nearest the cursor, for every sweep,
// at the cursor's time.  The sweep nearest the cursor is shown in bold.
//
// It reads the readout description build_figure stores in each current-sweep
// trace's meta (label, column, decimals) and the trace data already in the
// browser, so a hover never goes to the server.  Only traces whose `visible`
// is true take part, which follows both the Traces popover and legend clicks.
// The box shows only while the figure's hovermode is not false, so it follows
// the hover-tooltip toggle.
//
// Injected after every multi-sweep figure render; each injection removes the
// listeners of the previous one first.  On a single-sweep figure no trace has
// a readout column, so the box stays hidden.
//
// ⚠ Plotly private API (as in sweep_highlight.js):
//   gd._fullLayout  — computed layout with pixel geometry (_offset, _length)
//   gd._fullData[i] — resolved traces: decoded typed y array, sample count
//                     (_length), and either x0/dx or a decoded x array
// If Plotly restructures these internals the box stays hidden; nothing else
// breaks.
(function () {
  if (!window._psReadout) window._psReadout = {};
  var R = window._psReadout;
  if (R._cleanup) {
    R._cleanup();
    R._cleanup = null;
  }

  var gd = document.getElementById("ps-trace-plot");
  var box = document.getElementById("ps-hover-readout");
  if (!gd || !box) return;

  // Gap in pixels between the cursor and the box.
  var GAP = 16;
  var Y_AXES = ["yaxis", "yaxis2", "yaxis3"];
  var frame = null;
  var lastEvt = null;

  // Hide the box without clearing it.
  function hide() {
    box.style.display = "none";
  }

  // Index of the sample of resolved trace t nearest to time x.  A trace sent
  // with x0/dx has evenly spaced samples and no x array, so the index follows
  // from the spacing; an explicit ascending x array is binary-searched.
  function nearestIndex(t, x) {
    var xs = t.x;
    if (!xs || !xs.length) {
      var i = Math.round((x - t.x0) / t.dx);
      return Math.min(Math.max(i, 0), t._length - 1);
    }
    var lo = 0;
    var hi = xs.length - 1;
    while (lo < hi) {
      var mid = (lo + hi) >> 1;
      if (xs[mid] < x) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(xs[lo - 1] - x) <= Math.abs(xs[lo] - x)) lo -= 1;
    return lo;
  }

  // Time of sample i of resolved trace t.
  function timeAt(t, i) {
    return t.x && t.x.length ? t.x[i] : t.x0 + i * t.dx;
  }

  // Data coordinate of pixel p (measured from the figure div) on axis ax.
  function pixelToData(ax, p) {
    return ax.range[0] + ((p - ax._offset) / ax._length) * (ax.range[1] - ax.range[0]);
  }

  // Fixed-decimal text for v, "–" for a missing or non-finite value.  A value
  // that rounds to zero loses its sign, so -0.0004 reads "0.00", not "-0.00".
  function formatValue(v, decimals) {
    if (typeof v !== "number" || !isFinite(v)) return "–";
    var text = v.toFixed(decimals);
    return Number(text) === 0 ? (0).toFixed(decimals) : text;
  }

  // Collect the readout for the cursor at (px, py), in pixels from the figure
  // div, or return null when the cursor is not over a readout trace.
  function collect(px, py) {
    var fl = gd._fullLayout;
    var fd = gd._fullData;
    if (!fl || !fd || fl.hovermode === false) return null;
    var xa = fl.xaxis;
    if (!xa || !xa._length || px < xa._offset || px > xa._offset + xa._length) {
      return null;
    }

    // Subplot row under the cursor.
    var ya = null;
    var yRef = null;
    for (var k = 0; k < Y_AXES.length; k++) {
      var ax = fl[Y_AXES[k]];
      if (ax && ax._length && py >= ax._offset && py <= ax._offset + ax._length) {
        ya = ax;
        yRef = k === 0 ? "y" : "y" + (k + 1);
        break;
      }
    }
    if (!ya) return null;

    var dataX = pixelToData(xa, px);
    // Screen y grows downward, so the top of the axis is range[1].
    var dataY = ya.range[1] - ((py - ya._offset) / ya._length) * (ya.range[1] - ya.range[0]);

    // Value of every visible readout trace on this row at the cursor time,
    // and the trace nearest the cursor.
    var samples = [];
    var best = null;
    for (var i = 0; i < gd.data.length; i++) {
      var m = gd.data[i].meta;
      var t = fd[i];
      if (!m || !m.column || !t || t.visible !== true) continue;
      if ((gd.data[i].yaxis || "y") !== yRef) continue;
      var ys = t.y;
      if (!ys || !t._length) continue;
      var idx = nearestIndex(t, dataX);
      var s = { meta: m, value: ys[idx], time: timeAt(t, idx) };
      samples.push(s);
      if (typeof s.value === "number" && isFinite(s.value)) {
        var dist = Math.abs(s.value - dataY);
        if (!best || dist < best.dist) {
          best = s;
          best.dist = dist;
        }
      }
    }
    if (!best) return null;

    var rows = [];
    for (var j = 0; j < samples.length; j++) {
      if (samples[j].meta.column === best.meta.column) rows.push(samples[j]);
    }
    rows.sort(function (a, b) {
      return a.meta.sweep - b.meta.sweep;
    });
    return { column: best.meta.column, time: best.time, nearest: best.meta.sweep, rows: rows };
  }

  // A table cell of the given tag holding text, aligned and left-padded.
  function cell(tag, text, align) {
    var el = document.createElement(tag);
    el.textContent = text;
    el.style.textAlign = align;
    el.style.padding = "0 0 0 12px";
    return el;
  }

  // Replace the box contents with the readout table.  Built with textContent
  // so sweep labels are never parsed as HTML.
  function fill(readout) {
    var table = document.createElement("table");
    table.style.borderCollapse = "collapse";
    var head = document.createElement("tr");
    var title = cell("th", readout.column, "left");
    title.style.padding = "0";
    head.appendChild(title);
    head.appendChild(cell("th", "t = " + formatValue(readout.time, 2) + " ms", "right"));
    table.appendChild(head);
    for (var r = 0; r < readout.rows.length; r++) {
      var row = readout.rows[r];
      var tr = document.createElement("tr");
      var label = cell("td", row.meta.label || "Sweep " + (row.meta.sweep + 1), "left");
      label.style.padding = "0";
      tr.appendChild(label);
      tr.appendChild(cell("td", formatValue(row.value, row.meta.decimals), "right"));
      if (row.meta.sweep === readout.nearest) tr.style.fontWeight = "bold";
      table.appendChild(tr);
    }
    box.replaceChildren(table);
  }

  // Put the box beside the cursor, on the right unless it would overflow the
  // container, and vertically centered on the cursor within the container.
  function place(evt) {
    var container = box.offsetParent || gd;
    var c = container.getBoundingClientRect();
    var cx = evt.clientX - c.left;
    var cy = evt.clientY - c.top;
    var w = box.offsetWidth;
    var h = box.offsetHeight;
    var left = cx + GAP;
    if (left + w > c.width) left = Math.max(0, cx - GAP - w);
    var top = Math.min(Math.max(0, cy - h / 2), Math.max(0, c.height - h));
    box.style.left = left + "px";
    box.style.top = top + "px";
  }

  // Show, fill and place the box for the latest mouse event, or hide it when
  // the cursor is not over a readout trace.  Runs once per animation frame.
  function update() {
    frame = null;
    var evt = lastEvt;
    if (!evt) return;
    if (evt.target && evt.target.closest && evt.target.closest(".modebar")) {
      hide();
      return;
    }
    var rect = gd.getBoundingClientRect();
    var readout = collect(evt.clientX - rect.left, evt.clientY - rect.top);
    if (!readout) {
      hide();
      return;
    }
    fill(readout);
    box.style.display = "block";
    place(evt);
  }

  // Record the event and schedule one update for the next animation frame.
  function onMousemove(evt) {
    lastEvt = evt;
    if (!frame) frame = requestAnimationFrame(update);
  }

  // Drop any pending update and hide the box when the cursor leaves the plot.
  function onMouseleave() {
    lastEvt = null;
    if (frame) {
      cancelAnimationFrame(frame);
      frame = null;
    }
    hide();
  }

  gd.addEventListener("mousemove", onMousemove);
  gd.addEventListener("mouseleave", onMouseleave);
  R._cleanup = function () {
    gd.removeEventListener("mousemove", onMousemove);
    gd.removeEventListener("mouseleave", onMouseleave);
    onMouseleave();
  };
})();
