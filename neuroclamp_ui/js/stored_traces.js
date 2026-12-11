// Add stored reference traces to, or remove them from, the trace figure in
// the #ps-trace-plot div, leaving the rest of the figure, its layout, and the
// user's zoom as they are.
//
// Placeholder tokens (each of the form slash-star NAME star-slash) are
// substituted server-side by _render_stored_traces_js:
//   API_URL            -> base URL from Reflex config (no trailing slash)
//   TOKEN              -> uuid4 hex of a trace-only payload ({"data": [...]})
//                         to add; empty to remove every stored trace instead
//   RESTORE_HIGHLIGHT  -> true when the figure has several sweeps, whose
//                         highlight styles are restored before the change
//   POST_JS            -> additional JS to run afterwards (legend restyle,
//                         sweep highlight)
//
// Stored traces carry meta.sweep < 0 and always follow the current-sweep
// traces, so adding or removing them leaves the indices of the current-sweep
// traces, which the visibility toggles restyle, unchanged.
//
// Wrapped in setTimeout(..., 0) like the figure fetch, so it runs after
// Reflex's state flush.
setTimeout(async function () {
  try {
    var gd = document.getElementById("ps-trace-plot");
    if (!gd || !gd.data || typeof window.Plotly === "undefined") return;

    var token = "/*TOKEN*/";
    var added = null;
    if (token) {
      var resp = await fetch("/*API_URL*/" + "/api/figure/" + token);
      if (!resp.ok) {
        console.error("[neuroclamp] fetch stored traces HTTP", resp.status);
        return;
      }
      added = (await resp.json()).data;
    }

    // The sweep highlight records every trace's own opacity, width, and
    // legend flag when it sets up, and restyles traces while a sweep is
    // hovered or selected.  Restoring the recorded styles first means the
    // highlight, set up again in POST_JS, records the figure's own styles
    // rather than highlighted ones, and then reapplies the selection.
    var S = window._psSweep;
    if (
      /*RESTORE_HIGHLIGHT*/ &&
      S &&
      S.origOpacity &&
      S.origOpacity.length === gd.data.length
    ) {
      var all = [];
      for (var i = 0; i < gd.data.length; i++) all.push(i);
      await Plotly.restyle(
        gd,
        {
          opacity: S.origOpacity.slice(),
          "line.width": S.origWidth.slice(),
          showlegend: S.origShowlegend.slice(),
        },
        all,
      );
    }

    if (added) {
      await Plotly.addTraces(gd, added);
    } else {
      var stored = [];
      for (var j = 0; j < gd.data.length; j++) {
        var m = gd.data[j].meta;
        if (m && typeof m.sweep === "number" && m.sweep < 0) stored.push(j);
      }
      if (stored.length) await Plotly.deleteTraces(gd, stored);
    }
    /*POST_JS*/
  } catch (err) {
    console.error("[neuroclamp] stored traces error:", err);
  }
}, 0);
