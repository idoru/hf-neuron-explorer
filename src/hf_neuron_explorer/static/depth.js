export function depthPanel(get, el, api, primary) {
  const panel = get("depthSurvey"),
    body = get("depthBody");
  panel.hidden = !primary.depth_discovery;
  panel.ontoggle = async () => {
    if (!panel.open) return;
    body.replaceChildren(el("p", "Loading…"));
    try {
      const rows = await api("/api/depth");
      const table = el("table"),
        heading = el("tr");
      for (const title of [
        "Layer",
        "Neurons / controls",
        "Cap",
        "Above null P95",
        "Top neuron",
      ])
        heading.append(el("th", title));
      table.createTHead().append(heading);
      const list = table.createTBody();
      const survey = primary.studies?.find(
        (s) => s.path === primary.depth_study_path,
      );
      for (const row of rows) {
        const tr = el("tr"),
          score = el("td"),
          top = el("td");
        const meter = el("meter");
        meter.max = 1;
        meter.value = row.above_p95;
        meter.setAttribute(
          "aria-label",
          "Fraction above the control 95th percentile",
        );
        score.append(meter, " " + (row.above_p95 * 100).toFixed(1) + "%");
        score.title = "Control P95 · " + row.null_p95.toFixed(2);
        const unit = row.top[0];
        if (unit) {
          const link = el(
            survey?.status === "ready" ? "a" : "span",
            "N" + unit.neuron,
          );
          if (link.tagName === "A")
            link.href =
              survey.path + "/?layer=" + row.layer + "&neuron=" + unit.neuron;
          link.title = "Mass " + unit.mass.toFixed(2);
          top.append(link);
        }
        tr.append(
          el("td", "L" + row.layer),
          el("td", row.neurons + " / " + row.controls),
          el("td", row.max_tokens),
          score,
          top,
        );
        list.append(tr);
      }
      body.replaceChildren(
        el(
          "p",
          "Share of sampled neurons whose word-cluster mass exceeds the 95th percentile of their layer’s random directions.",
        ),
        table,
      );
    } catch (err) {
      body.textContent = err.message;
    }
  };
}
