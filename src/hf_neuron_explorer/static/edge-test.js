// Compare the same reader at the same prompt positions with and without its writer.
export function edgeExperiment(get, node, api) {
  const form = get("edgeForm"),
    selector = get("edgeSelect"),
    output = get("edgeResult");
  let version = 0,
    selected = "";
  function reset() {
    version++;
    output.replaceChildren();
    form.querySelector("button").disabled = !selector.options.length;
  }
  selector.onchange = reset;
  get("edgePrompt").oninput = reset;
  form.onsubmit = async (event) => {
    event.preventDefault();
    const request = ++version;
    const [[sourceLayer, writer], [targetLayer, reader]] = JSON.parse(
      selector.value,
    );
    const text = get("edgePrompt").value;
    const url = "/api/read/" + targetLayer + "/" + reader;
    form.querySelector("button").disabled = true;
    output.replaceChildren(node("p", "Measuring both conditions…"));
    try {
      const baseline = await api(url, { text });
      if (request !== version) return;
      const changed = await api(url, {
        text,
        changes: [
          {
            kind: "neuron",
            mode: "scale",
            layer: sourceLayer,
            index: writer,
            value: 0,
          },
        ],
      });
      if (request !== version) return;
      let position = 0;
      const rows = baseline.units.flatMap((unit, u) => {
        const other = changed.units[u];
        if (
          unit.text !== other?.text ||
          unit.values.length !== other.values.length
        )
          throw Error("The two inputs have different tokenization.");
        return unit.values.map((before, i) => {
          const after = other.values[i];
          return {
            position: position++,
            text: unit.text,
            before,
            after,
            delta: after - before,
          };
        });
      });
      const peak = (rows.length === 1 ? rows : rows.slice(1)).reduce((a, b) =>
        Math.abs(a.delta) >= Math.abs(b.delta) ? a : b,
      );
      const format = (value) => Number(value.toPrecision(5)).toString();
      const table = node("table"),
        head = node("tr"),
        body = node("tbody");
      for (const label of [
        "Token position",
        "Text",
        "Baseline",
        "Writer ablated",
        "Change",
      ])
        head.append(node("th", label));
      const thead = node("thead");
      thead.append(head);
      table.append(thead, body);
      for (const row of rows) {
        const tr = node("tr");
        for (const value of [
          row.position,
          row.text,
          format(row.before),
          format(row.after),
          format(row.delta),
        ])
          tr.append(node("td", value));
        body.append(tr);
      }
      const detail = node("details");
      detail.append(node("summary", "All token positions"), table);
      const phrase = node("p");
      phrase.append(
        node(
          "strong",
          rows.length === 1
            ? "Activation change"
            : "Largest change after the first token",
        ),
        document.createTextNode(
          " · " +
            peak.text +
            " [" +
            peak.position +
            "] · " +
            format(peak.before) +
            " → " +
            format(peak.after) +
            " (Δ " +
            format(peak.delta) +
            ")",
        ),
      );
      output.replaceChildren(phrase, detail);
    } catch (err) {
      if (request === version) output.replaceChildren(node("p", err.message));
    } finally {
      if (request === version) form.querySelector("button").disabled = false;
    }
  };
  return (layer, neuron, links) => {
    const key = layer + "/" + neuron;
    if (key !== selected) {
      selected = key;
      selector.replaceChildren();
      reset();
    }
    if (!links || selector.options.length) return;
    const current = [layer, neuron];
    for (const side of ["up", "down"]) {
      for (const edge of links[side]) {
        const peer = [edge.layer, edge.neuron];
        const pair = side === "up" ? [peer, current] : [current, peer];
        const label = pair.map(([l, n]) => "L" + l + " N" + n).join(" → ");
        selector.add(new Option(label, JSON.stringify(pair)));
      }
    }
    form.querySelector("button").disabled = !selector.options.length;
  };
}
