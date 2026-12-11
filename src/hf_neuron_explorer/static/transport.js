export function transportReadout(node, api, layer, neuron) {
  const panel = node("details"),
    form = node("form");
  panel.append(node("summary", "Project through R and J++"));
  form.className = "atlasControls";
  const count = node("input"),
    countLabel = node("label", "Tokens per pole");
  count.type = "number";
  count.min = 1;
  count.max = 100;
  count.value = 24;
  count.required = true;
  countLabel.append(count);
  const filtered = node("input"),
    filterLabel = node("label");
  filtered.type = "checkbox";
  filtered.checked = true;
  filterLabel.append(filtered, " Release vocabulary filter");
  const button = node("button", "Compute live lenses"),
    result = node("div");
  form.append(countLabel, filterLabel, button);
  panel.append(form, result);
  form.onsubmit = async (event) => {
    event.preventDefault();
    button.disabled = true;
    result.textContent = "Loading…";
    try {
      const query = new URLSearchParams({
        k: count.value,
        filtered: filtered.checked,
      });
      const data = await api(
        "/api/transport/" + layer + "/" + neuron + "?" + query,
      );
      result.replaceChildren();
      for (const [kind, sides] of Object.entries(data)) {
        result.append(node("h3", kind === "r" ? "R · FP32" : "J++ · FP32"));
        for (const [side, tokens] of Object.entries(sides)) {
          const row = node("div", undefined, "tokens");
          for (const t of tokens) {
            const chip = node("span", t.token || "ID " + t.id);
            chip.title = "ID " + t.id + " · " + t.score.toFixed(3);
            row.append(chip);
          }
          result.append(
            node("span", side === "up" ? "+ pole" : "− pole", "pill"),
            row,
          );
        }
      }
    } catch (err) {
      result.textContent = err.message;
    } finally {
      button.disabled = false;
    }
  };
  return panel;
}
