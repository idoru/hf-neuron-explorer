import { rolloutPlot } from "./scatter.js";
import { investigation } from "./investigation.js";
import { localFetch } from "./urls.js";

export function workbench({
  get,
  el,
  api,
  runs,
  config,
  choose,
  map,
  selected,
  overview,
  tab,
}) {
  const lab = get("labStatus"),
    headData = get("headData");
  let meta = {},
    names = {},
    cap = null,
    position = -1,
    changes = [],
    selectionVersion = 0,
    viewVersion = 0;
  const state = () => selected(),
    label = (l, n) => "L" + l + " N" + n;
  const setTab = (name) =>
    document.querySelector('[data-tab="' + name + '"]').click();
  function button(title, fn) {
    const b = el("button", title);
    b.type = "button";
    b.onclick = fn;
    return b;
  }
  function report(target, fn) {
    return async (e) => {
      e?.preventDefault();
      target.textContent = "Loading…";
      try {
        await fn();
      } catch (err) {
        target.textContent = err.message;
      }
    };
  }
  function showTokens(parent, tokens, values, center = -1) {
    const row = el("div", undefined, "traceTokens"),
      scale = Math.max(1e-9, ...values.map(Math.abs));
    for (let i = 0; i < tokens.length; i++) {
      const chip = el("span", tokens[i]);
      const v = values[i] || 0;
      chip.style.backgroundColor =
        v < 0
          ? "rgba(233,103,175," + (Math.abs(v) / scale) * 0.75 + ")"
          : "rgba(68,176,133," + (v / scale) * 0.85 + ")";
      chip.title = "Position " + i + " · " + v.toFixed(4);
      if (i === center) chip.className = "peak";
      row.append(chip);
    }
    parent.append(row);
  }
  function mapHead(l, h) {
    setTab("experiment");
    get("headPanel").open = true;
    get("headLayer").value = l;
    get("headIndex").value = h;
    map.selectHead(l, h);
    headData.textContent =
      "L" + l + " H" + h + " · " + (meta.attention?.[l]?.kind || "");
    get("headPattern").click();
  }
  function neighborButtons(parent, rows, head = false) {
    const list = el("div", undefined, "linkList");
    for (const r of rows) {
      const metric = r.z ?? r.score ?? r.value;
      list.append(
        button(
          (head ? "L" + r.layer + " H" + r.head : label(r.layer, r.neuron)) +
            (Number.isFinite(metric) ? " · " + metric.toFixed(2) : ""),
          () => (head ? mapHead(r.layer, r.head) : choose(r.layer, r.neuron)),
        ),
      );
    }
    parent.append(list);
  }
  async function ready() {
    [meta, names] = await Promise.all([
      api("/api/research"),
      api("/api/names"),
    ]);
    map.heads(meta.attention || []);
    get("headKey").hidden = !meta.attention?.length;
    get("inferHi").max = get("headLayer").max = config.widths.length - 1;
    get("inferHi").value = config.widths.length - 1;
    syncName();
  }
  function syncName() {
    const { layer, n } = state();
    get("neuronName").value = names[layer + "/" + n] || "";
    get("nameState").textContent = "";
  }
  get("nameForm").onsubmit = report(get("nameState"), async () => {
    const { layer, n } = state();
    const r = await localFetch("/api/names/" + layer + "/" + n, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: get("neuronName").value }),
    });
    if (!r.ok) throw Error(r.statusText);
    names[layer + "/" + n] = (await r.json()).name;
    get("nameState").textContent = "Saved";
    const cell = get("rank-" + n)?.children[1];
    if (cell) cell.textContent = n + " " + names[layer + "/" + n];
  });
  async function corpus() {
    const { layer, n } = state(),
      key = selectionVersion;
    get("corpusContexts").replaceChildren();
    get("corpusInfo").textContent = "Reading corpus examples…";
    try {
      const data = await api(
        "/api/corpus/" + layer + "/" + n + "?k=5&trace=true",
      );
      if (key !== selectionVersion) return;
      get("corpusInfo").textContent =
        data.tokens.toLocaleString() +
        " tokens · " +
        data.domains +
        " FineFineWeb domains";
      if (data.range)
        get("corpusInfo").append(
          el(
            "p",
            "Range " +
              data.range.min.toFixed(3) +
              " to " +
              data.range.max.toFixed(3) +
              " · Mean " +
              data.range.mean.toFixed(4) +
              " · SD " +
              data.range.std.toFixed(4),
          ),
        );
      for (const [sign, pane] of [
        ["Positive", data.positive],
        ["Negative", data.negative],
      ]) {
        const group = el("section");
        group.append(
          el("h3", sign),
          el(
            "p",
            pane.domains
              .slice(0, 8)
              .map((x) => x.domain + " ×" + x.lift.toFixed(2))
              .join(" · "),
          ),
        );
        for (const ex of pane.examples) {
          const card = el("article");
          card.append(el("strong", ex.domain + " · " + ex.peak.toFixed(3)));
          showTokens(card, ex.tokens, ex.activation, ex.center);
          if (/^https?:\/\//i.test(ex.url)) {
            const a = el("a", "Source document");
            a.href = ex.url;
            a.target = "_blank";
            a.rel = "noopener noreferrer";
            card.append(a);
          }
          group.append(card);
        }
        get("corpusContexts").append(group);
      }
    } catch (e) {
      if (key === selectionVersion) get("corpusInfo").textContent = e.message;
    }
  }
  async function controls() {
    const { layer } = state();
    const list = get("controlList"),
      rows = get("controlRows");
    rows.replaceChildren();
    const data = await api("/api/controls/" + layer);
    if (state().layer !== layer) return;
    list.replaceChildren();
    for (const r of data)
      list.append(
        button(
          "R" + r.neuron + " · " + r.mass.toFixed(2),
          report(rows, async () => {
            const group = await api("/api/control/" + layer + "/" + r.neuron);
            rows.replaceChildren();
            for (const item of group) {
              const d = el("details");
              d.append(
                el(
                  "summary",
                  item.kind + " · " + item.prompt + " · " + item.dose,
                ),
                el("pre", item.text),
              );
              rows.append(d);
            }
          }),
        ),
      );
  }
  const controlBox = get("controlList").closest("details");
  controlBox.ontoggle = () => {
    if (controlBox.open)
      controls().catch((e) => (get("controlList").textContent = e.message));
  };
  async function refreshCapture() {
    if (!cap) return;
    const key = ++viewVersion,
      { layer, n } = state();
    const q = new URLSearchParams({
      position,
      lo: get("inferLo").value,
      hi: get("inferHi").value,
      sign: get("inferSign").value,
      minimum: get("inferMin").value,
      q: get("inferWord").value,
      limit: 64,
    });
    const [result, trace, colors] = await Promise.all([
      api("/api/infer/" + cap.capture + "?" + q),
      api("/api/infer/" + cap.capture + "/trace/" + layer + "/" + n),
      localFetch("/api/infer/" + cap.capture + "/colors?" + q).then(
        async (r) => {
          if (!r.ok) throw Error(r.statusText);
          return new Float32Array(await r.arrayBuffer());
        },
      ),
    ]);
    if (key !== viewVersion) return;
    get("activeUnits").replaceChildren();
    neighborButtons(get("activeUnits"), result.neurons);
    map.colors(colors);
    map.highlight(result.neurons, result.heads);
    get("activationTrace").replaceChildren(el("h3", label(layer, n)));
    showTokens(
      get("activationTrace"),
      trace.tokens,
      trace.activation,
      position,
    );
    lab.textContent = result.scaled
      ? "Activation relative to corpus scale"
      : "Raw activation";
    get("mapLegend").textContent = result.scaled
      ? "Green = positive · Pink = negative · Brightness = fraction of corpus extreme"
      : "Green = positive · Pink = negative · Brightness = activation magnitude";
  }
  async function captureText() {
    cap = await api("/api/infer", {
      text: get("inferText").value,
      chat: get("inferChat").checked,
      changes,
    });
    position = -1;
    const strip = get("tokenStrip");
    strip.replaceChildren();
    const select = (pos, b) => {
      position = pos;
      strip.querySelector(".active")?.classList.remove("active");
      b.classList.add("active");
      refreshCapture().catch((e) => (lab.textContent = e.message));
    };
    for (const [i, word] of [
      [-1, "Peak"],
      ...cap.units.map(([text, start, end]) => [end - 1, text]),
    ]) {
      const b = button(word || "·", () => select(i, b));
      b.title = "Position " + i;
      if (i === -1) b.classList.add("active");
      strip.append(b);
    }
    await refreshCapture();
  }
  get("inferForm").onsubmit = report(lab, captureText);
  get("headProfile").onclick = report(headData, async () => {
    const [l, h] = head(),
      d = await api("/api/head/" + l + "/" + h + "/profile");
    headData.replaceChildren(
      el(
        "h3",
        "L" +
          l +
          " H" +
          h +
          " · " +
          d.texts +
          " texts · " +
          d.queries +
          " queries",
      ),
    );
    const pct = (v) => (100 * v).toFixed(1) + "%";
    for (const [key, value] of Object.entries(d.distance))
      headData.append(el("span", key + " " + pct(value), "pill"));
    headData.append(
      el("p", "Negative weight · " + pct(d.negative)),
      el(
        "p",
        d.sources.map((r) => r.token + " ×" + r.lift.toFixed(1)).join(" · "),
      ),
    );
    for (const row of d.pairs) {
      const details = el("details");
      details.append(
        el(
          "summary",
          row.query + " ← " + row.source + " · " + row.value.toFixed(3),
        ),
        el("p", row.text),
      );
      headData.append(details);
    }
  });
  get("inferFilter").onclick = report(lab, refreshCapture);
  get("inferPaths").onclick = report(lab, async () => {
    if (!cap) throw Error("Run inference first");
    const p = position < 0 ? cap.ids.length - 1 : position;
    const r = await api(
      "/api/infer/" +
        cap.capture +
        "/paths?position=" +
        p +
        "&limit=300&minimum=" +
        get("inferMin").value,
    );
    overview();
    map.highlight(r.neurons);
    map.edges(r.edges);
    lab.textContent = r.edges.length + " active paths";
  });
  function head() {
    return [+get("headLayer").value, +get("headIndex").value];
  }
  get("headPattern").onclick = report(headData, async () => {
    const [l, h] = head();
    if (!cap) await captureText();
    const key = cap.capture;
    const d = await api(
      "/api/infer/" + key + "/head/" + l + "/" + h + "?grouped=true",
    );
    if (key !== cap.capture || l !== head()[0] || h !== head()[1]) return;
    headData.replaceChildren(el("h3", "L" + l + " H" + h + " · " + d.kind));
    const canvas = el("canvas");
    canvas.className = "heatmap";
    const size = d.tokens.length;
    canvas.width = canvas.height = Math.max(256, Math.min(1024, size * 16));
    const scale = canvas.width / size,
      ctx = canvas.getContext("2d");
    function matrix(chosen) {
      ctx.fillStyle = "#152125";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      for (let i = 0; i < size; i++)
        for (let j = 0; j <= i; j++) {
          const v = d.weights[i][j];
          ctx.fillStyle =
            v < 0
              ? "rgba(247,116,175," + Math.sqrt(-v) + ")"
              : "rgba(104,221,184," + Math.sqrt(v) + ")";
          ctx.fillRect(
            j * scale,
            i * scale,
            Math.ceil(scale),
            Math.ceil(scale),
          );
        }
      ctx.strokeStyle = "white";
      ctx.strokeRect(0, chosen * scale, canvas.width, scale);
    }
    const info = el("div");
    function show(i) {
      matrix(i);
      info.replaceChildren(
        el(
          "p",
          "Query " +
            i +
            " · " +
            d.tokens[i] +
            " · write norm " +
            d.writes[i].toFixed(3),
        ),
      );
      showTokens(info, d.tokens, d.weights[i], i);
    }
    canvas.onclick = (e) =>
      show(
        Math.min(
          size - 1,
          Math.floor((e.offsetY / canvas.clientHeight) * size),
        ),
      );
    headData.append(
      canvas,
      info,
      el(
        "p",
        "Relative head reconstruction error · " +
          (100 * d.relative_reconstruction_error).toFixed(2) +
          "%",
      ),
    );
    const row = d.positions.findIndex((end) => end >= position);
    show(position < 0 || row < 0 ? size - 1 : row);
    map.selectHead(l, h);
  });
  get("headLinks").onclick = report(headData, async () => {
    const [l, h] = head(),
      url = "/api/head/" + l + "/" + h,
      data = await api(url + "/links"),
      summary = await api(url + "/summary");
    headData.replaceChildren();
    for (const [role, rows] of Object.entries(data)) {
      headData.append(
        el("h3", role.toUpperCase()),
        el("p", (summary[role] || []).join(", ")),
      );
      neighborButtons(headData, rows);
    }
    overview();
    map.highlight(Object.values(data).flat());
    map.selectHead(l, h);
    map.edges(
      Object.entries(data).flatMap(([role, rows]) =>
        rows.slice(0, 10).map((r) => ({
          role,
          z: r.z,
          hop: 1,
          source: role === "o" ? [l, h, "head"] : [r.layer, r.neuron],
          target: role === "o" ? [r.layer, r.neuron] : [l, h, "head"],
        })),
      ),
    );
  });
  get("headDrive").onclick = report(headData, async () => {
    if (!cap) throw Error("Run inference first");
    const { layer, n } = state(),
      p = position < 0 ? cap.ids.length - 1 : position;
    const result = await api(
      "/api/infer/" +
        cap.capture +
        "/drive/" +
        layer +
        "/" +
        n +
        "?position=" +
        p,
    );
    headData.replaceChildren(
      el("h3", label(layer, n) + " · " + result.activation.toFixed(3)),
    );
    for (const r of result.heads.slice(0, 6)) {
      headData.append(
        button("L" + r.layer + " H" + r.head + " · " + r.value.toFixed(3), () =>
          mapHead(r.layer, r.head),
        ),
      );
      showTokens(headData, cap.tokens.slice(0, p + 1), r.source);
    }
  });
  get("loadHeadRoles").onclick = report(get("headRoles"), async () => {
    const { layer, n } = state(),
      d = await api("/api/neuron/" + layer + "/" + n + "/heads?all_heads=true"),
      r = d.roles ?? d;
    get("headRoles").replaceChildren();
    if (d.layers)
      map.highlight(
        [],
        Object.fromEntries(
          Object.entries(d.layers).map(([k, scores]) => [
            k,
            scores.map((z) => Math.max(0, z) / 4),
          ]),
        ),
      );
    for (const [k, v] of Object.entries(r)) {
      get("headRoles").append(el("h3", k.toUpperCase()));
      neighborButtons(get("headRoles"), v, true);
    }
    overview();
    map.edges(
      Object.entries(r).flatMap(([role, items]) =>
        items.map((h) => ({
          role,
          z: h.z,
          hop: 1,
          source: role === "o" ? [h.layer, h.head, "head"] : [layer, n],
          target: role === "o" ? [layer, n] : [h.layer, h.head, "head"],
        })),
      ),
    );
  });
  get("fullCone").onclick = report(get("coneSummary"), async () => {
    const { layer, n } = state(),
      q = new URLSearchParams({
        first: get("coneFirst").value,
        k: get("coneK").value,
        zmin: get("coneZ").value,
      });
    const r = await api("/api/cone/" + layer + "/" + n + "?" + q);
    overview();
    map.edges(r.edges);
    get("coneSummary").replaceChildren(
      el("p", r.edges.length + " connections"),
    );
    for (const [role, words] of Object.entries(r.summary))
      get("coneSummary").append(el("p", role + " · " + words.join(", ")));
  });
  function changeList() {
    get("changeList").textContent = changes
      .map(
        (c) =>
          "L" +
          c.layer +
          " " +
          c.kind +
          " " +
          (c.index ?? "") +
          " " +
          c.mode +
          " " +
          c.value,
      )
      .join(" / ");
  }
  get("addChange").onclick = () => {
    const kind = get("changeKind").value,
      att = kind === "head" || kind === "attention",
      { layer, n } = state(),
      [l, h] = head();
    changes.push({
      kind,
      layer: att ? l : layer,
      index: kind === "head" ? h : kind === "neuron" ? n : null,
      mode: get("changeMode").value,
      value: +get("changeValue").value,
    });
    changeList();
  };
  get("clearChanges").onclick = () => {
    changes = [];
    changeList();
  };
  get("compareChange").onclick = report(get("comparison"), async () => {
    const { layer, n } = state(),
      s = get("probeTargets").value.trim();
    const d = await api("/api/experiment", {
      text: get("inferText").value,
      prefix: get("probePrefix").value,
      chat: get("inferChat").checked,
      changes,
      layer,
      neuron: n,
      token_ids: s ? s.split(",").map(Number) : [],
      targets: get("probeWords")
        .value.split("\n")
        .filter((s) => s.length),
      max_tokens: +get("probeLength").value,
      temperature: +get("probeTemperature").value,
      min_p: +get("probeMinP").value,
      repetition_penalty: +get("probePenalty").value,
      seed: +get("probeSeed").value,
    });
    const pane = get("comparison");
    pane.replaceChildren(
      el("h3", "KL (intervention ∥ baseline) · " + d.kl.toFixed(4)),
    );
    if (d.kl_baseline_to_intervention !== undefined)
      pane.append(
        el(
          "p",
          "KL (baseline ∥ intervention) · " +
            d.kl_baseline_to_intervention.toFixed(4),
        ),
      );
    for (const group of ["base", "changed", "raised", "lowered", "targets"]) {
      if (d[group].length)
        pane.append(
          el(
            "p",
            group +
              " · " +
              d[group]
                .slice(0, 8)
                .map((x) => {
                  if (group === "raised" || group === "lowered")
                    return (
                      x.token +
                      " (" +
                      (
                        100 *
                        (x.delta_probability ??
                          Math.exp(x.logprob) - Math.exp(x.base))
                      ).toFixed(3) +
                      " pp)"
                    );
                  if (group === "targets")
                    return (
                      (x.text || x.token) +
                      (x.first_token_only ? " [" + x.token + "]" : "") +
                      " (" +
                      x.base.toFixed(2) +
                      " → " +
                      x.logprob.toFixed(2) +
                      ")"
                    );
                  return (
                    x.token +
                    " (" +
                    (group === "base" ? x.base : x.logprob).toFixed(2) +
                    ")"
                  );
                })
                .join(", "),
          ),
        );
    }
    showTokens(pane, d.tokens, d.baseline_trace);
    showTokens(pane, d.tokens, d.trace);
    for (const [title, row] of [
      ["Baseline", d.baseline_rollout],
      ["Intervention", d.rollout],
    ])
      if (row) pane.append(el("h3", title), el("pre", row.text));
  });
  rolloutPlot({ get, el, runs, choose, selected });
  const agent = investigation({
    get,
    el,
    api,
    selected,
    choose,
    map,
    mapHead,
    setTab,
  });
  return {
    ready,
    mapHead,
    names: () => names,
    select() {
      selectionVersion++;
      syncName();
      if (tab() === "corpus") corpus();
      if (cap && tab() === "experiment")
        refreshCapture().catch((e) => (lab.textContent = e.message));
      if (controlBox.open)
        controls().catch((e) => (get("controlList").textContent = e.message));
    },
    tab(id) {
      if (id === "corpus") corpus();
      if (id === "agent") agent.open();
      if (id === "experiment" && cap)
        refreshCapture().catch((e) => (lab.textContent = e.message));
      if (id !== "experiment" && cap) {
        ++viewVersion;
        map.colors(null);
        map.highlight([]);
        get("mapLegend").textContent =
          "Lighter green = higher mass within a layer · Gray = unscored";
      }
    },
  };
}
