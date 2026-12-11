import { layerMap, LINKED_LAYERS, endpointName } from "./map.js";
import { workbench } from "./workbench.js";
import { language } from "./language.js";
import { transportReadout } from "./transport.js";
import { localFetch } from "./urls.js";
import { depthPanel } from "./depth.js";
import { edgeExperiment } from "./edge-test.js";

const $ = (id) => document.getElementById(id);
const node = (tag, text, cls) => {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  return el;
};
const signed = (dose) => (dose > 0 ? "+" + dose : String(dose));
async function api(url, data) {
  const res = await localFetch(
    url,
    data
      ? {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(data),
        }
      : {},
  );
  if (!res.ok)
    throw Error((await res.json().catch(() => ({}))).detail || res.statusText);
  return res.json();
}
function error(err) {
  $("error").hidden = false;
  $("error").textContent = err.message;
}
const cache = new Map();
function lens(layer, n) {
  const key = layer + "/" + n;
  if (!cache.has(key))
    cache.set(
      key,
      api("/api/lens/" + key).catch((err) => {
        cache.delete(key);
        throw err;
      }),
    );
  return cache.get(key);
}
async function start() {
  const setEdge = edgeExperiment($, node, api);
  const primary = await api("/api/run");
  const { config, ranking, published_atlas } = primary;
  $("layout").querySelector('[value="reads"]').hidden = !primary.read_layout;
  if (primary.write_layout_source)
    $("layout").querySelector('[value="writes"]').title =
      primary.write_layout_source;
  function showStudies(studies) {
    const picker = $("studySelect");
    picker.hidden = studies.length < 2;
    if (picker.hidden) return;
    const options = studies.map((study) => {
      let label = study.name;
      if (study.layer !== undefined)
        label +=
          " · L" +
          study.layer +
          " · " +
          study.neurons.toLocaleString() +
          " neurons · " +
          study.max_tokens +
          " tokens";
      if (study.status === "measuring")
        label +=
          " · " +
          study.completed.toLocaleString() +
          "/" +
          study.jobs.toLocaleString() +
          " rollouts";
      else if (study.status !== "ready") label += " · " + study.status;
      const option = new Option(label, study.path);
      option.disabled =
        study.status !== "ready" &&
        !(study.status === "measuring" && study.completed > 0) &&
        study.path !== primary.study_path;
      return option;
    });
    picker.replaceChildren(...options);
    picker.value = primary.study_path;
    picker.onchange = () =>
      location.assign(picker.value.replace(/\/$/, "") + "/");
  }
  showStudies(primary.studies || []);
  depthPanel($, node, api, primary);
  const runs = new Map(
    [primary, ...Object.values(primary.layers || {})].map((r) => [
      r.config.layer,
      r,
    ]),
  );
  const scores = new Map(
    [...runs].map(([l, r]) => [
      l,
      new Map(r.ranking.map((s) => [s.neuron, s])),
    ]),
  );
  if (primary.depth_discovery || primary.studies?.length) {
    $("reloadLayers").onclick = () => {
      const url = new URL(location.href);
      url.searchParams.set("layer", layer);
      url.searchParams.set("neuron", n);
      location.assign(url);
    };
    setInterval(async () => {
      if (document.hidden) return;
      try {
        let changed = false;
        if (primary.depth_discovery) {
          const layers = await api("/api/layers");
          changed = layers.some((l) => !runs.has(l));
        }
        if (primary.studies?.length) {
          const studies = await api("/api/studies");
          showStudies(studies);
          const current = studies.find((s) => s.path === primary.study_path);
          if (
            primary.saved_conditions &&
            current &&
            (current.completed > primary.completed ||
              current.status === "ready")
          ) {
            $("reloadLayers").textContent = "Load new sweep results";
            changed = true;
          }
        }
        $("reloadLayers").hidden = !changed;
      } catch {
        /* A temporary connection loss leaves the current run usable. */
      }
    }, 30000);
  }
  let layer = config.layer,
    n = ranking[0]?.neuron ?? config.neurons[0],
    tab = "rollouts";
  const params = new URLSearchParams(location.search);
  if (
    /^\d+$/.test(params.get("layer") || "") &&
    /^\d+$/.test(params.get("neuron") || "")
  ) {
    const l = Number(params.get("layer")),
      id = Number(params.get("neuron"));
    if (l < config.widths.length && id < config.widths[l]) {
      layer = l;
      n = id;
    }
  }
  let rollouts = [],
    comparison = null,
    histories = [[], [], []],
    epoch = 0,
    hoverTimer,
    hoverPoint,
    hoverBusy = false,
    chatEpoch = 0,
    chatRequest = null;
  const focus = $("focus"),
    prompt = $("prompt"),
    dose = $("dose");
  $("model").textContent =
    config.model.split("/").pop() + " · " + config.widths.length + " layers";
  focus.add(new Option("Cross-layer map", "-1"));
  focus.add(new Option("Linked layers", String(LINKED_LAYERS)));
  config.widths.forEach((_, i) => {
    const label = runs.has(i) ? "sweep results" : "unswept";
    focus.add(new Option("Layer " + i + " · " + label, i));
  });
  function selectPrompts(current) {
    const selected = prompt.value;
    prompt.replaceChildren(
      ...Object.entries(current).map(([id, text]) => new Option(text, id)),
    );
    if (Object.hasOwn(current, selected)) prompt.value = selected;
    else if (Object.hasOwn(current, "who")) prompt.value = "who";
  }
  function samples() {
    const panel = $("samples");
    panel.replaceChildren();
    if (comparison?.rank) {
      const pair = comparison.rank;
      const report = node("a", "Download Spark verification");
      report.href = new URL("reports/verification.md", import.meta.url);
      panel.append(
        node(
          "p",
          "Rank · HF " +
            pair.hf_rank +
            " / " +
            comparison.engine +
            " " +
            pair.reference_rank +
            (comparison.rho == null
              ? ""
              : " · Study Spearman ρ " + comparison.rho.toFixed(3)),
        ),
        report,
      );
    }
    const display = rollouts.filter(
      (r) =>
        r.prompt === prompt.value &&
        (dose.value === "all" || r.dose === Number(dose.value)),
    );
    if (!rollouts.some((r) => r.kind === "neuron"))
      panel.append(node("p", "No steered rollouts saved for this neuron."));
    for (const r of display) {
      const card = node("article");
      card.append(
        node(
          "span",
          r.kind === "baseline"
            ? "0 · baseline"
            : signed(r.dose) + " · steered",
          "pill",
        ),
        node("pre", r.text),
      );
      const detail = node("details");
      if (r.reference) {
        const other = node("details");
        other.append(
          node(
            "summary",
            comparison.engine +
              " · " +
              (r.reference.identical
                ? "Identical token sequence"
                : r.reference.shared_prefix + " shared prefix tokens"),
          ),
          node("pre", r.reference.text),
        );
        card.append(other);
      }
      detail.append(
        node(
          "summary",
          r.trace.token_ids.length + " tokens · " + r.trace.finish,
        ),
      );
      detail.ontoggle = () => {
        if (!detail.open || detail.childElementCount > 1) return;
        detail.append(
          node(
            "pre",
            r.trace.token_ids
              .map(
                (id, i) =>
                  i +
                  1 +
                  "  id " +
                  id +
                  "  log p " +
                  r.trace.logprob[i].toFixed(3) +
                  "  alternatives " +
                  r.trace.top_ids[i]
                    .map(
                      (v, k) =>
                        v + " (" + r.trace.top_lps[i][k].toFixed(2) + ")",
                    )
                    .join(", "),
              )
              .join("\n"),
          ),
        );
      };
      card.append(detail);
      panel.append(card);
    }
  }
  function filters() {
    const prev = dose.value;
    dose.replaceChildren(new Option("All doses", "all"));
    [
      ...new Set(
        rollouts.filter((r) => r.prompt === prompt.value).map((r) => r.dose),
      ),
    ]
      .sort((a, b) => a - b)
      .forEach((d) => dose.add(new Option(signed(d), d)));
    if ([...dose.options].some((o) => o.value === prev)) dose.value = prev;
    samples();
  }
  async function showLens() {
    const version = epoch,
      panel = $("lenses");
    panel.replaceChildren(node("p", "Computing lenses…"));
    try {
      const [l, indexed] = await Promise.all([
        lens(layer, n),
        published_atlas ? api("/api/published/" + layer + "/" + n) : null,
      ]);
      if (version !== epoch) return;
      panel.replaceChildren();
      for (const [key, name] of [
        ["steer", "Steer lens"],
        ["logit", "Logit lens"],
      ]) {
        const card = node("article");
        card.append(node("h3", name));
        for (const pol of ["positive", "negative"]) {
          card.append(
            node(
              "span",
              (pol === "positive" ? "+" : "−") +
                (key === "steer"
                  ? l.dose + " · KL " + l[pol].kl.toFixed(3)
                  : " pole"),
              "pill",
            ),
          );
          const chips = node("div", undefined, "tokens");
          for (const t of key === "steer" ? l[pol].tokens : l.logit[pol]) {
            const chip = node("span", t.token);
            chip.title = "ID " + t.id + " · " + t.score.toFixed(3);
            chips.append(chip);
          }
          card.append(chips);
        }
        panel.append(card);
      }
      if (indexed) {
        for (const name of ["R", "S", "J++"].filter(
          (k) => indexed[k]?.up?.length,
        )) {
          const card = node("article");
          card.append(
            node(
              "h3",
              name + " lens · " + (primary.atlas_label || "published index"),
            ),
          );
          for (const side of ["up", "down"]) {
            card.append(
              node("span", side === "up" ? "+ pole" : "− pole", "pill"),
            );
            const chips = node("div", undefined, "tokens");
            indexed[name][side].forEach((t) => chips.append(node("span", t)));
            card.append(chips);
          }
          panel.append(card);
        }
      }
      if (primary.live_transports)
        panel.append(transportReadout(node, api, layer, n));
      const download = node("a", "Download measured readouts (JSON)");
      download.href = new URL(
        "api/readouts/" + layer + "/" + n,
        import.meta.url,
      );
      download.download = "L" + layer + "-N" + n + "-readouts.json";
      panel.append(download);
    } catch (err) {
      if (epoch === version) panel.replaceChildren(node("p", err.message));
    }
  }
  function chatView() {
    const cols = $("columns");
    cols.replaceChildren();
    histories.forEach((history, i) => {
      const col = node("article");
      col.append(
        node(
          "span",
          [
            ($("chatMode").value === "scale" ? "×−" : "−") +
              $("chatDose").value,
            ($("chatMode").value === "scale" ? "×1" : "0") + " · baseline",
            ($("chatMode").value === "scale" ? "×" : "+") + $("chatDose").value,
          ][i],
          "pill",
        ),
      );
      for (const msg of history)
        col.append(node("div", msg.role, "turn"), node("pre", msg.content));
      cols.append(col);
    });
  }
  function clearChat() {
    chatEpoch++;
    chatRequest?.abort();
    $("stopChat").disabled = true;
    histories = [[], [], []];
    $("send").disabled = false;
    $("chatStatus").textContent = "";
    $("chatReadout").replaceChildren();
    chatView();
  }
  async function pick(l, id) {
    $("error").hidden = true;
    layer = l;
    n = id;
    epoch++;
    const version = epoch;
    map.select(l, id);
    renderRanks(l);
    $("unit").textContent = "L" + l + " / N" + id;
    $("jump").elements[0].value = "L" + l + " N" + id;
    document.querySelector("#ranking .selected")?.classList.remove("selected");
    $("rank-" + id)?.classList.add("selected");
    rollouts = [];
    comparison = null;
    clearChat();
    $("samples").replaceChildren(node("p", "Loading rollouts…"));
    if (tab === "lenses") showLens();
    bench.select();
    refreshGraph();
    try {
      const details = await api("/api/neuron/" + l + "/" + id);
      if (version === epoch) {
        rollouts = details.rollouts;
        comparison = details.comparison;
        selectPrompts(runs.get(l)?.config.prompts || config.prompts);
        filters();
      }
    } catch (err) {
      if (version === epoch) error(err);
    }
  }
  async function hoverLens() {
    if (!hoverPoint || hoverBusy) return;
    const p = hoverPoint;
    hoverBusy = true;
    try {
      if (published_atlas) {
        const indexed = await api("/api/published/" + p.layer + "/" + p.n);
        if (p === hoverPoint) {
          for (const name of ["Steer", "R"].filter(
            (k) => indexed[k]?.up?.length,
          )) {
            for (const side of ["up", "down"]) {
              $("tip").textContent +=
                "\n" +
                name +
                (side === "up" ? " + " : " − ") +
                indexed[name][side]
                  .slice(0, 3)
                  .map((t) => t.trim())
                  .join(" · ");
            }
          }
        }
        return;
      }
      const l = await lens(p.layer, p.n);
      if (p === hoverPoint)
        $("tip").textContent +=
          "\n+ " +
          l.positive.tokens
            .slice(0, 3)
            .map((t) => t.token.trim())
            .join(" · ") +
          "\n− " +
          l.negative.tokens
            .slice(0, 3)
            .map((t) => t.token.trim())
            .join(" · ");
    } catch (err) {
      if (p === hoverPoint) $("tip").textContent += "\n" + err.message;
    } finally {
      hoverBusy = false;
      if (hoverPoint && p !== hoverPoint) hoverLens();
    }
  }
  function hover(p) {
    if (p?.edge || p?.head !== undefined) {
      clearTimeout(hoverTimer);
      hoverPoint = null;
      const tip = $("tip");
      tip.hidden = false;
      if (p.edge) {
        const edge = p.edge;
        tip.textContent =
          endpointName(edge.source) +
          " → " +
          endpointName(edge.target) +
          (edge.role
            ? " · " + edge.role.toUpperCase()
            : edge.sign > 0
              ? " · +"
              : " · −") +
          (Number.isFinite(edge.z) ? " · z " + edge.z.toFixed(1) : "");
      } else
        tip.textContent = "L" + p.layer + " H" + p.head + " · attention head";
      tip.style.left =
        Math.max(
          0,
          Math.min(p.x + 10, $("stage").clientWidth - tip.offsetWidth - 4),
        ) + "px";
      tip.style.top = Math.max(0, p.y - tip.offsetHeight - 8) + "px";
      return;
    }
    if (p && hoverPoint?.layer === p.layer && hoverPoint.n === p.n) return;
    hoverPoint = p;
    clearTimeout(hoverTimer);
    const tip = $("tip");
    tip.hidden = !p;
    if (!p) return;
    const score = scores.get(p.layer)?.get(p.n);
    tip.textContent =
      "L" +
      p.layer +
      " / N" +
      p.n +
      (score ? " · mass " + score.mass : "") +
      (bench.names()[p.layer + "/" + p.n]
        ? " · " + bench.names()[p.layer + "/" + p.n]
        : "");
    tip.style.left =
      Math.max(0, Math.min(p.x + 12, $("stage").clientWidth - 250)) + "px";
    tip.style.top =
      Math.max(0, Math.min(p.y + 12, $("stage").clientHeight - 80)) + "px";
    hoverTimer = setTimeout(hoverLens, 450);
  }
  const inspectLink = $("inspectLink");
  let displayedEdges = [];
  function resetSpacingControl() {
    $("spacing").value = 1;
    $("spacingValue").value = "1×";
  }
  function fitMap() {
    resetSpacingControl();
    map.fit();
    hover(null);
  }
  function mapHelp(edge) {
    const visibleLayers = edge
      ? new Set([edge.source[0], edge.target[0]]).size
      : +focus.value === LINKED_LAYERS
        ? new Set([
            layer,
            ...displayedEdges.flatMap((e) => [e.source[0], e.target[0]]),
          ]).size
        : config.widths.length;
    $("mapExtent").hidden = +focus.value >= 0;
    $("mapExtent").textContent =
      visibleLayers + " / " + config.widths.length + " layers";
    $("spacing").disabled = visibleLayers < 2;
    $("mapHelp").textContent = edge
      ? "The ring marks the destination. Click either endpoint label to follow it."
      : +focus.value >= 0 || $("dragMode").value === "pan"
        ? "Drag to pan. Scroll or pinch to zoom."
        : "Drag near the center to tilt or around the rim to roll. Click a line to inspect it.";
  }
  function inspect(edge) {
    inspectLink.value = String(displayedEdges.indexOf(edge));
    $("spacing").max = edge ? "1.5" : "4";
    resetSpacingControl();
    map.inspect(edge);
    mapHelp(edge);
    hover(null);
  }
  const map = layerMap(
    $("map"),
    config,
    runs,
    pick,
    hover,
    openLayer,
    (l, h) => bench.mapHead(l, h),
    (edges) => {
      displayedEdges = edges;
      $("spacing").max = "4";
      const options = edges.map((edge, i) => {
        const sign = edge.role?.toUpperCase() || (edge.sign > 0 ? "+" : "−");
        const z = Number.isFinite(edge.z) ? " · z " + edge.z.toFixed(1) : "";
        return new Option(
          endpointName(edge.source) +
            " → " +
            endpointName(edge.target) +
            " · " +
            sign +
            z,
          i,
        );
      });
      inspectLink.replaceChildren(
        new Option("All connections", "-1"),
        ...options,
      );
      $("mapConnection").hidden = !edges.length;
      mapHelp(null);
      const roles = edges.some((e) => e.role);
      $("edgeKey").hidden = !edges.length || roles;
      $("roleKey").hidden = !roles;
    },
    inspect,
    fitMap,
    (value) => {
      $("stackView").value = value;
    },
  );
  inspectLink.onchange = () =>
    inspect(displayedEdges[+inspectLink.value] || null);
  const bench = workbench({
    get: $,
    el: node,
    api,
    runs,
    config,
    choose,
    map,
    selected: () => ({ layer, n }),
    overview: () => {
      graphRequest++;
      viewLayer(-1);
    },
    tab: () => tab,
  });
  let listedLayer,
    graphRequest = 0,
    searchRequest = 0;
  const layouts = new Map();
  const graphCache = new Map();
  function measuredRanges() {
    const groups = [];
    for (const id of [...runs.keys()].sort((a, b) => a - b)) {
      const last = groups.at(-1);
      if (last && id === last[1] + 1) last[1] = id;
      else groups.push([id, id]);
    }
    return groups
      .map(([lo, hi]) => (lo === hi ? String(lo) : lo + "–" + hi))
      .join(", ");
  }
  function viewLayer(id) {
    focus.value = String(id);
    resetSpacingControl();
    map.focus(id);
    $("stackControl").hidden =
      $("dragControl").hidden =
      $("spacingControl").hidden =
        id >= 0;
    hover(null);
    if (runs.has(id)) {
      $("coverage").textContent =
        runs.get(id).ranking.length.toLocaleString() +
        " of " +
        config.widths[id].toLocaleString() +
        " neurons scored";
    } else if (id < 0) {
      $("coverage").textContent = "Measured layers " + measuredRanges();
    } else {
      $("coverage").textContent =
        "Unswept layer · Select a neuron for live lenses or chat";
    }
  }
  function renderRanks(id) {
    if (listedLayer === id) return;
    listedLayer = id;
    const data = runs.get(id);
    const measuring = Boolean(data?.saved_conditions);
    $("rankTitle").textContent =
      (measuring ? "Saved neurons · Layer " : "Ranked neurons · Layer ") + id;
    const headings = measuring
      ? ["Neuron", "Saved conditions"]
      : ["Rank", "Neuron", "Mass", "Null %", "Cluster"];
    const header = node("tr");
    headings.forEach((label) => header.append(node("th", label)));
    $("rankHead").replaceChildren(header);
    $("count").textContent = data
      ? (measuring
          ? "Ranking after sweep · "
          : data.ranking.length.toLocaleString() + " ranked · ") +
        data.completed.toLocaleString() +
        " rollouts · cap " +
        data.config.max_tokens +
        " tokens"
      : "Unswept layer";
    const fragment = document.createDocumentFragment();
    const query = $("rankFilter").value.trim().toLowerCase();
    (data?.saved_conditions || data?.ranking || []).forEach((r, i) => {
      const name = bench.names()[id + "/" + r.neuron] || "";
      const words = (r.words || []).map((w) => w[0]);
      if (
        query &&
        ![String(r.neuron), name, ...words].some((s) =>
          s.toLowerCase().includes(query),
        )
      )
        return;
      const tr = node("tr");
      tr.id = "rank-" + r.neuron;
      tr.tabIndex = 0;
      const label = [r.neuron, name].filter((v) => v !== "").join(" ");
      const cells = measuring
        ? [label, r.conditions + " / " + data.config.design.length]
        : [
            i + 1,
            label,
            r.mass.toFixed(2),
            (100 * r.null_pct).toFixed(0) + "%",
            words.slice(0, 4).join(", "),
          ];
      cells.forEach((value) => tr.append(node("td", value)));
      tr.onclick = () => {
        choose(id, r.neuron);
      };
      tr.onkeydown = (e) => {
        if (e.key === "Enter") tr.click();
      };
      fragment.append(tr);
    });
    $("ranking").replaceChildren(fragment);
  }
  function choose(l, neuron) {
    if (+focus.value >= 0 && +focus.value !== l) viewLayer(l);
    pick(l, neuron);
  }
  function openLayer(id) {
    if (id === LINKED_LAYERS && !$("hops").selectedIndex) $("hops").value = "1";
    viewLayer(id);
    if (id >= 0 && id !== layer) {
      pick(
        id,
        runs.get(id)?.ranking[0]?.neuron ?? Math.min(n, config.widths[id] - 1),
      );
    } else refreshGraph();
  }
  async function refreshGraph() {
    const version = ++graphRequest,
      hops = +$("hops").value;
    map.edges([]);
    setEdge(layer, n);
    if (tab !== "connections" && (+focus.value >= 0 || !hops)) return;
    const panel = $("neighbors");
    panel.replaceChildren(node("p", "Loading weight connections…"));
    const key = layer + "/" + n + "?hops=" + Math.max(1, hops);
    try {
      if (!graphCache.has(key))
        graphCache.set(
          key,
          api("/api/connections/" + key).catch((e) => {
            graphCache.delete(key);
            throw e;
          }),
        );
      const data = await graphCache.get(key);
      if (graphRequest !== version) return;
      setEdge(layer, n, data);
      map.edges(hops ? data.edges : []);
      panel.replaceChildren(node("p", data.source));
      for (const [side, title] of [
        ["up", "Upstream writers"],
        ["down", "Downstream readers"],
      ]) {
        panel.append(node("h3", title));
        const list = node("div", undefined, "linkList");
        for (const link of data[side]) {
          const button = node(
            "button",
            "L" +
              link.layer +
              " N" +
              link.neuron +
              " · " +
              (link.sign > 0 ? "+" : "−") +
              " · z " +
              link.z.toFixed(1),
            link.sign > 0 ? "positiveEdge" : "negativeEdge",
          );
          button.onclick = () => choose(link.layer, link.neuron);
          list.append(button);
        }
        if (!data[side].length) list.append(node("p", "Model boundary"));
        panel.append(list);
      }
    } catch (err) {
      if (graphRequest === version) {
        panel.replaceChildren(node("p", err.message));
        $("edgeKey").hidden = true;
        if (tab !== "connections") error(err);
      }
    }
  }
  $("layout").onchange = async () => {
    const kind = $("layout").value;
    $("writeKey").hidden = true;
    $("readKey").hidden = true;
    if (kind === "id") {
      map.layout(null);
      return;
    }
    try {
      if (!layouts.has(kind)) {
        const res = await localFetch("/api/layout/" + kind);
        if (!res.ok) throw Error("Layout unavailable");
        layouts.set(kind, new Int32Array(await res.arrayBuffer()));
      }
      if ($("layout").value === kind) {
        map.layout(layouts.get(kind));
        $(kind === "writes" ? "writeKey" : "readKey").hidden = false;
      }
    } catch (err) {
      if ($("layout").value === kind) {
        $("layout").value = "id";
        map.layout(null);
        error(err);
      }
    }
  };
  $("web").onclick = () => {
    if (!$("hops").selectedIndex) $("hops").value = "1";
    viewLayer(LINKED_LAYERS);
    document.querySelector('[data-tab="connections"]').click();
  };
  $("hops").onchange = () => {
    if (+$("hops").value && +focus.value >= 0) viewLayer(LINKED_LAYERS);
    else if (!+$("hops").value && +focus.value === LINKED_LAYERS) viewLayer(-1);
    refreshGraph();
  };
  $("lensFind").hidden = !published_atlas;
  async function find(e) {
    e.preventDefault();
    const version = ++searchRequest,
      matches = $("matches"),
      token = e.currentTarget.id === "lensFind";
    matches.replaceChildren(
      node(
        "p",
        token ? "Searching published lenses…" : "Measuring MLP activations…",
      ),
    );
    try {
      const id = +focus.value;
      const query = new URLSearchParams({
        q: $("term").value,
        lens: $("indexName").value,
        side: $("pole").value,
      });
      if (id >= 0) query.set("layer", id);
      const result = token
        ? await api("/api/search?" + query)
        : await api("/api/activations", {
            text: $("fireText").value,
            chat: $("fireChat").checked,
            layer: id < 0 ? null : id,
          });
      if (version !== searchRequest) return;
      matches.replaceChildren(
        node(
          "p",
          token
            ? result.total.toLocaleString() + " matches"
            : result[0]?.scaled
              ? "Peak activation relative to corpus scale"
              : "Peak activation",
        ),
      );
      const hits = token ? result.hits : result;
      map.highlight(
        hits.map((r) => ({
          layer: r.layer,
          neuron: r.neuron,
          value: token ? (r.side === "down" ? -1 : 1) : r.sign * r.score,
        })),
      );
      for (const r of hits) {
        const b = node(
          "button",
          "L" +
            r.layer +
            " N" +
            r.neuron +
            " · " +
            r.token +
            " · " +
            (token
              ? (r.lens || "") +
                " " +
                (r.side === "down" ? "−" : "+") +
                " #" +
                r.rank
              : (r.sign > 0 ? "+" : "−") +
                r.score.toFixed(2) +
                (r.scaled ? "×" : "")),
        );
        b.onclick = () => choose(r.layer, r.neuron);
        matches.append(b);
      }
    } catch (err) {
      if (version === searchRequest)
        matches.replaceChildren(node("p", err.message));
    }
  }
  $("lensFind").onsubmit = find;
  $("fires").onsubmit = find;
  focus.onchange = () => openLayer(+focus.value);
  $("in").onclick = () => map.scale(1.25);
  $("out").onclick = () => map.scale(0.8);
  $("centerNeuron").onclick = () => map.centerSelected();
  $("reset").onclick = fitMap;
  $("stackView").onchange = () => {
    map.setOrientation($("stackView").value);
    hover(null);
  };
  $("dragMode").onchange = () => {
    map.setDragMode($("dragMode").value);
    mapHelp(displayedEdges[+inspectLink.value]);
  };
  $("spacing").oninput = () => {
    const value = +$("spacing").value;
    $("spacingValue").value = value + "×";
    map.setSpacing(value);
  };
  const viewport = $("mapViewport");
  $("expandMap").hidden =
    !document.fullscreenEnabled || !viewport.requestFullscreen;
  $("expandMap").onclick = async () => {
    try {
      if (document.fullscreenElement === viewport)
        await document.exitFullscreen();
      else await viewport.requestFullscreen();
    } catch (err) {
      error(err);
    }
  };
  document.addEventListener("fullscreenchange", () => {
    $("expandMap").textContent =
      document.fullscreenElement === viewport
        ? "Exit expanded map"
        : "Expand map";
  });
  $("jump").onsubmit = (e) => {
    e.preventDefault();
    const val = $("jump").elements[0].value.trim(),
      m = val.match(/^(?:L(\d+)\s*[/, :]?\s*)?N?(\d+)$/i);
    const target = m?.[1] === undefined ? layer : Number(m[1]),
      id = Number(m?.[2]);
    if (!m || target >= config.widths.length || id >= config.widths[target]) {
      error(Error("Enter a valid neuron ID or L22 N2742"));
      return;
    }
    choose(target, id);
  };
  prompt.onchange = filters;
  dose.onchange = samples;
  document.querySelectorAll("[data-tab]").forEach(
    (btn) =>
      (btn.onclick = () => {
        tab = btn.dataset.tab;
        document
          .querySelectorAll("[data-tab]")
          .forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".pane").forEach((p) => {
          p.hidden = p.id !== tab;
        });
        if (tab === "lenses") showLens();
        if (tab === "connections") refreshGraph();
        bench.tab(tab);
      }),
  );
  $("clear").onclick = clearChat;
  $("rankFilter").oninput = () => {
    listedLayer = null;
    renderRanks(layer);
  };
  $("chatDose").onchange = clearChat;
  $("chatMode").onchange = clearChat;
  $("chatDirection").onchange = () => {
    clearChat();
    const read = $("chatDirection").value === "read";
    $("columns").hidden = read;
    $("chatReadout").hidden = !read;
    $("chatDose").disabled =
      $("chatMode").disabled =
      $("chatLength").disabled =
        read;
  };
  $("stopChat").onclick = () => chatRequest?.abort();
  $("composer").onsubmit = async (e) => {
    e.preventDefault();
    const input = $("composer").querySelector("textarea"),
      content = input.value.trim();
    if (
      !content ||
      !$("chatDose").reportValidity() ||
      !$("chatLength").reportValidity() ||
      $("send").disabled
    )
      return;
    const version = chatEpoch,
      pending = histories.map((h) => [...h, { role: "user", content }]);
    if ($("chatDirection").value === "read") {
      $("send").disabled = true;
      $("chatStatus").textContent = "Reading token activations…";
      try {
        const d = await api("/api/read/" + layer + "/" + n, {
          text: content,
          chat: true,
        });
        if (version !== chatEpoch) return;
        const card = node("article"),
          strip = node("div", undefined, "traceTokens"),
          peak = Math.max(1e-8, ...d.units.map((u) => Math.abs(u.peak)));
        card.append(node("h3", content), strip);
        for (const u of d.units) {
          const t = node("span", u.text);
          t.title = u.values.map((v) => v.toFixed(4)).join(", ");
          t.style.backgroundColor =
            (u.peak < 0 ? "rgba(233,103,175," : "rgba(68,176,133,") +
            (Math.abs(u.peak) / peak) * 0.8 +
            ")";
          strip.append(t);
        }
        $("chatReadout").append(card);
        input.value = "";
        $("chatStatus").textContent = "";
      } catch (err) {
        if (version === chatEpoch) $("chatStatus").textContent = err.message;
      } finally {
        if (version === chatEpoch) $("send").disabled = false;
      }
      return;
    }
    $("send").disabled = true;
    $("stopChat").disabled = false;
    chatRequest = new AbortController();
    $("chatStatus").textContent = "Generating three replies…";
    try {
      const res = await localFetch("/api/chat/stream", {
        method: "POST",
        signal: chatRequest.signal,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          layer,
          neuron: n,
          dose: +$("chatDose").value,
          mode: $("chatMode").value,
          max_tokens: +$("chatLength").value,
          histories: pending,
        }),
      });
      if (!res.ok) throw Error((await res.json()).detail || res.statusText);
      const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
      let partial = "",
        done = false,
        targets;
      while (!done) {
        const result = await reader.read();
        if (result.done)
          throw Error("Chat stream ended before all replies arrived");
        partial += result.value;
        const lines = partial.split("\n");
        partial = lines.pop();
        for (const line of lines) {
          const event = JSON.parse(line);
          if (event.error) throw Error(event.error);
          if (version !== chatEpoch) return;
          if (!targets) {
            histories = pending.map((h) => [
              ...h,
              { role: "assistant", content: "" },
            ]);
            chatView();
            targets = [...$("columns").children].map((c) => c.lastElementChild);
          }
          event.replies.forEach((s, i) => {
            histories[i].at(-1).content = s;
            targets[i].textContent = s;
          });
          done = !!event.done;
        }
      }
      input.value = "";
      $("chatStatus").textContent = "";
    } catch (err) {
      if (version === chatEpoch)
        $("chatStatus").textContent =
          err.name === "AbortError" ? "Generation stopped" : err.message;
    } finally {
      if (version === chatEpoch) {
        $("send").disabled = false;
        $("stopChat").disabled = true;
        chatRequest = null;
      }
    }
  };
  if (params.get("stack") === "horizontal") map.setOrientation("horizontal");
  viewLayer(runs.size > 1 ? LINKED_LAYERS : layer);
  const pending = [bench.ready().catch(error), pick(layer, n)];
  if (published_atlas || primary.indexed_layout) {
    $("layout").value = "writes";
    pending.push($("layout").onchange());
  }
  await Promise.all(pending);
  if (params.get("view") === "trace") $("web").click();
}
language();
start().catch(error);
