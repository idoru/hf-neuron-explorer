import { localFetch } from "./urls.js";

export function rolloutPlot({ get, el, runs, choose, selected }) {
  const canvas = get("scatter"),
    ctx = canvas.getContext("2d"),
    datasets = new Map();
  let data,
    layer,
    hover = -1,
    zoom = 1,
    cx = 0.5,
    cy = 0.5,
    drag,
    moved,
    version = 0,
    bins = new Map();
  const color = get("scatterColor");
  const index = { kind: 1, neuron: 2, prompt: 3, dose: 4 };
  function position(x, y) {
    return [
      (x - cx) * zoom * canvas.clientWidth * 0.9 + canvas.clientWidth / 2,
      (cy - y) * zoom * canvas.clientHeight * 0.88 + canvas.clientHeight / 2,
    ];
  }
  function draw() {
    if (!data || get("scatterPanel").hidden) return;
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      ratio = devicePixelRatio;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    bins = new Map();
    const palette = new Map();
    for (let i = 0; i < data.rows.length; i++) {
      const row = data.rows[i],
        [x, y] = position(...data.xy[i]);
      if (x < 0 || y < 0 || x > w || y > h) continue;
      const key = String(row[index[color.value]]);
      if (!palette.has(key)) {
        let hash = 0;
        for (const ch of key) hash = Math.imul(hash, 31) + ch.charCodeAt(0);
        palette.set(
          key,
          "hsl(" + ((Math.abs(hash) * 137.51) % 360) + " 70% 65%)",
        );
      }
      ctx.fillStyle = palette.get(key);
      ctx.fillRect(
        x - 1.4,
        y - 1.4,
        data.rows.length > 5000 ? 2 : 4,
        data.rows.length > 5000 ? 2 : 4,
      );
      const cell = Math.floor(x / 12) + "," + Math.floor(y / 12);
      if (!bins.has(cell)) bins.set(cell, []);
      bins.get(cell).push(i);
    }
    if (hover >= 0) {
      const [x, y] = position(...data.xy[hover]);
      ctx.strokeStyle = "white";
      ctx.beginPath();
      ctx.arc(x, y, 6, 0, Math.PI * 2);
      ctx.stroke();
    }
  }
  function fit() {
    zoom = 1;
    cx = 0.5;
    cy = 0.5;
    hover = -1;
    draw();
  }
  async function load() {
    const target = +get("scatterLayer").value;
    const current = ++version;
    data = null;
    hover = -1;
    get("scatterRow").hidden = true;
    get("scatterCount").textContent = "Loading embeddings…";
    try {
      if (!datasets.has(target)) {
        const r = await localFetch("/api/embeddings/" + target);
        if (!r.ok) throw Error((await r.json()).detail);
        datasets.set(target, await r.json());
      }
      if (current !== version) return;
      layer = target;
      data = datasets.get(target);
      get("scatterCount").textContent =
        data.rows.length.toLocaleString() + " rollouts · BGE / UMAP";
      fit();
    } catch (e) {
      if (current === version) get("scatterCount").textContent = e.message;
    }
  }
  for (const l of [...runs.keys()].sort((a, b) => a - b))
    get("scatterLayer").add(new Option("L" + l, l));
  get("mapMode").onchange = () => {
    const shown = get("mapMode").value === "embeddings";
    get("stage").closest(".mapPanel").classList.toggle("showEmbeddings", shown);
    get("stage").hidden = shown;
    get("scatterPanel").hidden = !shown;
    if (shown) {
      const l = selected().layer;
      if (runs.has(l)) get("scatterLayer").value = String(l);
      load();
    }
  };
  get("scatterLayer").onchange = load;
  color.onchange = draw;
  get("scatterReset").onclick = fit;
  new ResizeObserver(draw).observe(canvas);
  function nearest(x, y) {
    let d = 100,
      best = -1;
    for (let a = -1; a <= 1; a++)
      for (let b = -1; b <= 1; b++) {
        for (const i of bins.get(
          Math.floor(x / 12) + a + "," + (Math.floor(y / 12) + b),
        ) || []) {
          const [px, py] = position(...data.xy[i]),
            dist = (x - px) ** 2 + (y - py) ** 2;
          if (dist < d) {
            best = i;
            d = dist;
          }
        }
      }
    return best;
  }
  canvas.onpointerdown = (e) => {
    drag = [e.clientX, e.clientY, cx, cy];
    moved = false;
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = (e) => {
    if (!data) return;
    if (drag) {
      if (Math.hypot(e.clientX - drag[0], e.clientY - drag[1]) > 3)
        moved = true;
      if (moved) {
        cx =
          drag[2] - (e.clientX - drag[0]) / (zoom * canvas.clientWidth * 0.9);
        cy =
          drag[3] + (e.clientY - drag[1]) / (zoom * canvas.clientHeight * 0.88);
        draw();
      }
      return;
    }
    const i = nearest(e.offsetX, e.offsetY);
    if (i === hover) return;
    hover = i;
    get("scatterHover").textContent =
      i < 0 ? "" : data.rows[i].slice(1).join(" · ");
    if (data.rows.length < 5000) draw();
  };
  canvas.onpointercancel = () => {
    drag = null;
  };
  canvas.onpointerup = async (e) => {
    drag = null;
    if (moved || !data) return;
    hover = nearest(e.offsetX, e.offsetY);
    if (hover < 0) return;
    const [id, kind, n, prompt, dose] = data.rows[hover],
      l = layer,
      request = ++version;
    const row = get("scatterRow");
    row.hidden = false;
    row.textContent = "Loading rollout…";
    draw();
    try {
      const res = await localFetch("/api/rollout/" + l + "/" + id);
      if (!res.ok) throw Error(res.statusText);
      const r = await res.json();
      if (request !== version) return;
      row.replaceChildren(
        el(
          "h3",
          [kind, kind === "baseline" ? "" : "N" + n, prompt, dose].join(" · "),
        ),
        el("pre", r.text),
        el("small", r.trace.token_ids.length + " tokens · " + r.trace.finish),
      );
      if (kind === "neuron") {
        const b = el("button", "Open neuron");
        b.onclick = () => choose(l, n);
        row.append(b);
      }
    } catch (err) {
      row.textContent = err.message;
    }
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    zoom = Math.min(40, Math.max(0.4, zoom * (e.deltaY < 0 ? 1.2 : 1 / 1.2)));
    draw();
  };
}
