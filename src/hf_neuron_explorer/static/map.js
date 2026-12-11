// Each texture has exactly one dot per MLP column. Projecting whole sheets keeps
// orbit and picking inexpensive even with hundreds of thousands of neurons.
export function layerMap(
  canvas,
  config,
  runs,
  onPick,
  onHover,
  onLayer,
  onHead,
  onEdges,
) {
  const ctx = canvas.getContext("2d");
  let heat = null,
    currentLayout = null;
  function makeSheets(layout) {
    let offset = 0;
    return config.widths.map((width, layer) => {
      const cols = Math.ceil(Math.sqrt(width));
      const rows = Math.ceil(width / cols);
      const tile = document.createElement("canvas");
      tile.width = cols * 4;
      tile.height = rows * 4;
      const pen = tile.getContext("2d");
      const cells = layout?.subarray(offset, offset + width);
      offset += width;
      const ids = cells ? new Int32Array(width) : null;
      if (cells)
        cells.forEach((cell, id) => {
          ids[cell] = id;
        });
      pen.fillStyle = runs.has(layer) ? "#21342e" : "#1d2c31";
      pen.fillRect(0, 0, tile.width, tile.height);
      pen.fillStyle = "#60777d";
      function dot(n, size) {
        n = cells?.[n] ?? n;
        pen.fillRect(
          (n % cols) * 4 + 1,
          Math.floor(n / cols) * 4 + 1,
          size,
          size,
        );
      }
      for (let n = 0; n < width; n++) dot(n, 1.7);
      if (heat) {
        const start = offset - width;
        for (let n = 0; n < width; n++) {
          const v = heat[start + n];
          if (!v) continue;
          pen.fillStyle =
            "hsl(" +
            (v < 0 ? 322 : 151) +
            " 58% " +
            (30 + 58 * Math.min(1, Math.abs(v))) +
            "%)";
          dot(n, 3);
        }
      } else if (runs.has(layer)) {
        const ranking = runs.get(layer).ranking;
        const max = ranking[0]?.mass || 1;
        for (const point of ranking) {
          pen.fillStyle =
            "hsl(146 48% " + (48 + (39 * point.mass) / max) + "%)";
          dot(point.neuron, 3);
        }
      }
      return { tile, cols, rows, width, layer, cells, ids };
    });
  }
  let sheets = makeSheets(null),
    edges = [],
    dots = [],
    labels = [];
  let zoom = 1,
    angle = 0.6,
    pitch = 0.28,
    panX = 0,
    panY = 0,
    focus = config.layer,
    transforms = [],
    selection = null,
    marker = null;
  let headSpecs = [],
    headDots = [],
    arrows = [],
    overlay = [],
    headValues = {},
    headSelection = null;
  let drag = null,
    moved = false;
  function draw() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      dpr = devicePixelRatio || 1;
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    transforms = [];
    dots = [];
    labels = [];
    headDots = [];
    arrows = [];
    marker = null;
    for (const sheet of sheets) {
      const { layer, tile, cols } = sheet;
      if (focus >= 0 && focus !== layer) continue;
      const t = layer / Math.max(1, sheets.length - 1);
      const side =
        (focus >= 0
          ? Math.min(w * 0.84, h * 0.84)
          : Math.min(w * 0.5, h * 0.54) * (0.69 + 0.31 * t)) * zoom;
      const sx = side / tile.width,
        sy = side / tile.height;
      const co = Math.cos(angle),
        si = Math.sin(angle);
      const a = focus >= 0 ? sx : sx * co,
        b = focus >= 0 ? 0 : sx * si * Math.sin(pitch);
      const c = focus >= 0 ? 0 : -sy * si,
        d = focus >= 0 ? sy : sy * co * Math.sin(pitch);
      const x = w / 2 + panX + (focus >= 0 ? 0 : (t - 0.5) * 0.25 * w * zoom);
      const y =
        h / 2 +
        panY +
        (focus >= 0 ? 0 : (t - 0.5) * 0.77 * h * zoom * Math.cos(pitch));
      const tx = x - (a * tile.width + c * tile.height) / 2,
        ty = y - (b * tile.width + d * tile.height) / 2;
      const matrix = new DOMMatrix([a, b, c, d, tx, ty]);
      transforms.push({ sheet, matrix, inverse: matrix.inverse() });
      ctx.save();
      ctx.transform(a, b, c, d, tx, ty);
      if (focus < 0 && edges.length)
        ctx.globalAlpha = runs.has(layer) ? 0.72 : 0.24;
      ctx.drawImage(tile, 0, 0);
      ctx.strokeStyle = runs.has(layer) ? "#a8e5ba" : "#4b656b";
      ctx.lineWidth = 1 / sx;
      ctx.strokeRect(0, 0, tile.width, tile.height);
      if (selection?.layer === layer) {
        const cell = sheet.cells?.[selection.n] ?? selection.n;
        marker = matrix.transformPoint({
          x: (cell % cols) * 4 + 2,
          y: Math.floor(cell / cols) * 4 + 2,
        });
      }
      ctx.restore();
      if (headSpecs[layer]) {
        const count = headSpecs[layer].count,
          cols = Math.min(count, 16),
          rows = Math.ceil(count / cols);
        for (let head = 0; head < count; head++) {
          const pt = matrix.transformPoint({
            x:
              tile.width *
              (0.05 + (0.9 * (head % cols)) / Math.max(1, cols - 1)),
            y: -tile.height * (0.06 + 0.055 * (rows - Math.floor(head / cols))),
          });
          const selected =
            headSelection?.layer === layer && headSelection?.head === head;
          const strength = headValues[layer]?.[head] ?? 0;
          ctx.fillStyle = selected
            ? "#ffbf66"
            : strength > 0
              ? "hsl(191 80% " + (35 + Math.min(1, strength) * 55) + "%)"
              : focus < 0
                ? "#426477"
                : "#6ca3bb";
          const radius = focus < 0 ? (selected ? 3 : 1.35) : 3.4;
          ctx.fillRect(pt.x - radius, pt.y - radius, 2 * radius, 2 * radius);
          headDots.push({ x: pt.x, y: pt.y, layer, head });
        }
      }
      if (focus >= 0 || layer % 5 === 0 || runs.has(layer)) {
        const point = matrix.transformPoint({ x: 0, y: tile.height });
        ctx.fillStyle = runs.has(layer) ? "#b6ecc9" : "#90a5a9";
        ctx.font = "10px monospace";
        ctx.fillText("L" + layer, point.x - 28, point.y + 2);
        labels.push({ layer, x: point.x - 20, y: point.y - 2 });
      }
    }
    if (focus < 0 && edges.length) {
      const centers = new Map();
      const headsById = new Map(
        headDots.map((dot) => [dot.layer + "/" + dot.head, dot]),
      );
      function center([layer, n, kind]) {
        const key = layer + "/" + n;
        if (kind === "head") return headsById.get(key);
        if (!centers.has(key)) {
          const { sheet, matrix } = transforms[layer];
          const cell = sheet.cells?.[n] ?? n;
          const p = matrix.transformPoint({
            x: (cell % sheet.cols) * 4 + 2,
            y: Math.floor(cell / sheet.cols) * 4 + 2,
          });
          centers.set(key, { x: p.x, y: p.y, layer, n });
        }
        return centers.get(key);
      }
      for (const e of edges) {
        const a = center(e.source),
          b = center(e.target);
        if (!a || !b) continue;
        ctx.save();
        ctx.strokeStyle = e.role
          ? { q: "#b496ed", k: "#7aafe6", v: "#6cd2c9", o: "#e9a663" }[e.role]
          : e.sign > 0
            ? "#f8c971"
            : "#ef86c2";
        ctx.globalAlpha = e.hop === 1 ? 0.95 : 0.45;
        ctx.lineWidth = e.hop === 1 ? 2 : 1;
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.bezierCurveTo(
          a.x,
          a.y + (b.y - a.y) * 0.45,
          b.x,
          b.y - (b.y - a.y) * 0.45,
          b.x,
          b.y,
        );
        ctx.stroke();
        if (e.hop === 1 && Math.hypot(b.x - a.x, b.y - a.y) > 24) {
          const x = (a.x + b.x) / 2,
            y = (a.y + b.y) / 2;
          // Tangent of this cubic at its midpoint.
          ctx.translate(x, y);
          ctx.rotate(Math.atan2(0.825 * (b.y - a.y), 1.5 * (b.x - a.x)));
          ctx.fillStyle = ctx.strokeStyle;
          ctx.beginPath();
          ctx.moveTo(5, 0);
          ctx.lineTo(-3, -3);
          ctx.lineTo(-3, 3);
          ctx.closePath();
          ctx.fill();
          arrows.push({
            x,
            y,
            edge: e,
            layer: b.layer,
            ...(b.head !== undefined ? { head: b.head } : { n: b.n }),
          });
        }
        ctx.restore();
      }
      dots = [...centers.values()];
      for (const dot of dots) {
        ctx.beginPath();
        ctx.arc(dot.x, dot.y, 3.5, 0, 2 * Math.PI);
        ctx.fillStyle = "#f0f6f3";
        ctx.fill();
      }
    }
    if (marker) {
      ctx.beginPath();
      ctx.arc(marker.x, marker.y, 3.5, 0, 2 * Math.PI);
      ctx.fillStyle = "#ffd088";
      ctx.fill();
      ctx.font = "11px monospace";
      const label = "N" + selection.n;
      ctx.fillStyle = "#182024";
      ctx.fillRect(
        marker.x + 6,
        marker.y - 12,
        ctx.measureText(label).width + 8,
        18,
      );
      ctx.fillStyle = "#ffd088";
      ctx.fillText(label, marker.x + 10, marker.y + 1);
    }
    for (const row of overlay) {
      const tr = transforms.find((t) => t.sheet.layer === row.layer);
      if (!tr) continue;
      const { sheet, matrix } = tr,
        cell = sheet.cells?.[row.neuron] ?? row.neuron;
      const point = matrix.transformPoint({
        x: (cell % sheet.cols) * 4 + 2,
        y: Math.floor(cell / sheet.cols) * 4 + 2,
      });
      ctx.fillStyle = row.value < 0 ? "#ef86c2" : "#ffcc75";
      ctx.fillRect(point.x - 2, point.y - 2, 4, 4);
    }
  }
  function hit(e) {
    const bounds = canvas.getBoundingClientRect();
    const pos = { x: e.clientX - bounds.left, y: e.clientY - bounds.top };
    if (
      focus < 0 &&
      marker &&
      Math.hypot(pos.x - marker.x, pos.y - marker.y) < 5
    )
      return { ...selection, ...pos };
    for (const dot of dots) {
      if (Math.hypot(dot.x - pos.x, dot.y - pos.y) < 6)
        return { ...dot, ...pos };
    }
    const arrow = arrows.find((p) => Math.hypot(p.x - pos.x, p.y - pos.y) < 6);
    if (arrow) return { ...arrow, ...pos };
    let closest = null,
      dist = focus < 0 ? 6 : 20;
    for (const head of headDots) {
      const d = (head.x - pos.x) ** 2 + (head.y - pos.y) ** 2;
      if (d < dist) {
        dist = d;
        closest = head;
      }
    }
    if (closest) return { ...closest, ...pos };
    for (let i = transforms.length - 1; i >= 0; i--) {
      const { sheet, inverse } = transforms[i],
        p = inverse.transformPoint(pos);
      if (
        p.x < 0 ||
        p.y < 0 ||
        p.x >= sheet.tile.width ||
        p.y >= sheet.tile.height
      )
        continue;
      const n = Math.floor(p.y / 4) * sheet.cols + Math.floor(p.x / 4);
      if (n < sheet.width)
        return { layer: sheet.layer, n: sheet.ids?.[n] ?? n, ...pos };
    }
    return null;
  }
  function scale(factor) {
    zoom = Math.max(0.5, Math.min(5, zoom * factor));
    draw();
  }
  canvas.onwheel = (e) => {
    e.preventDefault();
    scale(e.deltaY > 0 ? 0.9 : 1.1);
    onHover(null);
  };
  canvas.onpointerdown = (e) => {
    drag = {
      x: e.clientX,
      y: e.clientY,
      a: angle,
      p: pitch,
      px: panX,
      py: panY,
      pan: focus >= 0 || e.shiftKey || e.button === 2,
    };
    moved = false;
    canvas.setPointerCapture(e.pointerId);
  };
  canvas.onpointermove = (e) => {
    if (
      drag &&
      (moved || Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 3)
    ) {
      moved = true;
      if (drag.pan) {
        panX = drag.px + e.clientX - drag.x;
        panY = drag.py + e.clientY - drag.y;
      } else {
        angle = drag.a + (e.clientX - drag.x) * 0.008;
        pitch = Math.max(
          0.08,
          Math.min(1.42, drag.p + (e.clientY - drag.y) * 0.006),
        );
      }
      draw();
      onHover(null);
    } else if (!drag) onHover(hit(e));
  };
  canvas.onpointerup = (e) => {
    if (!moved && drag) {
      const rect = canvas.getBoundingClientRect();
      const label = labels.find(
        (p) =>
          Math.abs(e.clientX - rect.left - p.x) < 10 &&
          Math.abs(e.clientY - rect.top - p.y) < 6,
      );
      if (label && focus < 0) onLayer(label.layer);
      else {
        const p = hit(e);
        if (p && p.head !== undefined) onHead(p.layer, p.head);
        else if (p) onPick(p.layer, p.n);
      }
    }
    drag = null;
  };
  canvas.onpointercancel = () => {
    drag = null;
  };
  canvas.oncontextmenu = (e) => e.preventDefault();
  function centerSelected() {
    if (!selection || !marker) return;
    const factor = Math.max(1, 2.4 / zoom),
      cx = canvas.clientWidth / 2,
      cy = canvas.clientHeight / 2;
    panX = (panX + cx - marker.x) * factor;
    panY = (panY + cy - marker.y) * factor;
    zoom *= factor;
    draw();
  }
  canvas.ondblclick = centerSelected;
  canvas.onpointerleave = () => onHover(null);
  new ResizeObserver(draw).observe(canvas);
  return {
    scale,
    centerSelected,
    heads(specs) {
      headSpecs = specs;
      draw();
    },
    selectHead(layer, head) {
      headSelection = { layer, head };
      draw();
    },
    highlight(neurons, heads = {}) {
      overlay = neurons;
      headValues = heads;
      draw();
    },
    layout(cells) {
      currentLayout = cells;
      sheets = makeSheets(cells);
      draw();
    },
    colors(values) {
      heat = values;
      sheets = makeSheets(currentLayout);
      draw();
    },
    edges(value) {
      edges = value;
      onEdges(focus < 0 ? edges : []);
      draw();
    },
    focus(layer) {
      focus = layer;
      onEdges(focus < 0 ? edges : []);
      zoom = 1;
      angle = 0.6;
      pitch = 0.28;
      panX = panY = 0;
      draw();
    },
    select(layer, n) {
      selection = { layer, n };
      draw();
    },
  };
}
