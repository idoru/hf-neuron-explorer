// Each texture has exactly one dot per MLP column. Projecting whole sheets keeps
// orbit and picking inexpensive even with hundreds of thousands of neurons.
import { mapCamera } from "./map-camera.js";
export const LINKED_LAYERS = -2;
export const endpointName = ([layer, id, kind]) =>
  "L" + layer + (kind === "head" ? " H" : " N") + id;

export function layerMap(
  canvas,
  config,
  runs,
  onPick,
  onHover,
  onLayer,
  onHead,
  onEdges,
  onInspect,
  onFit,
  onOrientation,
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
  let focus = config.layer,
    spacing = 1,
    inspected = null,
    hoveredEdge = null,
    paths = [],
    transforms = [],
    selection = null,
    marker = null;
  let headSpecs = [],
    headDots = [],
    overlay = [],
    headValues = {},
    headSelection = null;
  const camera = mapCamera(canvas, {
    draw,
    flat: () => focus >= 0,
    fit: onFit,
    center: centerSelected,
    onOrientation,
    hover(pos) {
      const item = pos && hit(pos);
      const edge = item?.edge ?? null;
      if (hoveredEdge !== edge) {
        hoveredEdge = edge;
        draw();
      }
      canvas.classList.toggle("onLink", Boolean(edge || item?.endpoint));
      onHover(item?.labelOnly ? null : item);
    },
    pick(pos) {
      const item = hit(pos);
      if (!item) return;
      if (item.edge) onInspect(item.edge);
      else if (item.labelOnly) onLayer(item.layer);
      else if (item.head !== undefined) onHead(item.layer, item.head);
      else onPick(item.layer, item.n);
    },
  });

  function draw() {
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      dpr = devicePixelRatio || 1;
    if (!w || !h) return;
    if (canvas.width !== Math.round(w * dpr))
      canvas.width = Math.round(w * dpr);
    if (canvas.height !== Math.round(h * dpr))
      canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    transforms = [];
    dots = [];
    labels = [];
    headDots = [];
    paths = [];
    marker = null;
    const activeEdges = inspected ? [inspected] : edges;
    const involved = new Set(
      activeEdges.flatMap((e) => [e.source[0], e.target[0]]),
    );
    if (!inspected && selection) involved.add(selection.layer);
    const visible =
      focus >= 0
        ? [sheets[focus]]
        : inspected || focus === LINKED_LAYERS
          ? sheets.filter((s) => involved.has(s.layer))
          : sheets;
    const { zoom } = camera;
    const {
      axes: [u, v, normal],
      frame,
    } = camera.view(visible.length);
    const sideways = focus < 0 && Math.abs(normal[0]) > Math.abs(normal[1]);
    const anchorIndex = visible.findIndex((s) => s.layer === selection?.layer);
    const anchor =
      inspected || anchorIndex < 0 || visible.length < 2
        ? 0.5
        : anchorIndex / (visible.length - 1);
    // Size one model-space unit at the last fit. Keeping this scale fixed
    // through a drag makes orbit a rigid rotation, including through the poles.
    const sheetSize = visible.length === 2 ? 0.88 : 0.65;
    function extent(dim) {
      return (
        (visible.length > 1 ? Math.abs(frame[2][dim]) : 0) +
        sheetSize * (Math.abs(frame[0][dim]) + Math.abs(frame[1][dim]))
      );
    }
    const span = Math.min((w * 0.84) / extent(0), (h * 0.8) / extent(1));
    for (let order = 0; order < visible.length; order++) {
      const index = normal[2] < 0 ? visible.length - 1 - order : order;
      const sheet = visible[index];
      const { layer, tile, cols } = sheet;
      const t = visible.length === 1 ? 0.5 : index / (visible.length - 1);
      const side =
        (focus >= 0 ? Math.min(w * 0.84, h * 0.84) : span * sheetSize) * zoom;
      const sx = side / tile.width,
        sy = side / tile.height;
      const a = focus >= 0 ? sx : sx * u[0],
        b = focus >= 0 ? 0 : sx * u[1];
      const c = focus >= 0 ? 0 : sy * v[0],
        d = focus >= 0 ? sy : sy * v[1];
      const along = ((t - anchor) * spacing + anchor - 0.5) * span * zoom;
      const x = w / 2 + camera.x + along * normal[0],
        y = h / 2 + camera.y + along * normal[1];
      const tx = x - (a * tile.width + c * tile.height) / 2,
        ty = y - (b * tile.width + d * tile.height) / 2;
      const matrix = new DOMMatrix([a, b, c, d, tx, ty]);
      const edgeOn = focus < 0 && Math.abs(normal[2]) < 1e-7;
      transforms.push({
        sheet,
        matrix,
        inverse: edgeOn ? null : matrix.inverse(),
      });
      ctx.save();
      ctx.transform(a, b, c, d, tx, ty);
      if (focus < 0 && activeEdges.length)
        ctx.globalAlpha = involved.has(layer) ? 0.85 : 0.2;
      ctx.drawImage(tile, 0, 0);
      ctx.strokeStyle = runs.has(layer) ? "#a8e5ba" : "#4b656b";
      ctx.lineWidth = 1 / sx;
      ctx.strokeRect(0, 0, tile.width, tile.height);
      if (
        selection?.layer === layer &&
        (!inspected ||
          [inspected.source, inspected.target].some(
            ([l, id, kind]) =>
              l === layer && id === selection.n && kind !== "head",
          ))
      ) {
        const cell = sheet.cells?.[selection.n] ?? selection.n;
        marker = matrix.transformPoint({
          x: (cell % cols) * 4 + 2,
          y: Math.floor(cell / cols) * 4 + 2,
        });
      }
      ctx.restore();
      if (edgeOn) {
        // A sheet viewed exactly on edge has a visible silhouette but no pickable area.
        const sign = a * c + b * d >= 0 ? 1 : -1;
        const dx = (a * tile.width + sign * c * tile.height) / 2,
          dy = (b * tile.width + sign * d * tile.height) / 2;
        ctx.strokeStyle = "#68867a";
        ctx.beginPath();
        ctx.moveTo(x - dx, y - dy);
        ctx.lineTo(x + dx, y + dy);
        ctx.stroke();
      }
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
      if (
        visible.length <= 12 ||
        index % Math.max(1, Math.ceil(visible.length / 14)) === 0 ||
        layer === selection?.layer
      ) {
        const halfWidth =
          (Math.abs(a) * tile.width + Math.abs(c) * tile.height) / 2;
        const halfHeight =
          (Math.abs(b) * tile.width + Math.abs(d) * tile.height) / 2;
        const lx = Math.max(2, sideways ? x - 9 : x - halfWidth - 32);
        const ly = sideways ? y - halfHeight - 9 : y + 4;
        ctx.fillStyle = layer === selection?.layer ? "#ffd088" : "#b5c9cd";
        ctx.font = "11px monospace";
        ctx.fillText("L" + layer, lx, ly);
        labels.push({
          layer,
          labelOnly: true,
          x: lx - 2,
          y: ly - 12,
          w: 28,
          h: 17,
        });
      }
    }
    const callouts = new Map();
    if (marker)
      callouts.set(endpointName([selection.layer, selection.n]), {
        x: marker.x,
        y: marker.y,
        ...selection,
      });
    if (focus < 0 && activeEdges.length) {
      const centers = new Map();
      const headsById = new Map(
        headDots.map((dot) => [dot.layer + "/" + dot.head, dot]),
      );
      const byLayer = new Map(transforms.map((tr) => [tr.sheet.layer, tr]));
      function center([layer, n, kind]) {
        const key = layer + "/" + n;
        if (kind === "head") return headsById.get(key);
        if (!centers.has(key)) {
          const tr = byLayer.get(layer);
          if (!tr) return null;
          const { sheet, matrix } = tr;
          const cell = sheet.cells?.[n] ?? n;
          const p = matrix.transformPoint({
            x: (cell % sheet.cols) * 4 + 2,
            y: Math.floor(cell / sheet.cols) * 4 + 2,
          });
          centers.set(key, { x: p.x, y: p.y, layer, n });
        }
        return centers.get(key);
      }
      const emphasized = inspected || hoveredEdge;
      let landing = null;
      const ordered =
        hoveredEdge && !inspected
          ? [...activeEdges.filter((e) => e !== hoveredEdge), hoveredEdge]
          : activeEdges;
      for (const e of ordered) {
        const a = center(e.source),
          b = center(e.target);
        if (!a || !b) continue;
        ctx.save();
        ctx.strokeStyle = e.role
          ? { q: "#b496ed", k: "#7aafe6", v: "#6cd2c9", o: "#e9a663" }[e.role]
          : e.sign > 0
            ? "#f8c971"
            : "#ef86c2";
        const highlight = e === emphasized;
        if (highlight) landing = { point: b, color: ctx.strokeStyle };
        ctx.globalAlpha = highlight
          ? 1
          : emphasized
            ? 0.16
            : e.hop === 1
              ? 0.95
              : 0.4;
        ctx.lineWidth = highlight ? 3.2 : e.hop === 1 ? 2 : 1;
        const path = new Path2D();
        const dx = b.x - a.x,
          dy = b.y - a.y;
        const tangent = 0.45 * (dx * normal[0] + dy * normal[1]);
        const bendX = tangent * normal[0],
          bendY = tangent * normal[1];
        path.moveTo(a.x, a.y);
        path.bezierCurveTo(
          a.x + bendX,
          a.y + bendY,
          b.x - bendX,
          b.y - bendY,
          b.x,
          b.y,
        );
        ctx.stroke(path);
        paths.push({
          path,
          edge: e,
          left: Math.min(a.x, b.x, a.x + bendX, b.x - bendX) - 6,
          right: Math.max(a.x, b.x, a.x + bendX, b.x - bendX) + 6,
          top: Math.min(a.y, b.y, a.y + bendY, b.y - bendY) - 6,
          bottom: Math.max(a.y, b.y, a.y + bendY, b.y - bendY) + 6,
        });
        if (
          (e.hop === 1 || highlight) &&
          Math.hypot(b.x - a.x, b.y - a.y) > 24
        ) {
          const x = (a.x + b.x) / 2,
            y = (a.y + b.y) / 2;
          // Tangent of this cubic at its midpoint.
          ctx.translate(x, y);
          ctx.rotate(Math.atan2(dy - bendY, dx - bendX));
          ctx.fillStyle = ctx.strokeStyle;
          ctx.beginPath();
          ctx.moveTo(5, 0);
          ctx.lineTo(-3, -3);
          ctx.lineTo(-3, 3);
          ctx.closePath();
          ctx.fill();
        }
        ctx.restore();
      }
      // Keep label positions stable as intersecting curves change hover order.
      const labelledEdges =
        activeEdges.length <= 8 ? activeEdges : emphasized ? [emphasized] : [];
      for (const edge of labelledEdges) {
        for (const end of [edge.source, edge.target]) {
          const point = center(end);
          if (point) callouts.set(endpointName(end), point);
        }
      }
      dots = [...centers.values()];
      for (const dot of dots) {
        ctx.beginPath();
        ctx.arc(dot.x, dot.y, 3.5, 0, 2 * Math.PI);
        ctx.fillStyle = "#f0f6f3";
        ctx.fill();
      }
      if (landing) {
        ctx.beginPath();
        ctx.arc(landing.point.x, landing.point.y, 7, 0, 2 * Math.PI);
        ctx.strokeStyle = landing.color;
        ctx.lineWidth = 2;
        ctx.stroke();
        ctx.lineWidth = 1;
      }
    }
    if (marker) {
      ctx.beginPath();
      ctx.arc(marker.x, marker.y, 3.5, 0, 2 * Math.PI);
      ctx.fillStyle = "#ffd088";
      ctx.fill();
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
    // Leader lines keep a label attached to its cell when nearby endpoints need different lanes.
    ctx.font = "11px monospace";
    const occupied = [];
    for (const [name, p] of callouts) {
      if (p.x < 0 || p.y < 0 || p.x > w || p.y > h) continue;
      const width = ctx.measureText(name).width + 10;
      let box;
      for (const dy of sideways
        ? [-29, 12, -49, 32]
        : [-10, 12, -31, 32, -51, 52]) {
        for (const dx of sideways
          ? [-width / 2, 10, -width - 10]
          : [10, -width - 10]) {
          const x = Math.max(1, Math.min(w - width - 1, p.x + dx)),
            y = Math.max(1, Math.min(h - 19, p.y + dy));
          if (
            occupied.every(
              (r) =>
                x + width + 2 < r.x ||
                x > r.x + r.w + 2 ||
                y + 19 < r.y ||
                y > r.y + 19,
            )
          ) {
            box = { x, y, w: width, h: 18 };
            break;
          }
        }
        if (box) break;
      }
      if (!box) continue;
      occupied.push(box);
      const selected = p.layer === selection?.layer && p.n === selection?.n;
      ctx.strokeStyle = selected ? "#ffd088" : "#a4c1c5";
      ctx.beginPath();
      ctx.moveTo(p.x, p.y);
      ctx.lineTo(Math.max(box.x, Math.min(p.x, box.x + width)), box.y + 9);
      ctx.stroke();
      ctx.fillStyle = "#142025";
      ctx.fillRect(box.x, box.y, width, 18);
      ctx.strokeRect(box.x + 0.5, box.y + 0.5, width - 1, 17);
      ctx.fillStyle = selected ? "#ffd088" : "#e3f0f1";
      ctx.fillText(name, box.x + 5, box.y + 13);
      labels.push({
        layer: p.layer,
        n: p.n,
        head: p.head,
        endpoint: true,
        // Hover-only labels on a dense trace inspect the same curve on click.
        edge: !selected && activeEdges.length > 8 ? hoveredEdge : null,
        ...box,
      });
    }
  }
  function hit(pos) {
    const label = labels.findLast(
      (r) =>
        pos.x >= r.x &&
        pos.x <= r.x + r.w &&
        pos.y >= r.y &&
        pos.y <= r.y + r.h,
    );
    if (label && (!label.labelOnly || focus < 0)) return { ...label, ...pos };
    if (marker && Math.hypot(pos.x - marker.x, pos.y - marker.y) < 6)
      return { ...selection, ...pos, endpoint: true };
    let closest = null,
      distance = 7;
    for (const dot of dots) {
      const d = Math.hypot(dot.x - pos.x, dot.y - pos.y);
      if (d < distance) {
        closest = dot;
        distance = d;
      }
    }
    if (closest) return { ...closest, ...pos, endpoint: true };
    distance = focus < 0 ? 3 : 5;
    for (const head of headDots) {
      const d = Math.hypot(head.x - pos.x, head.y - pos.y);
      if (d < distance) {
        distance = d;
        closest = head;
      }
    }
    if (closest) return { ...closest, ...pos };
    // Paths use CSS pixels even when the canvas backing store is high DPI.
    ctx.save();
    ctx.resetTransform();
    const candidates = paths.filter(
      ({ left, right, top, bottom }) =>
        pos.x >= left && pos.x <= right && pos.y >= top && pos.y <= bottom,
    );
    let link;
    for (const width of [2, 6, 11]) {
      ctx.lineWidth = width;
      link = candidates.findLast(({ path }) =>
        ctx.isPointInStroke(path, pos.x, pos.y),
      );
      if (link) break;
    }
    ctx.restore();
    if (link) return { edge: link.edge, ...pos };
    for (let i = transforms.length - 1; i >= 0; i--) {
      const { sheet, inverse } = transforms[i];
      if (!inverse) continue;
      const p = inverse.transformPoint(pos);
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
  function centerSelected() {
    if (!marker && inspected && selection) onInspect(null);
    if (marker) camera.centerOn(marker);
  }
  new ResizeObserver(draw).observe(canvas);
  return {
    scale: camera.scale,
    setOrientation: camera.setOrientation,
    centerSelected,
    setDragMode(mode) {
      camera.mode = mode;
    },
    setSpacing(value) {
      spacing = value;
      draw();
    },
    fit() {
      camera.reset();
      spacing = 1;
      hoveredEdge = null;
      draw();
    },
    inspect(edge) {
      inspected = edge;
      hoveredEdge = null;
      spacing = 1;
      camera.reset();
      draw();
    },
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
      inspected = hoveredEdge = null;
      onEdges(focus < 0 ? edges : []);
      draw();
    },
    focus(layer) {
      focus = layer;
      spacing = 1;
      inspected = hoveredEdge = null;
      onEdges(focus < 0 ? edges : []);
      camera.reset();
      draw();
    },
    select(layer, n) {
      const changed =
        selection && (selection.layer !== layer || selection.n !== n);
      selection = { layer, n };
      if (changed && (focus === LINKED_LAYERS || inspected)) onFit();
      else draw();
    },
  };
}
