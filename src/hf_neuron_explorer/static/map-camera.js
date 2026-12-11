// The three columns are the sheet's two axes and the layer axis in camera
// space. Screen x points right, y down, and positive depth is near the viewer.
function stackAxes(preset, count) {
  const pitch = Math.min(0.23, 1.15 / Math.max(1, count - 1));
  const c = Math.cos(0.55),
    s = Math.sin(0.55);
  const p = Math.sin(pitch),
    q = Math.cos(pitch);
  const vertical = [
    [c, s * p, -s * q],
    [-s, c * p, -c * q],
    [0, q, p],
  ];
  return preset === "horizontal"
    ? vertical.map(([x, y, z]) => [y, -x, z])
    : vertical;
}

const cross = ([x, y, z], [u, v, w]) => [
  y * w - z * v,
  z * u - x * w,
  x * v - y * u,
];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// Rodrigues' formula, applied equally to the sheets and their stack axis.
function rotateAxes(axes, axis, angle) {
  const length = Math.hypot(...axis);
  const unit = axis.map((v) => v / length),
    c = Math.cos(angle),
    s = Math.sin(angle);
  return axes.map((vec) => {
    const tangent = cross(unit, vec),
      parallel = dot(unit, vec) * (1 - c);
    return vec.map((v, i) => v * c + tangent[i] * s + unit[i] * parallel);
  });
}

// Map coordinates are CSS pixels. A wheel or pinch keeps the world point
// under the cursor (or the midpoint of the two fingers) under that anchor.
export function mapCamera(
  canvas,
  { draw, flat, hover, pick, fit, center, onOrientation = () => {} },
) {
  const camera = { x: 0, y: 0, zoom: 1, mode: "orbit" };
  let preset = "vertical",
    layerCount = 1,
    freeAxes = null,
    fittedAxes = null;
  const pointers = new Map();
  let gesture = null;
  const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
  const middle = () => ({
    x: canvas.clientWidth / 2,
    y: canvas.clientHeight / 2,
  });
  function point(event) {
    const rect = canvas.getBoundingClientRect();
    return { x: event.clientX - rect.left, y: event.clientY - rect.top };
  }
  function zoomBetween(factor, from, to) {
    const origin = middle();
    const next = clamp(camera.zoom * factor, 0.25, 10);
    const ratio = next / camera.zoom;
    camera.x = to.x - origin.x + (camera.x + origin.x - from.x) * ratio;
    camera.y = to.y - origin.y + (camera.y + origin.y - from.y) * ratio;
    camera.zoom = next;
    draw();
  }
  function scale(factor, anchor = middle()) {
    zoomBetween(factor, anchor, anchor);
  }
  function turn(axis, angle) {
    const first = !freeAxes;
    freeAxes = rotateAxes(
      freeAxes ?? stackAxes(preset, layerCount),
      axis,
      angle,
    );
    if (first) onOrientation("free");
  }
  function trackball(pos) {
    const origin = middle(),
      radius = Math.max(
        1,
        Math.min(canvas.clientWidth, canvas.clientHeight) * 0.41,
      );
    const x = (pos.x - origin.x) / radius,
      y = (pos.y - origin.y) / radius;
    const r = Math.hypot(x, y);
    return r >= 1 ? [x / r, y / r, 0] : [x, y, Math.sqrt(1 - r * r)];
  }
  function orbit(from, to) {
    const a = trackball(from),
      b = trackball(to),
      axis = cross(a, b);
    const sine = Math.hypot(...axis),
      cosine = dot(a, b);
    if (sine > 1e-10) turn(axis, Math.atan2(sine, cosine));
    else if (cosine < 0) turn([0, 0, 1], Math.PI); // diametrically opposite rim points
  }
  function pair() {
    const [a, b] = pointers.values();
    return {
      x: (a.x + b.x) / 2,
      y: (a.y + b.y) / 2,
      distance: Math.max(1, Math.hypot(a.x - b.x, a.y - b.y)),
    };
  }
  canvas.addEventListener(
    "wheel",
    (event) => {
      event.preventDefault();
      const units =
        event.deltaMode === 1
          ? 16
          : event.deltaMode === 2
            ? canvas.clientHeight
            : 1;
      scale(
        Math.exp(-clamp(event.deltaY * units, -500, 500) * 0.002),
        point(event),
      );
      hover(null);
    },
    { passive: false },
  );
  canvas.onpointerdown = (event) => {
    if (pointers.size >= 2) return;
    const pos = point(event);
    pointers.set(event.pointerId, pos);
    canvas.setPointerCapture(event.pointerId);
    if (pointers.size === 2) {
      gesture = { pair: pair(), moved: true, pan: true };
      hover(null);
    } else {
      gesture = {
        start: pos,
        pan:
          flat() ||
          camera.mode === "pan" ||
          event.shiftKey ||
          event.button !== 0,
        moved: false,
      };
    }
  };
  canvas.onpointermove = (event) => {
    const pos = point(event);
    if (!pointers.has(event.pointerId)) {
      if (!pointers.size) hover(pos);
      return;
    }
    const last = pointers.get(event.pointerId);
    pointers.set(event.pointerId, pos);
    if (pointers.size === 2) {
      const next = pair();
      zoomBetween(next.distance / gesture.pair.distance, gesture.pair, next);
      gesture.pair = next;
    } else {
      if (
        !gesture.moved &&
        Math.hypot(pos.x - gesture.start.x, pos.y - gesture.start.y) < 4
      )
        return;
      const prev = gesture.moved ? last : gesture.start;
      gesture.moved = true;
      if (gesture.pan) {
        camera.x += pos.x - prev.x;
        camera.y += pos.y - prev.y;
      } else orbit(prev, pos);
      draw();
    }
    canvas.classList.add("dragging");
    hover(null);
  };
  function release(event) {
    if (!pointers.delete(event.pointerId)) return;
    const click =
      event.type === "pointerup" && event.button === 0 && !gesture.moved;
    gesture = pointers.size ? { moved: true, pan: true } : null;
    if (!pointers.size) canvas.classList.remove("dragging");
    if (click) pick(point(event));
  }
  canvas.onpointerup =
    canvas.onpointercancel =
    canvas.onlostpointercapture =
      release;
  canvas.onpointerleave = () => hover(null);
  canvas.oncontextmenu = (event) => event.preventDefault();
  canvas.ondblclick = center;
  canvas.onkeydown = (event) => {
    if (event.altKey || event.ctrlKey || event.metaKey) return;
    const dirs = {
      ArrowLeft: [-1, 0],
      ArrowRight: [1, 0],
      ArrowUp: [0, -1],
      ArrowDown: [0, 1],
    };
    if (event.key in dirs) {
      const [dx, dy] = dirs[event.key];
      if (flat() || camera.mode === "pan" || event.shiftKey) {
        camera.x += dx * 32;
        camera.y += dy * 32;
      } else turn([-dy, dx, 0], Math.PI / 12);
      draw();
    } else if (!flat() && ["q", "e"].includes(event.key.toLowerCase())) {
      turn(
        [0, 0, 1],
        ((event.key.toLowerCase() === "q" ? -1 : 1) * Math.PI) / 12,
      );
      draw();
    } else if (["+", "=", "-"].includes(event.key))
      scale(event.key === "-" ? 0.8 : 1.25);
    else if (event.key === "Home") fit();
    else return;
    event.preventDefault();
    hover(null);
  };
  return Object.assign(camera, {
    scale,
    view(count) {
      layerCount = count;
      const home = stackAxes(preset, count);
      return { axes: freeAxes ?? home, frame: fittedAxes ?? home };
    },
    setOrientation(value) {
      preset = value;
      freeAxes = null;
      camera.reset();
      onOrientation(value);
      draw();
    },
    centerOn(pos) {
      zoomBetween(Math.max(1, 2.4 / camera.zoom), pos, middle());
    },
    reset() {
      fittedAxes = freeAxes;
      Object.assign(camera, { x: 0, y: 0, zoom: 1 });
    },
  });
}
