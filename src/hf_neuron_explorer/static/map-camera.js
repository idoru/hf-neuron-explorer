// Map coordinates are CSS pixels. A wheel or pinch keeps the world point
// under the cursor (or the midpoint of the two fingers) under that anchor.
export function mapCamera(canvas, { draw, flat, hover, pick, fit, center }) {
  const home = {
    angle: 0.55,
    pitch: 0.23,
    x: 0,
    y: 0,
    zoom: 1,
  };
  const camera = { ...home, mode: "orbit" };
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
  function orbit(dx, dy) {
    camera.angle += dx * 0.008;
    camera.pitch = clamp(camera.pitch + dy * 0.005, 0.055, 1.35);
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
      } else orbit(pos.x - prev.x, pos.y - prev.y);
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
      } else orbit(dx * 16, dy * 14);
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
    centerOn(pos) {
      zoomBetween(Math.max(1, 2.4 / camera.zoom), pos, middle());
    },
    reset() {
      Object.assign(camera, home);
    },
  });
}
