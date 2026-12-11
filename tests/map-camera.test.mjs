import assert from "node:assert/strict";
import test from "node:test";
import { mapCamera } from "../src/hf_neuron_explorer/static/map-camera.js";

function scene() {
  const picks = [];
  const canvas = {
    clientWidth: 600,
    clientHeight: 400,
    classList: { add() {}, remove() {} },
    addEventListener(name, fn) {
      this["on" + name] = fn;
    },
    setPointerCapture() {},
    getBoundingClientRect: () => ({ left: 15, top: 30 }),
  };
  const camera = mapCamera(canvas, {
    flat: () => false,
    draw() {},
    hover() {},
    fit() {},
    center() {},
    pick: (p) => picks.push(p),
  });
  function pointer(type, id, x, y) {
    canvas["on" + type]({
      type,
      pointerId: id,
      button: 0,
      clientX: x + 15,
      clientY: y + 30,
    });
  }
  return { camera, canvas, picks, pointer };
}

test("wheel zoom preserves the point under a cursor away from the viewport center", () => {
  const { camera, canvas } = scene();
  camera.x = 42;
  camera.y = -16;
  const before = [
    (100 - 300 - camera.x) / camera.zoom,
    (150 - 200 - camera.y) / camera.zoom,
  ];
  canvas.onwheel({
    clientX: 115,
    clientY: 180,
    deltaMode: 0,
    deltaY: -120,
    preventDefault() {},
  });
  assert.ok(camera.zoom > 1);
  const after = [
    (100 - 300 - camera.x) / camera.zoom,
    (150 - 200 - camera.y) / camera.zoom,
  ];
  before.forEach((v, i) => assert.ok(Math.abs(v - after[i]) < 1e-8));
});

test("two fingers pan and scale together without picking when the fingers lift", () => {
  const { camera, pointer, picks } = scene();
  pointer("pointerdown", 1, 200, 200);
  pointer("pointerdown", 2, 400, 200);
  pointer("pointermove", 1, 150, 210);
  pointer("pointermove", 2, 550, 210);
  assert.ok(Math.abs(camera.zoom - 2) < 1e-8);
  assert.ok(Math.abs(camera.x - 50) < 1e-8);
  assert.ok(Math.abs(camera.y - 10) < 1e-8);
  pointer("pointerup", 2, 550, 210);
  pointer("pointermove", 1, 160, 220);
  assert.ok(Math.abs(camera.x - 60) < 1e-8);
  pointer("pointerup", 1, 160, 220);
  assert.deepEqual(picks, []);
  pointer("pointerdown", 3, 130, 165);
  pointer("pointerup", 3, 130, 165);
  assert.deepEqual(picks, [{ x: 130, y: 165 }]);
});

test("pan mode and pointer capture loss preserve the selected neuron", () => {
  const { camera, pointer, picks } = scene();
  camera.mode = "pan";
  const angle = camera.angle;
  pointer("pointerdown", 1, 50, 50);
  pointer("pointermove", 1, 90, 65);
  pointer("lostpointercapture", 1, 90, 65);
  pointer("pointerup", 1, 90, 65);
  assert.deepEqual(
    [camera.x, camera.y, camera.angle, picks],
    [40, 15, angle, []],
  );
});
