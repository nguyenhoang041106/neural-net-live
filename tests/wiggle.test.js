import test from 'node:test';
import assert from 'node:assert/strict';
import { wiggle, WIGGLE } from '../src/data/wiggle.js';
import { random } from '../src/net/random.js';

const side = 28;
const dot = (x, y) => { const d = new Float32Array(side * side); d[y * side + x] = 1; return d; };
const centre = (d) => {
  let sx = 0, sy = 0, t = 0;
  d.forEach((v, i) => { sx += v * (i % side); sy += v * Math.floor(i / side); t += v; });
  return { x: sx / t, y: sy / t, total: t };
};

test('without any change the digit stays exactly as it is', () => {
  const r = random(1), d = Float32Array.from({ length: 784 }, () => r.next());
  assert.deepEqual([...wiggle(d, { turn: 0, zoom: 1, x: 0, y: 0 })], [...d]);
});

test('it is moved, turned and zoomed about the middle of the picture', () => {
  const blob = new Float32Array(784);
  for (let y = 5; y < 9; y++) for (let x = 12; x < 16; x++) blob[y * side + x] = 1; // middle at 13.5, 6.5: 7 above the centre
  const at = (change) => centre(wiggle(blob, { turn: 0, zoom: 1, x: 0, y: 0, ...change }));
  const near = (a, x, y) => { assert.ok(Math.abs(a.x - x) < 0.1 && Math.abs(a.y - y) < 0.1, `${a.x} ${a.y}`); };
  near(at({ x: 2, y: 1 }), 15.5, 7.5);
  near(at({ zoom: 1.5 }), 13.5, 13.5 - 10.5);
  near(at({ turn: Math.PI / 2 }), 20.5, 13.5);  // a quarter turn clockwise: up becomes right
});

test('what leaves the picture is gone and does not come in on the other side', () => {
  const d = wiggle(dot(27, 14), { turn: 0, zoom: 1, x: 3, y: 0 });
  assert.ok(d.every((v) => v === 0));
});

test('random wiggles stay within their limits and differ', () => {
  const r = random(3);
  const all = Array.from({ length: 500 }, () => WIGGLE.pick(r));
  assert.ok(all.every((c) => Math.abs(c.turn) <= WIGGLE.turn && Math.abs(c.zoom - 1) <= WIGGLE.zoom && Math.abs(c.x) <= WIGGLE.shift && Math.abs(c.y) <= WIGGLE.shift));
  assert.ok(new Set(all.map((c) => c.x)).size > 490);
});
