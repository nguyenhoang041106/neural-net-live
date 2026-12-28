import test from 'node:test';
import assert from 'node:assert/strict';
import { digitFromStrokes } from '../src/draw/strokes.js';
import { HAND, moved } from './helpers-strokes.js';

const measure = (d) => {
  let ink = 0, sx = 0, sy = 0, left = 28, right = -1, top = 28, bottom = -1;
  d.forEach((v, i) => {
    const x = i % 28, y = Math.floor(i / 28);
    ink += v; sx += v * x; sy += v * y;
    if (v > 0.3) { left = Math.min(left, x); right = Math.max(right, x); top = Math.min(top, y); bottom = Math.max(bottom, y); }
  });
  return { ink, x: sx / ink, y: sy / ink, width: right - left + 1, height: bottom - top + 1 };
};

test('drawings are put where MNIST puts its digits: 20 dots large, centre of the ink in the middle', () => {
  for (const [digit, strokes] of Object.entries(HAND)) {
    const m = measure(digitFromStrokes(strokes));
    assert.ok(Math.abs(Math.max(m.width, m.height) - 20) <= 1, `${digit}: ${m.width} x ${m.height}`);
    const off = digit === '7' ? 0.6 : 0.3; // so much of it is at the top that the edge stops it a little early
    assert.ok(Math.abs(m.x - 14) < off && Math.abs(m.y - 14) < off, `${digit}: ${m.x} ${m.y}`);
    assert.ok(m.ink > 35 && m.ink < 160, `${digit}: ink ${m.ink}`);
  }
});

test('size and place on the pad do not matter, and neither does the thickness of the pen there', () => {
  const whole = digitFromStrokes(HAND[3]), small = digitFromStrokes(moved(HAND[3], { zoom: 0.4, x: 0.25, y: -0.3 }));
  whole.forEach((v, i) => assert.ok(Math.abs(v - small[i]) < 1e-3));
});

test('nothing drawn gives nothing', () => {
  assert.equal(digitFromStrokes([]), null);
  assert.equal(digitFromStrokes([[]]), null);
});

test('a single touch gives a small dot in the middle, not a giant', () => {
  const m = measure(digitFromStrokes([[{ x: 0.1, y: 0.9 }]]));
  assert.ok(m.width <= 4 && m.height <= 4);
  assert.ok(Math.abs(m.x - 14) < 0.3 && Math.abs(m.y - 14) < 0.3);
});

test('a lopsided drawing is not cut off at the edge', () => {
  // A long thin line and a heavy scribble at one end pull the centre of the ink far to one side.
  const scribble = Array.from({ length: 200 }, (_, i) => ({ x: 0.1 + 0.15 * ((i * 7) % 11) / 11, y: 0.8 + 0.1 * ((i * 5) % 13) / 13 }));
  const d = digitFromStrokes([[...scribble, { x: 0.95, y: 0.1 }]]);
  const edge = d.filter((v, i) => i < 28 || i >= 756 || i % 28 === 0 || i % 28 === 27);
  assert.ok(edge.every((v) => v < 0.05));
});

test('values lie between 0 and 1', () => {
  assert.ok(digitFromStrokes(HAND[8]).every((v) => v >= 0 && v <= 1));
});
