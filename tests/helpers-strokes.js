/** Digits as somebody might draw them with a mouse, as strokes in a square of 1 by 1. Not taken from MNIST. */
const arc = (cx, cy, rx, ry, from, to, n = 24) => Array.from({ length: n + 1 }, (_, i) => {
  const a = ((from + (to - from) * i / n) * Math.PI) / 180;
  return { x: cx + rx * Math.cos(a), y: cy + ry * Math.sin(a) };
});
const p = (...v) => { const out = []; for (let i = 0; i < v.length; i += 2) out.push({ x: v[i], y: v[i + 1] }); return out; };

export const HAND = {
  0: [arc(0.5, 0.5, 0.2, 0.3, -90, 270)],
  1: [p(0.52, 0.2, 0.48, 0.8)],
  2: [[...arc(0.5, 0.35, 0.18, 0.15, 190, 380), ...p(0.32, 0.8, 0.72, 0.78)]],
  3: [[...arc(0.48, 0.35, 0.17, 0.15, 200, 440), ...arc(0.48, 0.65, 0.2, 0.16, 280, 510)]],
  4: [p(0.35, 0.2, 0.3, 0.52, 0.7, 0.5), p(0.66, 0.2, 0.62, 0.82)],
  5: [[...p(0.68, 0.2, 0.38, 0.2, 0.36, 0.46), ...arc(0.48, 0.62, 0.18, 0.18, 230, 500)]],
  6: [[...p(0.6, 0.18, 0.42, 0.42), ...arc(0.49, 0.64, 0.14, 0.16, 200, 560)]],
  7: [p(0.3, 0.22, 0.7, 0.2, 0.46, 0.82)],
  8: [[...arc(0.5, 0.35, 0.14, 0.15, 90, 450), ...arc(0.5, 0.66, 0.17, 0.16, -90, 270)]],
  9: [[...arc(0.48, 0.36, 0.15, 0.15, 0, -360), ...p(0.64, 0.38, 0.6, 0.82)]],
};

export const moved = (strokes, { zoom = 1, x = 0, y = 0, slant = 0 }) =>
  strokes.map((s) => s.map((q) => ({ x: 0.5 + zoom * (q.x - 0.5) - slant * (q.y - 0.5) + x, y: 0.5 + zoom * (q.y - 0.5) + y })));
