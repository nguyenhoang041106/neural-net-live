const SIDE = 28, MIDDLE = 14; // MNIST puts the centre of the ink on dot 14, counted from 0
const LONGEST = 17.6;         // of the line in the middle of the stroke; with the pen's width about 20 dots
const PEN = 1.25;             // half the pen's width, like most digits in MNIST
const SMALLEST = 0.12;        // drawings smaller than this part of the pad are not blown up any further
const EDGE = 1.75;             // keeps the whole pen inside the picture

/**
 * Turns strokes, lists of points { x, y } on a pad of 1 by 1, into 28 by 28
 * dots the way MNIST prepared its digits: same size, centre of the ink in the
 * middle. The strokes are scaled before the ink goes on, so a small drawing
 * does not get a fat pen.
 */
export function digitFromStrokes(strokes) {
  const points = strokes.flat();
  if (!points.length) return null;
  let left = Infinity, right = -Infinity, top = Infinity, bottom = -Infinity;
  for (const { x, y } of points) {
    left = Math.min(left, x); right = Math.max(right, x);
    top = Math.min(top, y); bottom = Math.max(bottom, y);
  }
  const zoom = LONGEST / Math.max(right - left, bottom - top, SMALLEST);
  const width = (right - left) * zoom, height = (bottom - top) * zoom;
  let x = MIDDLE - width / 2, y = MIDDLE - height / 2;
  const ink = () => paint(strokes.map((s) => s.map((p) => ({ x: x + (p.x - left) * zoom, y: y + (p.y - top) * zoom }))));
  for (let i = 0; i < 2; i++) {
    const c = centre(ink());
    const keep = (at, length) => Math.min(Math.max(at, EDGE), SIDE - 1 - EDGE - length); // never over the edge
    x = keep(x + MIDDLE - c.x, width);
    y = keep(y + MIDDLE - c.y, height);
  }
  return ink();
}

function paint(strokes) {
  const dots = new Float32Array(SIDE * SIDE);
  for (const stroke of strokes) {
    stroke.forEach((b, i) => {
      const a = stroke[Math.max(0, i - 1)], reach = PEN + 1;
      const dx = b.x - a.x, dy = b.y - a.y, long = dx * dx + dy * dy;
      for (let row = Math.max(0, Math.floor(Math.min(a.y, b.y) - reach)); row <= Math.min(SIDE - 1, Math.max(a.y, b.y) + reach); row++) {
        for (let col = Math.max(0, Math.floor(Math.min(a.x, b.x) - reach)); col <= Math.min(SIDE - 1, Math.max(a.x, b.x) + reach); col++) {
          const t = long ? Math.min(1, Math.max(0, ((col - a.x) * dx + (row - a.y) * dy) / long)) : 0;
          const away = Math.hypot(col - a.x - t * dx, row - a.y - t * dy);
          const v = Math.min(1, Math.max(0, PEN + 0.5 - away)); // soft edge, one dot wide
          const at = row * SIDE + col;
          if (v > dots[at]) dots[at] = v;
        }
      }
    });
  }
  return dots;
}

function centre(dots) {
  let x = 0, y = 0, total = 0;
  dots.forEach((v, i) => { total += v; x += v * (i % SIDE); y += v * Math.floor(i / SIDE); });
  return { x: x / total, y: y / total };
}
