import { COLOURS, FONT, prepare } from './theme.js';

const LEFT = 38, RIGHT = 12, TOP = 8, BOTTOM = 20;

/** 1234 as 1,234 and 56789 as 57K. */
export function short(n) {
  if (n >= 1e6) return `${+(n / 1e6).toFixed(n < 1e7 ? 1 : 0)}M`;
  if (n >= 1e4) return `${+(n / 1e3).toFixed(n < 1e5 ? 1 : 0)}K`;
  return Math.round(n).toLocaleString('en-US');
}

/** A round number not below v. */
export function roundUp(v) {
  const power = 10 ** Math.floor(Math.log10(v));
  return [1, 1.5, 2, 3, 4, 5, 6, 8, 10].map((s) => s * power).find((s) => s >= v * 0.999999);
}

/**
 * Two lines over the examples seen: training and unseen. `top` fixes the end of
 * the scale, otherwise it follows the data. The place under the mouse is marked
 * on every chart of the group, and `onHover` gets the nearest point.
 */
export class Chart {
  constructor(canvas, { keys, format, top = null, onHover }) {
    Object.assign(this, { canvas, keys, format, top });
    this.marked = null;
    this.points = [];
    const point = (event) => {
      const box = canvas.getBoundingClientRect(), wide = box.width - LEFT - RIGHT, end = this.points.at(-1)?.x || 1;
      const x = ((event.clientX - box.left - LEFT) / wide) * end;
      onHover(this.points.reduce((a, b) => (Math.abs(b.x - x) < Math.abs(a.x - x) ? b : a), this.points[0]) ?? null);
    };
    canvas.addEventListener('pointermove', point);
    canvas.addEventListener('pointerdown', point);
    canvas.addEventListener('pointerleave', () => onHover(null));
  }

  draw(points) {
    this.points = points;
    const { ctx, width, height } = prepare(this.canvas), { keys } = this;
    const wide = width - LEFT - RIGHT, high = height - TOP - BOTTOM, end = points.at(-1)?.x || 1;
    if (wide < 20 || high < 20) return;
    // A wild start would press the rest flat, so the scale leaves out the highest twentieth.
    const values = points.flatMap((p) => keys.map((k) => p[k])).sort((a, b) => a - b);
    const top = this.top ?? roundUp(Math.max(0.01, Math.max(values[Math.floor(values.length * 0.95)] ?? 1, points.at(-1)?.[keys[1]] ?? 0) * 1.05));
    const X = (x) => LEFT + (x / end) * wide, Y = (v) => TOP + (1 - Math.min(1, v / top)) * high;
    ctx.font = `11px ${FONT}`; ctx.lineWidth = 1; ctx.textBaseline = 'middle'; ctx.textAlign = 'right';
    for (const part of [0, 0.5, 1]) {
      const y = Math.round(Y(part * top)) + 0.5;
      ctx.strokeStyle = part ? COLOURS.grid : COLOURS.axis;
      ctx.beginPath(); ctx.moveTo(LEFT, y); ctx.lineTo(width - RIGHT, y); ctx.stroke();
      ctx.fillStyle = COLOURS.quiet; ctx.fillText(this.format(part * top), LEFT - 6, y);
    }
    ctx.textBaseline = 'alphabetic'; ctx.textAlign = 'left'; ctx.fillText('0', LEFT, height - 5);
    if (points.length > 1) { ctx.textAlign = 'right'; ctx.fillText(`${short(end)} examples`, width - RIGHT, height - 5); }
    ctx.lineJoin = ctx.lineCap = 'round'; ctx.lineWidth = 2;
    keys.forEach((key, s) => {
      const colour = s ? COLOURS.test : COLOURS.train;
      ctx.strokeStyle = ctx.fillStyle = colour;
      ctx.beginPath();
      points.forEach((p, i) => (i ? ctx.lineTo(X(p.x), Y(p[key])) : ctx.moveTo(X(p.x), Y(p[key]))));
      ctx.stroke();
      const mark = this.marked ?? points.at(-1);
      if (mark) this.#dot(ctx, X(mark.x), Y(mark[key]), colour);
    });
    if (this.marked) {
      ctx.strokeStyle = COLOURS.quiet; ctx.lineWidth = 1; ctx.globalAlpha = 0.6;
      ctx.beginPath(); ctx.moveTo(X(this.marked.x), TOP); ctx.lineTo(X(this.marked.x), TOP + high); ctx.stroke();
      ctx.globalAlpha = 1;
    }
  }

  #dot(ctx, x, y, colour) {
    ctx.beginPath(); ctx.arc(x, y, 5, 0, 7); ctx.fillStyle = COLOURS.surface; ctx.fill();
    ctx.beginPath(); ctx.arc(x, y, 3.5, 0, 7); ctx.fillStyle = colour; ctx.fill();
  }
}
