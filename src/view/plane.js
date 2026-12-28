import { blend, COLOURS, dots, prepare } from './theme.js';

const REACH = 1.15; // the square on show goes a little beyond -1 and 1
const TINTS = COLOURS.classes.map((c) => Array.from({ length: 101 }, (_, i) => blend('#191919', c, (i / 100) * 0.48)));

/** The square with the points, coloured by what the net would say at every place. */
export class Plane {
  constructor(canvas) {
    this.canvas = canvas;
    this.refresh();
  }
  refresh() { this.drawn = -Infinity; this.version = null; }

  /** Where on the square something was pressed. */
  at(event) {
    const box = this.canvas.getBoundingClientRect(), limit = (v) => Math.min(REACH, Math.max(-REACH, v));
    return [limit(((event.clientX - box.left) / box.width * 2 - 1) * REACH), limit((1 - (event.clientY - box.top) / box.height * 2) * REACH)];
  }

  draw({ network, version, data, point, now }) {
    if (version !== this.version && now - this.drawn >= 120) {
      this.version = version;
      this.drawn = now;
      // A large net takes long for 4,096 places, so it gets a coarser picture.
      const SIDE = network.weights.reduce((n, w) => n + w.length, 0) > 5000 ? 32 : 64;
      const classes = network.sizes.at(-1);
      this.back = dots(this.canvas.ownerDocument, SIDE, SIDE, (x, y) => {
        const p = network.forward([((x + 0.5) / SIDE * 2 - 1) * REACH, (1 - (y + 0.5) / SIDE * 2) * REACH]);
        let top = 0;
        for (let j = 1; j < classes; j++) if (p[j] > p[top]) top = j;
        // As good as tossing a coin is dark, certain is full colour.
        return TINTS[top][Math.round(100 * Math.min(1, Math.max(0, (p[top] - 1 / classes) / (1 - 1 / classes)))) || 0];
      }, this.back);
    }
    const { ctx, width, height } = prepare(this.canvas);
    ctx.drawImage(this.back, 0, 0, width, height);
    const spot = (x, y) => [(x / REACH + 1) / 2 * width, (1 - y / REACH) / 2 * height];
    const r = width < 260 ? 2.6 : 3.4;
    for (let i = 0; i < data.count; i++) {
      const [x, y] = spot(data.inputs[2 * i], data.inputs[2 * i + 1]);
      ctx.beginPath(); ctx.arc(x, y, r + 1, 0, 7); ctx.fillStyle = COLOURS.surface; ctx.fill();
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7); ctx.fillStyle = COLOURS.classes[data.labels[i]]; ctx.fill();
    }
    const [x, y] = spot(point[0], point[1]);
    ctx.lineWidth = 4; ctx.strokeStyle = COLOURS.surface; ctx.beginPath(); ctx.arc(x, y, 8, 0, 7); ctx.stroke();
    ctx.lineWidth = 2; ctx.strokeStyle = COLOURS.ink; ctx.stroke();
  }
}
