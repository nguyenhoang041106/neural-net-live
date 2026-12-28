import { layOut, neuronAt, strongest } from './layout.js';
import { COLOURS, css, digitPicture, dots, FONT, heat, prepare, weightPicture } from './theme.js';

const MOST_LINES = 420;   // between two layers; with more there would only be fog
const REFRESH = 400;      // ms between two looks at which weights are the strongest
const WIDTHS = 4, LIGHTS = 4;
const MAP = 14;           // dots along the side of a neuron's own map

/**
 * Draws the net: every neuron as bright as its value, the strongest weights as
 * lines. Blue is positive, red negative. In slow motion the signal is seen
 * running forward and the error running back.
 */
export class NetworkView {
  constructor(canvas) {
    this.canvas = canvas;
    this.document = canvas.ownerDocument;
    this.selected = null;
    this.faces = false;
    this.forget();
  }

  /** To be called for a new net. */
  forget() {
    this.refreshed = -Infinity;
    this.version = null;
    this.scales = [];
    this.pictures = [];
  }

  at(event) {
    const box = this.canvas.getBoundingClientRect();
    return this.layout ? neuronAt(this.layout, event.clientX - box.left, event.clientY - box.top) : null;
  }

  draw({ network, version, signals, stage, now }) {
    const { ctx, width, height } = prepare(this.canvas);
    if (width < 120 || height < 80) return; // nothing would fit
    const { sizes, weights } = network;
    const layout = this.layout = layOut({ sizes, width, height });
    if (version !== this.version && now - this.refreshed >= REFRESH) {
      this.version = version;
      this.refreshed = now;
      this.lines = weights.map((w) => strongest(w, MOST_LINES));
      this.pictures = this.faces ? this.#makePictures(network) : [];
    }
    const show = moment(stage, sizes.length);
    const values = signals.activations.map((a, l) => this.#scaled(a, l, network));
    const errors = signals.errors?.map((e) => { let top = 1e-12; for (const v of e) top = Math.max(top, Math.abs(v)); return Array.from(e, (v) => v / top); });

    weights.forEach((w, l) => this.#drawLines(ctx, l, w, sizes[l], values[l], errors?.[l + 1], show));
    this.#drawTitles(ctx, layout, sizes, width);
    layout.layers.forEach((layer, l) => {
      if (layer.picture) return this.#drawPicture(ctx, layer.picture, signals.activations[0]);
      layer.neurons.forEach((n, j) => this.#drawNeuron(ctx, n, layer.radius, l, j, values[l][j] * show.lit(l), errors?.[l][j] * show.blamed(l), l === sizes.length - 1));
    });
    this.#drawAnswers(ctx, layout, signals, sizes, show.lit(sizes.length - 1));
  }

  /** Values from -1 to 1. What ReLU gives has no upper end, so its scale follows the largest seen lately. */
  #scaled(a, l, network) {
    if (l === 0) return a;
    const bounded = l === network.sizes.length - 1 || network.activation === 'tanh' || network.activation === 'sigmoid';
    if (bounded) return a;
    let top = 1e-9;
    for (const v of a) top = Math.max(top, Math.abs(v));
    const scale = this.scales[l] = Math.max(top, (this.scales[l] ?? 0) * 0.97);
    return a.map((v) => v / scale);
  }

  #place(l, i) {
    const layer = this.layout.layers[l], p = layer.picture;
    if (!p) return layer.neurons[i];
    const dot = p.side / 28;
    return { x: p.x + ((i % 28) + 0.5) * dot, y: p.y + (Math.floor(i / 28) + 0.5) * dot };
  }

  #drawLines(ctx, l, w, from, values, errors, show) {
    const chosen = this.selected, layout = this.layout;
    let places = this.lines[l];
    if (chosen && (chosen.layer === l + 1 || chosen.layer === l)) {
      const all = chosen.layer === l
        ? Uint32Array.from({ length: w.length / from }, (_, j) => j * from + chosen.neuron)
        : Uint32Array.from({ length: from }, (_, i) => chosen.neuron * from + i);
      places = all.length > MOST_LINES ? strongest(w.subarray(all[0], all[0] + from), MOST_LINES).map((i) => all[0] + i) : all;
    }
    let topWeight = 1e-9, topSignal = 1e-9;
    for (const k of places) {
      topWeight = Math.max(topWeight, Math.abs(w[k]));
      topSignal = Math.max(topSignal, Math.abs(w[k] * values[k % from]));
    }
    const dim = chosen && chosen.layer !== l && chosen.layer !== l + 1 ? 0.25 : 1;
    const crowd = Math.min(1, 14 / Math.sqrt(places.length)); // many lines are drawn fainter
    const paths = new Map();
    const moving = [];
    for (const k of places) {
      const i = k % from, j = (k - i) / from;
      const strength = Math.abs(w[k]) / topWeight, light = Math.abs(w[k] * values[i]) / topSignal;
      const a = this.#place(l, i), b = this.#place(l + 1, j);
      const x1 = a.x + (layout.layers[l].radius ?? 0), x2 = b.x - layout.layers[l + 1].radius;
      const key = (w[k] < 0 ? 100 : 0) + Math.min(WIDTHS - 1, Math.floor(strength * WIDTHS)) * 10 + Math.min(LIGHTS - 1, Math.floor(light * LIGHTS));
      if (!paths.has(key)) paths.set(key, []);
      paths.get(key).push(x1, a.y, x2, b.y);
      const force = show.pulse === 'forward' ? light : Math.abs(errors?.[j] ?? 0) * strength;
      if (show.between(l) !== null && force > 0.06) moving.push(x1, a.y, x2, b.y);
    }
    const passed = show.passed(l);
    for (const [key, list] of paths) {
      const light = key % 10, wide = Math.floor((key % 100) / 10);
      ctx.beginPath();
      for (let n = 0; n < list.length; n += 4) { ctx.moveTo(list[n], list[n + 1]); ctx.lineTo(list[n + 2], list[n + 3]); }
      ctx.strokeStyle = show.changing ? COLOURS.ink : key >= 100 ? COLOURS.minus : COLOURS.plus;
      ctx.lineWidth = 0.5 + wide * 0.65;
      ctx.globalAlpha = Math.min(1, (0.1 + 0.1 * wide + (passed ? 0.22 * light : 0)) * crowd * 1.5) * dim * (show.changing ? 1.2 * (1 - show.changing) + 0.2 : 1);
      ctx.stroke();
    }
    const t = show.between(l);
    if (t !== null) {
      ctx.globalAlpha = 0.95;
      ctx.fillStyle = show.pulse === 'back' ? COLOURS.error : COLOURS.plusBright;
      ctx.beginPath();
      for (let n = 0; n < moving.length; n += 4) {
        const x = moving[n] + (moving[n + 2] - moving[n]) * t, y = moving[n + 1] + (moving[n + 3] - moving[n + 1]) * t;
        ctx.moveTo(x + 2.4, y); ctx.arc(x, y, 2.4, 0, 7);
      }
      ctx.fill();
    }
    ctx.globalAlpha = 1;
  }

  #drawNeuron(ctx, { x, y }, r, l, j, value, error) {
    const colour = css(heat(value)), size = Math.min(1, Math.abs(value));
    if (size > 0.25 && r > 3) { // the light around a neuron that is awake
      const glow = ctx.createRadialGradient(x, y, r * 0.8, x, y, r * 1.9);
      glow.addColorStop(0, colour); glow.addColorStop(1, 'rgba(0,0,0,0)');
      ctx.globalAlpha = 0.5 * size;
      ctx.fillStyle = glow;
      ctx.beginPath(); ctx.arc(x, y, r * 1.9, 0, 7); ctx.fill();
      ctx.globalAlpha = 1;
    }
    const picture = r >= 6 ? this.pictures[l]?.[j] : null;
    ctx.beginPath(); ctx.arc(x, y, r, 0, 7);
    ctx.fillStyle = picture ? COLOURS.surface : colour;
    ctx.fill();
    if (picture) {
      ctx.save(); ctx.clip();
      ctx.drawImage(picture, x - r, y - r, 2 * r, 2 * r);
      ctx.restore();
      ctx.beginPath(); ctx.arc(x, y, r, 0, 7);
      ctx.strokeStyle = colour; ctx.lineWidth = Math.max(1.5, r * 0.14); ctx.stroke();
    } else if (r > 3) { ctx.strokeStyle = 'rgba(255,255,255,0.18)'; ctx.lineWidth = 1; ctx.stroke(); }
    if (Math.abs(error) > 0.04) {
      ctx.beginPath(); ctx.arc(x, y, r + 2, 0, 7);
      ctx.strokeStyle = COLOURS.error; ctx.lineWidth = 0.8 + 2.4 * Math.abs(error); ctx.stroke();
    }
    if (this.selected?.layer === l && this.selected.neuron === j) {
      ctx.beginPath(); ctx.arc(x, y, r + 4, 0, 7);
      ctx.strokeStyle = COLOURS.ink; ctx.lineWidth = 2; ctx.stroke();
    }
  }

  #drawPicture(ctx, { x, y, side }, input) {
    this.input = digitPicture(this.document, input, this.input);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.input, x, y, side, side);
    ctx.imageSmoothingEnabled = true;
    ctx.strokeStyle = COLOURS.axis; ctx.lineWidth = 1;
    ctx.strokeRect(x - 0.5, y - 0.5, side + 1, side + 1);
  }

  #drawTitles(ctx, layout, sizes, width) {
    const narrow = width < 480, last = sizes.length - 1;
    ctx.textAlign = 'center'; ctx.textBaseline = 'alphabetic';
    layout.layers.forEach((layer, l) => {
      const middle = (layer.left + layer.right) / 2;
      const title = l === 0 ? 'Input' : l === last ? (narrow && last > 5 ? 'Out' : 'Output') : narrow ? `L${l}` : `Layer ${l}`;
      ctx.fillStyle = COLOURS.ink; ctx.font = `600 12px ${FONT}`;
      ctx.fillText(title, Math.max(middle, 18), 13);
      ctx.fillStyle = COLOURS.quiet; ctx.font = `11px ${FONT}`;
      ctx.fillText(l === 0 && layer.picture ? (narrow ? '784' : '784 dots') : String(sizes[l]), Math.max(middle, 18), 27);
    });
    if (sizes[0] === 2) {
      ctx.textAlign = 'right'; ctx.textBaseline = 'middle';
      layout.layers[0].neurons.forEach((n, i) => ctx.fillText('xy'[i], n.x - layout.layers[0].radius - 5, n.y));
    }
  }

  #drawAnswers(ctx, layout, { activations, label }, sizes, lit) {
    const layer = layout.layers.at(-1), chances = activations.at(-1), narrow = layout.width < 480;
    let top = 0;
    chances.forEach((v, j) => { if (v > chances[top]) top = j; });
    ctx.textAlign = 'left'; ctx.textBaseline = 'middle';
    layer.neurons.forEach((n, j) => {
      const x = n.x + layer.radius + 7, first = j === top && lit === 1;
      ctx.fillStyle = first ? COLOURS.ink : COLOURS.quiet;
      ctx.font = `${first ? 700 : 400} ${narrow ? 11 : 14}px ${FONT}`;
      if (sizes[0] === 2) {
        ctx.fillStyle = COLOURS.classes[j]; ctx.beginPath(); ctx.arc(x + 4, n.y, 5, 0, 7); ctx.fill();
        ctx.fillStyle = first ? COLOURS.ink : COLOURS.quiet;
      } else ctx.fillText(String(j), x, n.y);
      if (lit === 1 && !Number.isNaN(chances[j])) {
        ctx.font = `${first ? 600 : 400} ${narrow ? 10 : 12}px ${FONT}`;
        ctx.fillText(`${Math.round(chances[j] * 100)}%`, x + (narrow ? 11 : 18), n.y);
      }
      if (j === label) { // the right answer
        ctx.strokeStyle = COLOURS.ink; ctx.lineWidth = 1.5; ctx.lineCap = 'round'; ctx.lineJoin = 'round';
        const cx = layout.width - (narrow ? 8 : 16);
        ctx.beginPath(); ctx.moveTo(cx - 4, n.y); ctx.lineTo(cx - 1, n.y + 3.5); ctx.lineTo(cx + 5, n.y - 4); ctx.stroke();
      }
    });
  }

  /** What each neuron looks for: with digits the weights of the first layer, with points the whole square. */
  #makePictures(network) {
    const { sizes, weights } = network, pictures = [], old = this.pictures; // drawn over, not made anew
    if (sizes[0] === 784) {
      if (sizes.length > 2) pictures[1] = Array.from({ length: sizes[1] }, (_, j) => weightPicture(this.document, weights[0], j, old[1]?.[j]));
      return pictures;
    }
    neuronMaps(network, MAP).forEach((maps, l) => { if (l) pictures[l] = maps.map((map, j) => mapPicture(this.document, map, MAP, old[l]?.[j])); });
    return pictures;
  }
}

/** For each layer and neuron its values all over the square from (-1, -1) to (1, 1), row by row from the top. */
export function neuronMaps(network, side) {
  const maps = network.sizes.map((n) => Array.from({ length: n }, () => new Float32Array(side * side)));
  for (let row = 0; row < side; row++) for (let col = 0; col < side; col++) {
    network.forward([((col + 0.5) / side) * 2 - 1, 1 - ((row + 0.5) / side) * 2]);
    network.activations.forEach((a, l) => a.forEach((v, j) => { maps[l][j][row * side + col] = v; }));
  }
  return maps;
}
export function mapPicture(document, map, side, into) {
  let top = 1e-9;
  for (const v of map) top = Math.max(top, Math.abs(v));
  return dots(document, side, side, (x, y) => heat(map[y * side + x] / top), into);
}

/** What is lit, what is moving and what is to blame at this moment of slow motion. */
function moment(stage, layers) {
  const last = layers - 1, all = { lit: () => 1, blamed: () => 0, passed: () => true, between: () => null, pulse: null, changing: 0 };
  if (!stage) return all;
  if (stage.name === 'forward') {
    const front = stage.at * last;
    return {
      ...all, pulse: 'forward',
      lit: (l) => (l === 0 || front >= l ? 1 : 0),
      passed: (l) => front >= l + 1,
      between: (l) => (front > l && front < l + 1 ? front - l : null),
    };
  }
  if (stage.name === 'compare') return { ...all, blamed: (l) => (l === last ? 1 : 0) };
  if (stage.name === 'back') {
    const front = last - stage.at * last;
    return { ...all, pulse: 'back', blamed: (l) => (l > 0 && l >= front ? 1 : 0), between: (l) => (front > l && front < l + 1 ? front - l : null) };
  }
  return { ...all, blamed: (l) => (l > 0 ? 1 - stage.at : 0), changing: Math.max(0.001, stage.at) };
}
