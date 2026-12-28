/** The colours of the canvases. style.css holds the same ones for the page. */
export const COLOURS = {
  surface: '#191919', plane: '#101010', ink: '#efefef', quiet: '#9c9c9c', grid: '#303030', axis: '#474747',
  neutral: '#383838', // zero
  plus: '#338ced', plusBright: '#cce3fd', minus: '#eb6263', minusBright: '#fbd5d5',
  error: '#e24d8b',
  classes: ['#9887ef', '#d28e05', '#00a888'],
  train: '#338ced', test: '#e76624',
};

const channels = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
/** From colour a to colour b, t from 0 to 1, as [red, green, blue]. */
export function blend(a, b, t) {
  const p = channels(a), q = channels(b);
  return p.map((v, i) => Math.round(v + (q[i] - v) * t));
}

const scale = (end, bright) => Array.from({ length: 101 }, (_, i) => {
  const t = i / 100;
  return t < 0.6 ? blend(COLOURS.neutral, end, t / 0.6) : blend(end, bright, (t - 0.6) / 0.4);
});
const UP = scale(COLOURS.plus, COLOURS.plusBright), DOWN = scale(COLOURS.minus, COLOURS.minusBright);

/** The colour of a value from -1 (red) over 0 (grey) to 1 (blue), brighter the further from zero. */
export function heat(v) {
  const i = Math.round(Math.min(1, Math.abs(v)) * 100) || 0;
  return v < 0 ? DOWN[i] : UP[i];
}
export const css = ([r, g, b]) => `rgb(${r},${g},${b})`;

const light = (rgb) => rgb.reduce((sum, v, i) => {
  v /= 255;
  return sum + [0.2126, 0.7152, 0.0722][i] * (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
}, 0);
/** Black or white, whichever reads better on this colour. */
export const inkOn = (rgb) => (light(rgb) > 0.18 ? '#000000' : '#ffffff');

export const FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif';

/** Matches the canvas to its place on the page and gives a context that counts in CSS pixels. */
export function prepare(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  const sharp = Math.min(canvas.ownerDocument.defaultView.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.round(width * sharp)), h = Math.max(1, Math.round(height * sharp));
  if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(sharp, 0, 0, sharp, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

/** A small picture made dot by dot; `colour(x, y)` gives [red, green, blue]. Draws into `into` if given. */
export function dots(document, width, height, colour, into = document.createElement('canvas')) {
  if (into.width !== width || into.height !== height) { into.width = width; into.height = height; }
  const ctx = into.getContext('2d'), image = ctx.createImageData(width, height);
  for (let y = 0, i = 0; y < height; y++) {
    for (let x = 0; x < width; x++, i += 4) {
      const c = colour(x, y);
      image.data[i] = c[0]; image.data[i + 1] = c[1]; image.data[i + 2] = c[2]; image.data[i + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
  return into;
}

const GREY = Array.from({ length: 256 }, (_, i) => blend('#0b0b0b', '#efefef', i / 255));
export const digitPicture = (document, digit, into) => dots(document, 28, 28, (x, y) => GREY[Math.round(Math.min(1, Math.max(0, digit[y * 28 + x])) * 255)], into);

/** The weights from the 784 dots to one neuron: blue dots speak for it, red ones against it. */
export function weightPicture(document, weights, neuron, into) {
  const row = weights.subarray(neuron * 784, (neuron + 1) * 784);
  let top = 1e-9;
  for (const w of row) top = Math.max(top, Math.abs(w));
  return dots(document, 28, 28, (x, y) => heat(row[y * 28 + x] / top), into);
}
