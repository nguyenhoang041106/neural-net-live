const LARGEST = 22, GAP = 1.22; // neurons touch at 1
const TITLE = 34;               // room above for the names of the layers
const EDGE = 8;

/**
 * Places every neuron. The 784 dots of a digit are drawn as one picture. A
 * layer with many neurons gets several columns; the layers share the width.
 * `answers` is the room kept free on the right for the names of the classes.
 */
export function layOut({ sizes, width, height }) {
  const last = sizes.length - 1, narrow = width < 480;
  const answers = narrow ? 58 : 86, top = TITLE, room = height - top - EDGE, middle = top + room / 2;
  const isPicture = sizes[0] === 784;
  const layers = [];
  let left;
  if (isPicture) {
    const side = Math.min(room, Math.max(narrow ? 64 : 84, Math.min(width * 0.2, 170)));
    layers.push({ picture: { x: EDGE, y: middle - side / 2, side }, left: EDGE, right: EDGE + side });
    left = EDGE + side;
  } else {
    const radius = Math.min(LARGEST, room / (2 * sizes[0] * GAP), narrow ? 13 : LARGEST);
    const x = EDGE + radius + 14;
    layers.push(column(sizes[0], x, radius, 1, middle, room));
    left = layers[0].right;
  }
  const endRadius = Math.min(narrow ? 11 : 17, room / (2 * sizes[last] * GAP));
  const endX = width - answers - endRadius * GAP;
  const hidden = sizes.slice(1, -1), share = (endX - endRadius * GAP - left) / (hidden.length + (hidden.length ? 0.45 : 1));
  hidden.forEach((n, k) => {
    // The columns of a layer may take a good half of its share; the rest is for the lines.
    const wide = share * 0.56;
    let best = { radius: 0 };
    for (let columns = 1; columns <= n; columns++) {
      const rows = Math.ceil(n / columns);
      const radius = Math.min(LARGEST, room / (2 * rows * GAP), wide / (2 * columns * GAP));
      if (radius > best.radius + 0.01) best = { radius, columns };
    }
    const centre = left + share * (k + 0.45) + share * 0.28;
    layers.push(column(n, centre, best.radius, best.columns, middle, room));
  });
  layers.push(column(sizes[last], endX, endRadius, 1, middle, room));
  return { width, height, top, answers, layers };
}

function column(n, centre, radius, columns, middle, room) {
  const rows = Math.ceil(n / columns), across = 2 * radius * GAP;
  const down = Math.min(room / rows, columns === 1 ? Math.max(across, Math.min(2.9 * radius, 62)) : across);
  const neurons = Array.from({ length: n }, (_, i) => {
    const row = Math.floor(i / columns), inRow = row === rows - 1 ? n - row * columns : columns;
    return { x: centre + ((i % columns) - (inRow - 1) / 2) * across, y: middle + (row - (rows - 1) / 2) * down };
  });
  return { neurons, radius, left: centre - (columns * across) / 2, right: centre + (columns * across) / 2 };
}

/** The neuron at a place, or up to 8 pixels beside it. */
export function neuronAt(layout, x, y) {
  let found = null, nearest = Infinity;
  layout.layers.forEach((layer, l) => {
    layer.neurons?.forEach((n, i) => {
      const away = Math.hypot(n.x - x, n.y - y) - layer.radius;
      if (away < Math.min(8, nearest)) { nearest = away; found = { layer: l, neuron: i }; }
    });
  });
  return found;
}

/** The places of the `count` weights furthest from zero. */
export function strongest(weights, count) {
  const all = Uint32Array.from(weights, (_, i) => i);
  if (weights.length <= count) return all;
  const limit = Float64Array.from(weights, Math.abs).sort()[weights.length - count];
  return all.filter((i) => Math.abs(weights[i]) >= limit).subarray(0, count);
}
