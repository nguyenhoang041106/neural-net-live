const SIDE = 28, MIDDLE = (SIDE - 1) / 2;
const out = new Float32Array(SIDE * SIDE);

/** How far a digit may be changed before the net sees it, so that it sees each one a little different every round. */
export const WIGGLE = {
  turn: 0.2,   // radians, about 11 degrees
  zoom: 0.1,
  shift: 1.5,  // dots
  pick(r) {
    return { turn: r.between(-this.turn, this.turn), zoom: 1 + r.between(-this.zoom, this.zoom), x: r.between(-this.shift, this.shift), y: r.between(-this.shift, this.shift) };
  },
};

/** The digit turned (clockwise), zoomed and moved. The same array is used again for the next one. */
export function wiggle(digit, { turn, zoom, x, y }) {
  const c = Math.cos(turn) / zoom, s = Math.sin(turn) / zoom;
  for (let row = 0; row < SIDE; row++) {
    for (let col = 0; col < SIDE; col++) {
      // Where does this dot come from? Then mix the four dots around that place.
      const dx = col - MIDDLE - x, dy = row - MIDDLE - y;
      const fx = c * dx + s * dy + MIDDLE, fy = c * dy - s * dx + MIDDLE;
      const x0 = Math.floor(fx), y0 = Math.floor(fy), px = fx - x0, py = fy - y0;
      let v = 0;
      if (y0 >= 0 && y0 < SIDE) {
        if (x0 >= 0 && x0 < SIDE) v += (1 - px) * (1 - py) * digit[y0 * SIDE + x0];
        if (x0 >= -1 && x0 < SIDE - 1) v += px * (1 - py) * digit[y0 * SIDE + x0 + 1];
      }
      if (y0 >= -1 && y0 < SIDE - 1) {
        if (x0 >= 0 && x0 < SIDE) v += (1 - px) * py * digit[(y0 + 1) * SIDE + x0];
        if (x0 >= -1 && x0 < SIDE - 1) v += px * py * digit[(y0 + 1) * SIDE + x0 + 1];
      }
      out[row * SIDE + col] = v;
    }
  }
  return out;
}
