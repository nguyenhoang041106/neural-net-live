import { random } from '../net/random.js';

const NOISE = 0.06;
const usual = (hidden, more = {}) => ({ hidden, activation: 'tanh', optimiser: 'adam', rate: 0.01, batch: 10, decay: 0, ...more });

/** Points in a square with corners at -1 and 1. `point` gives one of a class; t runs evenly from 0 to 1. */
export const TOYS = {
  xor: {
    name: 'XOR', classes: 2, usual: usual([4]),
    point(label, t, r) {
      const side = r.next() < 0.5 ? 1 : -1, other = label ? -side : side;
      return [side * r.between(0.12, 0.95), other * r.between(0.12, 0.95)];
    },
  },
  circles: {
    name: 'Circles', classes: 2, usual: usual([6]),
    point(label, t, r) {
      const radius = label ? 0.85 : 0.35 * Math.sqrt(r.next()), angle = 2 * Math.PI * t;
      return [radius * Math.cos(angle), radius * Math.sin(angle)];
    },
  },
  moons: {
    name: 'Moons', classes: 2, usual: usual([8], { activation: 'relu' }),
    point(label, t) {
      const angle = Math.PI * t, x = Math.cos(angle), y = Math.sin(angle);
      return label ? [0.3 + 0.6 * x, 0.18 - 0.6 * y] : [-0.3 + 0.6 * x, -0.18 + 0.6 * y];
    },
  },
  spirals: {
    name: 'Two spirals', classes: 2, usual: usual([16, 16], { activation: 'relu' }),
    point: (label, t) => arm(label / 2, t, 1.6),
  },
  arms: {
    name: 'Three arms', classes: 3, usual: usual([16, 16], { activation: 'relu' }),
    point: (label, t) => arm(label / 3, t, 1),
  },
};

function arm(turn, t, turns) {
  const angle = 2 * Math.PI * (turn + turns * t), radius = 0.08 + 0.87 * t;
  return [radius * Math.cos(angle), radius * Math.sin(angle)];
}

export function makeToy(name, { seed, train = 300, test = 150 }) {
  const { classes, point } = TOYS[name];
  const make = (count, r) => {
    const inputs = new Float64Array(count * 2), labels = new Uint8Array(count);
    for (let i = 0; i < count; i++) {
      const label = i % classes;
      const [x, y] = point(label, r.next(), r);
      inputs[2 * i] = x + NOISE * 0.5 * r.normal();
      inputs[2 * i + 1] = y + NOISE * 0.5 * r.normal();
      labels[i] = label;
    }
    return { size: 2, classes, count, inputs, labels };
  };
  return { train: make(train, random(seed * 2 + 1)), test: make(test, random(seed * 2 + 2)) };
}
