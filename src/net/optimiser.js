export const OPTIMISERS = {
  adam: { name: 'Adam' },
  momentum: { name: 'Momentum' },
  sgd: { name: 'Plain descent (SGD)' },
};
const MOMENTUM = 0.9, MEAN = 0.9, SPREAD = 0.999, TINY = 1e-8;

/** Changes the weights and biases of a net a little against their gradients. */
export class Optimiser {
  constructor(net, kind) {
    if (!Object.hasOwn(OPTIMISERS, kind)) throw new Error(`Unknown optimiser: ${kind}`);
    this.net = net;
    this.kind = kind;
    this.steps = 0;
    const like = (arrays) => arrays.map((a) => new Float64Array(a.length));
    const all = [...net.weights, ...net.biases];
    this.speed = kind === 'sgd' ? [] : like(all);  // running mean of the gradients
    this.spread = kind === 'adam' ? like(all) : []; // running mean of their squares
  }

  /** `count` examples have been added up in the gradients. Decay pulls weights, not biases, towards zero. */
  step({ rate, decay, count }) {
    const { net, kind } = this;
    this.steps++;
    const values = [...net.weights, ...net.biases], gradients = [...net.weightGradients, ...net.biasGradients];
    const meanGrown = 1 - MEAN ** this.steps, spreadGrown = 1 - SPREAD ** this.steps;
    values.forEach((w, k) => {
      const g = gradients[k], v = this.speed[k], s = this.spread[k];
      const pull = k < net.weights.length ? decay : 0;
      for (let i = 0; i < w.length; i++) {
        const slope = g[i] / count + pull * w[i];
        if (kind === 'sgd') w[i] -= rate * slope;
        else if (kind === 'momentum') w[i] -= rate * (v[i] = MOMENTUM * v[i] + slope);
        else {
          v[i] = MEAN * v[i] + (1 - MEAN) * slope;
          s[i] = SPREAD * s[i] + (1 - SPREAD) * slope * slope;
          w[i] -= rate * (v[i] / meanGrown) / (Math.sqrt(s[i] / spreadGrown) + TINY);
        }
      }
    });
  }
}
