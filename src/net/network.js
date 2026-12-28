import { ACTIVATIONS } from './activations.js';
import { random } from './random.js';

/**
 * A fully connected network. Hidden layers use the chosen activation, the
 * output layer turns its sums into chances with softmax.
 *
 * Layer 0 is the input. `weights[l]` leads from layer l to layer l + 1, one row
 * per neuron of layer l + 1: the weight from neuron i to neuron j stands at
 * j * sizes[l] + i.
 */
export class Network {
  constructor({ sizes, activation, seed }) {
    if (sizes.length < 2 || !sizes.every((n) => Number.isInteger(n) && n > 0) || sizes.at(-1) < 2) throw new Error(`These sizes make no net: ${sizes}`);
    if (!Object.hasOwn(ACTIVATIONS, activation)) throw new Error(`Unknown activation: ${activation}`);
    this.sizes = [...sizes];
    this.activation = activation;
    const pairs = sizes.slice(1).map((n, l) => [sizes[l], n]);
    this.weights = pairs.map(([from, to]) => new Float64Array(from * to));
    this.biases = pairs.map(([, to]) => new Float64Array(to));
    this.weightGradients = pairs.map(([from, to]) => new Float64Array(from * to));
    this.biasGradients = pairs.map(([, to]) => new Float64Array(to));
    this.activations = sizes.map((n) => new Float64Array(n)); // what each neuron gives
    this.sums = sizes.map((n) => new Float64Array(n));        // what it makes that from
    this.errors = sizes.map((n) => new Float64Array(n));      // how the loss changes with its sum
    this.awake = new Int32Array(sizes[0]);                    // the inputs that are not zero
    this.awakeCount = 0;
    this.#drawWeights(random(seed));
  }

  /** Small random weights, sized so that signals hardly fade or grow: He for ReLU, Glorot for the rest and the output. */
  #drawWeights(r) {
    this.weights.forEach((w, l) => {
      const from = this.sizes[l], to = this.sizes[l + 1], last = l === this.weights.length - 1;
      const bent = !last && (this.activation === 'relu' || this.activation === 'leaky');
      const spread = Math.sqrt(2 / (bent ? from : from + to));
      for (let i = 0; i < w.length; i++) w[i] = spread * r.normal();
    });
  }

  /** Sends one example through the net and gives the chance of each class. */
  forward(input) {
    const { sizes, activations, sums, weights, biases, awake } = this;
    const { value } = ACTIVATIONS[this.activation];
    const first = activations[0];
    let count = 0;
    for (let i = 0; i < first.length; i++) {
      const v = input[i];
      first[i] = v;
      if (v !== 0) awake[count++] = i;
    }
    this.awakeCount = count;
    for (let l = 0; l < weights.length; l++) {
      const from = activations[l], w = weights[l], b = biases[l], z = sums[l + 1], a = activations[l + 1];
      const n = sizes[l], last = l === weights.length - 1;
      for (let j = 0; j < z.length; j++) {
        const row = j * n;
        let sum = b[j];
        if (l === 0) for (let k = 0; k < count; k++) { const i = awake[k]; sum += w[row + i] * from[i]; }
        else for (let i = 0; i < n; i++) sum += w[row + i] * from[i];
        z[j] = sum;
        if (!last) a[j] = value(sum);
      }
    }
    softmax(sums.at(-1), activations.at(-1));
    return activations.at(-1);
  }

  /**
   * Compares the last forward pass with the right answer, works out how the
   * loss changes with every weight and bias, and adds that to the gradients.
   * Gives the loss: minus the logarithm of the chance the right class got.
   */
  backward(label) {
    const { sizes, activations, sums, weights, errors, weightGradients, biasGradients, awake, awakeCount } = this;
    const { slope } = ACTIVATIONS[this.activation];
    const top = errors.at(-1), chances = activations.at(-1);
    for (let j = 0; j < top.length; j++) top[j] = chances[j] - (j === label ? 1 : 0);
    for (let l = weights.length - 1; l >= 0; l--) {
      const n = sizes[l], from = activations[l], e = errors[l + 1], g = weightGradients[l], gb = biasGradients[l];
      for (let j = 0; j < e.length; j++) {
        const d = e[j], row = j * n;
        if (d === 0) continue;
        gb[j] += d;
        if (l === 0) for (let k = 0; k < awakeCount; k++) { const i = awake[k]; g[row + i] += d * from[i]; }
        else for (let i = 0; i < n; i++) g[row + i] += d * from[i];
      }
      if (l === 0) break;
      const back = errors[l], z = sums[l];
      this.#pullBack(l, back);
      for (let i = 0; i < n; i++) back[i] *= slope(z[i], from[i]);
    }
    return logOfSum(sums.at(-1)) - sums.at(-1)[label];
  }

  /** The errors of layer l + 1, carried back through the weights to layer l. */
  #pullBack(l, into) {
    const e = this.errors[l + 1], w = this.weights[l], n = this.sizes[l];
    into.fill(0);
    for (let j = 0; j < e.length; j++) {
      const d = e[j], row = j * n;
      if (d !== 0) for (let i = 0; i < n; i++) into[i] += d * w[row + i];
    }
  }

  /** How the loss of the last backward pass changes with each input. */
  inputGradient() {
    this.#pullBack(0, this.errors[0]);
    return this.errors[0];
  }

  clearGradients() {
    for (const g of this.weightGradients) g.fill(0);
    for (const g of this.biasGradients) g.fill(0);
  }

  /** A net of its own with the same weights. */
  copy() {
    const other = new Network({ sizes: this.sizes, activation: this.activation, seed: 1 });
    this.weights.forEach((w, l) => other.weights[l].set(w));
    this.biases.forEach((b, l) => other.biases[l].set(b));
    return other;
  }

  /** How many weights and biases there are. */
  get size() {
    return this.weights.reduce((t, w) => t + w.length, 0) + this.biases.reduce((t, b) => t + b.length, 0);
  }
}

/** Chances that add up to 1. The largest sum is taken off first, so that nothing overflows. */
function softmax(sums, into) {
  const top = largest(sums);
  let total = 0;
  for (let j = 0; j < sums.length; j++) total += into[j] = Math.exp(sums[j] - top);
  for (let j = 0; j < sums.length; j++) into[j] /= total;
}

function logOfSum(sums) {
  const top = largest(sums);
  let total = 0;
  for (let j = 0; j < sums.length; j++) total += Math.exp(sums[j] - top);
  return top + Math.log(total);
}

/** The largest number, or NaN as soon as one of them is no number. */
function largest(values) {
  let top = -Infinity;
  for (let j = 0; j < values.length; j++) if (!(values[j] <= top)) top = values[j];
  return top;
}
