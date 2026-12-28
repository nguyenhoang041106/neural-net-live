import { Optimiser } from './optimiser.js';
import { random } from './random.js';

/**
 * Data is { size, classes, count, inputs, labels }: the examples stand one
 * after another in `inputs`, `size` numbers each.
 */
export const example = (data, i) => data.inputs.subarray(i * data.size, (i + 1) * data.size);

const BLOWN_UP = 1000; // even certain and wrong every time costs far less in a sane net

/**
 * Trains a net in small batches. `rate`, `decay` and `batch` may be changed at any
 * time, and so may `change`, a function that alters an example before the net sees it.
 */
export class Trainer {
  constructor({ network, data, seed, batch, rate, decay, optimiser, change = null }) {
    Object.assign(this, { network, data, batch, rate, decay, change });
    this.optimiser = new Optimiser(network, optimiser);
    this.random = random(seed);
    this.order = Uint32Array.from({ length: data.count }, (_, i) => i);
    this.at = 0;         // how far this round has come
    this.round = 0;      // full rounds through the data
    this.seen = 0;       // examples in all
    this.steps = 0;
    this.used = [];      // the examples of the last batch
    this.loss = NaN;     // mean loss of the last batch, before the weights changed
    this.broken = false; // the numbers blew up
  }

  step() {
    this.findSlopes();
    this.changeWeights();
  }

  /** Runs the next batch through the net and back. The net then holds the last example of it. */
  findSlopes() {
    if (this.broken) return;
    const { network, data, order } = this;
    if (this.at === 0) this.#shuffle();
    const end = Math.min(this.at + this.batch, data.count);
    this.used = [...order.subarray(this.at, end)];
    network.clearGradients();
    let total = 0;
    for (const i of this.used) {
      const input = example(data, i);
      network.forward(this.change ? this.change(input, this.random) : input);
      total += network.backward(data.labels[i]);
    }
    this.loss = total / this.used.length;
    if (!(this.loss < BLOWN_UP)) this.broken = true; // also when it is no number
  }

  changeWeights() {
    if (this.broken || !this.used.length) return;
    this.optimiser.step({ rate: this.rate, decay: this.decay, count: this.used.length });
    this.steps++;
    this.seen += this.used.length;
    this.at += this.used.length;
    if (this.at >= this.data.count) { this.at = 0; this.round++; }
  }

  #shuffle() {
    const { order } = this;
    for (let i = order.length - 1; i > 0; i--) {
      const j = this.random.below(i + 1);
      [order[i], order[j]] = [order[j], order[i]];
    }
  }
}

/** Mean loss and share of right answers on the examples from `start` up to `end`. */
export function evaluate(network, data, start = 0, end = data.count) {
  let loss = 0, right = 0;
  for (let i = start; i < end; i++) {
    const chances = network.forward(example(data, i)), label = data.labels[i];
    loss -= Math.log(Math.max(chances[label], 1e-300));
    if (best(chances) === label) right++;
  }
  const count = end - start;
  return { loss: loss / count, accuracy: right / count, count };
}

/** The place of the largest number. */
export function best(values) {
  let top = 0;
  for (let j = 1; j < values.length; j++) if (values[j] > values[top]) top = j;
  return top;
}
