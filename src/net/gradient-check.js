import { random } from './random.js';
import { example } from './trainer.js';

const STEP = 1e-5;

/**
 * Checks backpropagation without trusting it: moves a weight a tiny bit up and
 * down, measures how the loss changes, and compares that with the gradient.
 * Checks every weight and bias, or `limit` of them picked at random, every second
 * one from those with a slope: for one example most slopes are zero, and
 * comparing zero with zero proves little. `steepest` is the largest slope measured.
 * A weight whose tiny move pushes a neuron over the kink of ReLU is left out,
 * because there the slope is different on the two sides.
 */
export function checkGradients(net, input, label, { limit = Infinity, seed = 1 } = {}) {
  input = Float64Array.from(input);
  net.clearGradients();
  net.forward(input);
  net.backward(label);
  const steep = [], places = [];
  for (let l = 0; l < net.weights.length; l++) {
    for (let i = 0; i < net.weights[l].length; i++) places.push([net.weights[l], i, net.weightGradients[l][i]]);
    for (let i = 0; i < net.biases[l].length; i++) places.push([net.biases[l], i, net.biasGradients[l][i]]);
  }
  for (const p of places) if (p[2] !== 0) steep.push(p);
  const done = new Set();
  net.clearGradients();
  const signs = () => net.sums.slice(1, -1).map((z) => z.map(Math.sign).join()).join();
  const lossOf = () => {
    net.forward(input);
    const loss = net.backward(label);
    net.clearGradients();
    return loss;
  };
  const r = random(seed), bent = net.activation === 'relu' || net.activation === 'leaky';
  let worst = 0, steepest = 0, checked = 0, left = 0;
  for (let n = 0; done.size < limit && places.length; n++) {
    const from = limit < Infinity && n % 2 && steep.length ? steep : places;
    const pick = limit < Infinity ? r.below(from.length) : from.length - 1;
    const place = from[pick], [array, i, gradient] = place;
    from[pick] = from.at(-1);
    from.pop();
    if (done.has(place)) continue;
    done.add(place);
    const before = array[i];
    array[i] = before + STEP;
    const up = lossOf(), signsUp = bent && signs();
    array[i] = before - STEP;
    const down = lossOf(), signsDown = bent && signs();
    array[i] = before;
    if (signsUp !== signsDown) { left++; continue; }
    checked++;
    const slope = (up - down) / (2 * STEP);
    steepest = Math.max(steepest, Math.abs(slope));
    worst = Math.max(worst, Math.abs(slope - gradient));
  }
  net.forward(input);
  return { worst, steepest, checked, left };
}

/** Of `count` examples from `start` on, the one the net does worst on: there the slopes are large. */
export function unsure(net, data, start, count = 100) {
  let worst = start % data.count, least = Infinity;
  for (let n = 0; n < Math.min(count, data.count); n++) {
    const i = (start + n) % data.count, chance = net.forward(example(data, i))[data.labels[i]];
    if (chance < least) { least = chance; worst = i; }
  }
  return worst;
}
