import { random } from './random.js';

const STEP = 1e-5;

/**
 * Checks backpropagation without trusting it: moves a weight a tiny bit up and
 * down, measures how the loss changes, and compares that with the gradient.
 * Checks every weight and bias, or `limit` of them picked at random.
 * A weight whose tiny move pushes a neuron over the kink of ReLU is left out,
 * because there the slope is different on the two sides.
 */
export function checkGradients(net, input, label, { limit = Infinity, seed = 1 } = {}) {
  input = Float64Array.from(input);
  net.clearGradients();
  net.forward(input);
  net.backward(label);
  const places = [];
  for (let l = 0; l < net.weights.length; l++) {
    for (let i = 0; i < net.weights[l].length; i++) places.push([net.weights[l], i, net.weightGradients[l][i]]);
    for (let i = 0; i < net.biases[l].length; i++) places.push([net.biases[l], i, net.biasGradients[l][i]]);
  }
  net.clearGradients();
  const signs = () => net.sums.slice(1, -1).map((z) => z.map(Math.sign).join()).join();
  const lossOf = () => {
    net.forward(input);
    const loss = net.backward(label);
    net.clearGradients();
    return loss;
  };
  const r = random(seed), bent = net.activation === 'relu' || net.activation === 'leaky';
  let worst = 0, checked = 0, left = 0;
  for (let n = 0; n < limit && places.length; n++) {
    const pick = limit < Infinity ? r.below(places.length) : places.length - 1;
    const [array, i, gradient] = places[pick];
    places[pick] = places.at(-1);
    places.pop();
    const before = array[i];
    array[i] = before + STEP;
    const up = lossOf(), signsUp = bent && signs();
    array[i] = before - STEP;
    const down = lossOf(), signsDown = bent && signs();
    array[i] = before;
    if (signsUp !== signsDown) { left++; continue; }
    checked++;
    worst = Math.max(worst, Math.abs((up - down) / (2 * STEP) - gradient));
  }
  net.forward(input);
  return { worst, checked, left };
}
