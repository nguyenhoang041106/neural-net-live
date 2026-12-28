/**
 * Backpropagation, one step further: instead of the weights, the input is
 * changed step by step so that the net sees `label` in it. Starts from a faint
 * grey, because nothing at all would leave every ReLU neuron exactly on its kink.
 * Works on a copy, so training is not disturbed.
 */
export function imagine(network, label, { steps = 60, stride = 0.6, fade = 0.02 } = {}) {
  const net = network.copy();
  const input = new Float64Array(net.sizes[0]).fill(0.05);
  for (let n = 0; n < steps; n++) {
    net.forward(input);
    net.backward(label);
    const slope = net.inputGradient();
    let length = 0;
    for (let i = 0; i < slope.length; i++) length += slope[i] * slope[i];
    length = Math.sqrt(length);
    if (!(length > 1e-12)) break;
    for (let i = 0; i < input.length; i++) {
      input[i] = Math.min(1, Math.max(0, input[i] * (1 - fade) - (stride * slope[i]) / length));
    }
  }
  return { input, chance: net.forward(input)[label] };
}
