/**
 * What a neuron makes of its sum z. `slope` gets the sum and the value the
 * neuron gave, because for sigmoid and tanh the slope follows from the value.
 */
export const ACTIVATIONS = {
  relu: { name: 'ReLU', value: (z) => (z > 0 ? z : 0), slope: (z) => (z > 0 ? 1 : 0) },
  leaky: { name: 'Leaky ReLU', value: (z) => (z > 0 ? z : 0.01 * z), slope: (z) => (z > 0 ? 1 : 0.01) },
  tanh: { name: 'Tanh', value: Math.tanh, slope: (z, a) => 1 - a * a },
  sigmoid: { name: 'Sigmoid', value: (z) => 1 / (1 + Math.exp(-z)), slope: (z, a) => a * (1 - a) },
};
