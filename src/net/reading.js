import { best, example } from './trainer.js';

/** Runs all the data through the net. In `matrix` the row is the right answer, the column what the net said. */
export function reading(network, data) {
  const matrix = Array.from({ length: data.classes }, () => new Uint32Array(data.classes));
  const wrong = [];
  for (let i = 0; i < data.count; i++) {
    const chances = network.forward(example(data, i)), guess = best(chances), label = data.labels[i];
    matrix[label][guess]++;
    if (guess !== label) wrong.push({ index: i, label, guess, chance: chances[guess] });
  }
  wrong.sort((a, b) => b.chance - a.chance);
  return { matrix, wrong };
}

/** The examples for which a neuron gives the largest values, as long as they are above zero. */
export function favourites(network, data, layer, neuron, count) {
  const values = Array.from({ length: data.count }, (_, i) => {
    network.forward(example(data, i));
    return [network.activations[layer][neuron], i];
  });
  return values.filter(([v]) => v > 0).sort((a, b) => b[0] - a[0]).slice(0, count).map(([, i]) => i);
}
