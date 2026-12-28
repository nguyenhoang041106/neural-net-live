import test from 'node:test';
import assert from 'node:assert/strict';
import { reading, favourites } from '../src/net/reading.js';
import { Network } from '../src/net/network.js';

// The net says class 0 when the first input is larger than the second.
const net = new Network({ sizes: [2, 2, 2], activation: 'relu', seed: 1 });
net.weights[0].set([1, 0, 0, 1]); net.weights[1].set([1, -1, -1, 1]);
const data = { size: 2, classes: 2, count: 5, inputs: Float64Array.from([3, 0, 0, 1, 2, 1, 0, 5, 1, 0]), labels: Uint8Array.from([0, 1, 1, 0, 0]) };

test('reading counts what was taken for what and lists the mistakes, the most certain first', () => {
  const r = reading(net, data);
  assert.deepEqual(r.matrix.map((row) => [...row]), [[2, 1], [1, 1]]); // rows: the answer, columns: what the net said
  assert.deepEqual(r.wrong.map((w) => [w.index, w.label, w.guess]), [[3, 0, 1], [2, 1, 0]]);
  assert.ok(r.wrong[0].chance > r.wrong[1].chance);
});

test('favourites are the examples that wake a neuron most; a silent neuron has none', () => {
  assert.deepEqual(favourites(net, data, 1, 1, 2), [3, 1]);
  assert.deepEqual(favourites(net, data, 1, 0, 9), [0, 2, 4]);
});
