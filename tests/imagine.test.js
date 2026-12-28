import test from 'node:test';
import assert from 'node:assert/strict';
import { Network } from '../src/net/network.js';
import { Trainer } from '../src/net/trainer.js';
import { imagine } from '../src/net/imagine.js';
import { packNet, openNet } from '../src/net/file.js';
import fs from 'node:fs';
import { unpackDigits } from '../src/data/digits.js';
import { makeToy } from '../src/data/toys.js';

function trained() {
  const { train } = makeToy('moons', { seed: 1 });
  const network = new Network({ sizes: [2, 8, 2], activation: 'tanh', seed: 1 });
  const trainer = new Trainer({ network, data: train, seed: 1, batch: 10, rate: 0.02, decay: 0, optimiser: 'adam' });
  for (let i = 0; i < 600; i++) trainer.step();
  return network;
}

test('an imagined input is one the net is sure about, and the net stays as it was', () => {
  const { train } = unpackDigits(fs.readFileSync(new URL('../data/digits.txt', import.meta.url), 'utf8'));
  const net = new Network({ sizes: [784, 32, 10], activation: 'relu', seed: 1 });
  const trainer = new Trainer({ network: net, data: train, seed: 1, batch: 32, rate: 0.002, decay: 0, optimiser: 'adam' });
  while (!trainer.round) trainer.step();
  net.clearGradients();
  const before = [...net.weights[0]];
  for (let label = 0; label < 10; label++) {
    const { input, chance } = imagine(net, label);
    assert.ok(chance > 0.95, `${chance}`);
    assert.ok(Math.abs(net.forward(input)[label] - chance) < 1e-12);
    assert.ok(input.every((v) => v >= 0 && v <= 1));
  }
  assert.deepEqual([...net.weights[0]], before);
  assert.ok(net.weightGradients.every((g) => g.every((v) => v === 0)));
});

test('a copy gives the same answers and goes its own way', () => {
  const net = trained(), copy = net.copy();
  assert.deepEqual([...copy.forward([0.3, 0.4])], [...net.forward([0.3, 0.4])]);
  copy.weights[0][0] += 1;
  assert.notEqual(copy.weights[0][0], net.weights[0][0]);
});

test('a saved net comes back exactly', () => {
  const net = trained();
  const settings = { rate: 0.02 };
  const back = openNet(JSON.stringify(packNet(net, { data: 'moons', settings, seen: 6000 })));
  assert.deepEqual(back.network.sizes, net.sizes);
  assert.equal(back.network.activation, 'tanh');
  net.weights.forEach((w, l) => assert.deepEqual([...back.network.weights[l]], [...w]));
  net.biases.forEach((w, l) => assert.deepEqual([...back.network.biases[l]], [...w]));
  assert.deepEqual([back.data, back.settings, back.seen], ['moons', settings, 6000]);
});

test('other files are refused with a sentence, whatever they hold', () => {
  const good = packNet(trained(), { data: 'moons', settings: {}, seen: 0 });
  const bad = [
    '', 'hello', 'null', '[]', '{}', '{"format":"neural-net","version":2}',
    JSON.stringify({ ...good, sizes: [2, 9, 2] }), JSON.stringify({ ...good, sizes: 'abc' }), JSON.stringify({ ...good, sizes: [2, 1e9, 2] }),
    JSON.stringify({ ...good, activation: 'constructor' }), JSON.stringify({ ...good, weights: [good.weights[0]] }),
    JSON.stringify({ ...good, weights: ['%%%', good.weights[1]] }), JSON.stringify({ ...good, biases: null }), JSON.stringify({ ...good, sizes: Array(40).fill(2) }),
  ];
  for (const text of bad) assert.throws(() => openNet(text), /^Error: This file/, text.slice(0, 60));
  const nan = packNet(trained(), { data: 'moons', settings: {}, seen: 0 });
  nan.biases[0] = Buffer.from(new Float64Array(8).fill(NaN).buffer).toString('base64');
  assert.throws(() => openNet(JSON.stringify(nan)), /This file/);
});
