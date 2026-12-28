import test from 'node:test';
import assert from 'node:assert/strict';
import { Network } from '../src/net/network.js';
import { Trainer, evaluate } from '../src/net/trainer.js';
import { Optimiser, OPTIMISERS } from '../src/net/optimiser.js';
import { ACTIVATIONS } from '../src/net/activations.js';
import { TOYS, makeToy } from '../src/data/toys.js';
import fs from 'node:fs';

const XOR = { size: 2, classes: 2, count: 4, inputs: Float64Array.from([0, 0, 0, 1, 1, 0, 1, 1]), labels: Uint8Array.from([0, 1, 1, 0]) };

function train(data, { hidden = [4], activation = 'tanh', kind = 'adam', rate = 0.05, batch = 4, steps = 500, seed = 1, decay = 0 } = {}) {
  const network = new Network({ sizes: [data.size, ...hidden, data.classes], activation, seed });
  const trainer = new Trainer({ network, data, seed, batch, rate, decay, optimiser: kind });
  for (let i = 0; i < steps; i++) trainer.step();
  return { network, trainer, result: evaluate(network, data) };
}

test('XOR: the net learns the whole truth table, for every activation', () => {
  for (const activation of Object.keys(ACTIVATIONS)) {
    const wins = [1, 2, 3, 4, 5].filter((seed) => {
      const { result, network } = train(XOR, { activation, seed, hidden: [8], steps: 1500 });
      return result.accuracy === 1 && network.forward([1, 0])[1] > 0.95;
    });
    assert.ok(wins.length >= 4, `${activation}: ${wins.length} of 5`);
  }
});

test('XOR: without a hidden layer it cannot be learnt', () => {
  const { result } = train(XOR, { hidden: [], steps: 3000 });
  assert.ok(result.accuracy <= 0.75);
  assert.ok(result.loss > 0.69, `${result.loss}`); // ln 2: no better than tossing a coin
});

for (const kind of Object.keys(OPTIMISERS)) {
  test(`XOR: learnt with ${kind}`, () => {
    const rate = kind === 'adam' ? 0.05 : kind === 'momentum' ? 0.1 : 0.5;
    assert.equal(train(XOR, { kind, rate, hidden: [8], steps: 3000 }).result.accuracy, 1);
  });
}

/** Made by tools/reference.py with JAX and Optax, which find gradients and take steps in their own way. */
const reference = JSON.parse(fs.readFileSync(new URL('./reference.json', import.meta.url)));
for (const c of reference) {
  test(`every weight agrees with JAX after ${c.batches.length} steps: ${c.activation}, ${c.optimiser}, decay ${c.decay}`, () => {
    const net = new Network({ sizes: c.sizes, activation: c.activation, seed: 1 });
    c.startWeights.forEach((w, l) => net.weights[l].set(w));
    c.startBiases.forEach((b, l) => net.biases[l].set(b));
    const optimiser = new Optimiser(net, c.optimiser);
    c.batches.forEach((batch, i) => {
      let loss = 0;
      batch.forEach(([x, y]) => { net.forward(x); loss += net.backward(y); });
      assert.ok(Math.abs(loss / batch.length - c.losses[i]) < 1e-9, `loss of step ${i}`);
      optimiser.step({ rate: c.rate, decay: c.decay, count: batch.length });
      net.clearGradients();
    });
    c.endWeights.forEach((w, l) => w.forEach((v, i) => assert.ok(Math.abs(v - net.weights[l][i]) < 1e-9, `${v} ${net.weights[l][i]}`)));
    c.endBiases.forEach((w, l) => w.forEach((v, i) => assert.ok(Math.abs(v - net.biases[l][i]) < 1e-9)));
  });
}

test('every example is used once in each round, in a new order', () => {
  const data = makeToy('moons', { seed: 1 }).train;
  const network = new Network({ sizes: [2, 2, 2], activation: 'tanh', seed: 1 });
  const trainer = new Trainer({ network, data, seed: 1, batch: 7, rate: 0.01, decay: 0, optimiser: 'sgd' });
  const rounds = [[], []];
  while (trainer.round < 2) { const round = trainer.round; trainer.step(); rounds[round].push(...trainer.used); }
  for (const r of rounds) assert.deepEqual([...r].sort((a, b) => a - b), Array.from({ length: data.count }, (_, i) => i));
  assert.notDeepEqual(rounds[0], rounds[1]);
  assert.equal(trainer.seen, 2 * data.count);
});

test('a step can be taken in two halves: find the slopes, then change the weights', () => {
  const make = () => {
    const network = new Network({ sizes: [2, 3, 2], activation: 'tanh', seed: 4 });
    return new Trainer({ network, data: XOR, seed: 2, batch: 2, rate: 0.1, decay: 0, optimiser: 'sgd' });
  };
  const whole = make(), halves = make();
  whole.step();
  const before = [...halves.network.weights[0]];
  halves.findSlopes();
  assert.deepEqual([...halves.network.weights[0]], before);
  halves.changeWeights();
  assert.deepEqual([...halves.network.weights[0]], [...whole.network.weights[0]]);
});

test('numbers that blow up are noticed and stop the training', () => {
  const { trainer } = train(makeToy('spirals', { seed: 1 }).train, { kind: 'sgd', rate: 1e6, activation: 'relu', hidden: [8, 8], steps: 200 });
  assert.equal(trainer.broken, true);
  const seen = trainer.seen;
  trainer.step();
  assert.equal(trainer.seen, seen);
});

test('evaluate counts right answers and can look at a part', () => {
  const net = new Network({ sizes: [2, 2], activation: 'relu', seed: 1 });
  net.weights[0].fill(0); net.biases[0].set([5, 0]); // always says class 0
  const all = evaluate(net, XOR);
  assert.equal(all.accuracy, 0.5);
  assert.equal(all.count, 4);
  assert.equal(evaluate(net, XOR, 0, 1).accuracy, 1);
});

test('weight decay keeps the weights smaller', () => {
  const data = makeToy('moons', { seed: 1 }).train;
  const size = (decay) => train(data, { decay, steps: 800 }).network.weights[0].reduce((t, v) => t + v * v, 0);
  assert.ok(size(0.03) < 0.5 * size(0));
});

for (const name of Object.keys(TOYS)) {
  test(`toy data ${name}: balanced, inside the square, train and test differ, same seed same points`, () => {
    const { train: a, test: b } = makeToy(name, { seed: 3 });
    assert.equal(a.size, 2);
    for (const d of [a, b]) {
      assert.equal(d.inputs.length, d.count * 2);
      assert.equal(d.labels.length, d.count);
      assert.ok(d.inputs.every((v) => Math.abs(v) <= 1.25), 'inside');
      for (let c = 0; c < d.classes; c++) {
        const n = d.labels.filter((l) => l === c).length;
        assert.ok(Math.abs(n - d.count / d.classes) <= 1, `class ${c}: ${n}`);
      }
    }
    assert.notDeepEqual([...a.inputs.slice(0, 20)], [...b.inputs.slice(0, 20)]);
    assert.deepEqual([...makeToy(name, { seed: 3 }).train.inputs], [...a.inputs]);
  });

  test(`toy data ${name} can be learnt with its usual settings, on points it has never seen`, () => {
    const good = [1, 2, 3, 4, 5].filter((seed) => {
      const { train: data, test: fresh } = makeToy(name, { seed });
      const u = TOYS[name].usual;
      const { network } = train(data, { hidden: u.hidden, activation: u.activation, kind: u.optimiser, rate: u.rate, batch: u.batch, seed, steps: 4000 });
      return evaluate(network, fresh).accuracy >= 0.93;
    });
    assert.ok(good.length >= 4, `${good.length} of 5`);
  });
}

test('examples can be changed on their way into the net, the data itself is not', () => {
  const before = [...XOR.inputs];
  const network = new Network({ sizes: [2, 3, 2], activation: 'tanh', seed: 4 });
  const trainer = new Trainer({ network, data: XOR, seed: 2, batch: 1, rate: 0.1, decay: 0, optimiser: 'sgd', change: (x) => x.map((v) => v + 5) });
  trainer.step();
  const i = trainer.used[0];
  assert.deepEqual([...network.activations[0]], [XOR.inputs[2 * i] + 5, XOR.inputs[2 * i + 1] + 5]);
  assert.deepEqual([...XOR.inputs], before);
});
