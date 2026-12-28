import test from 'node:test';
import assert from 'node:assert/strict';
import { Network } from '../src/net/network.js';
import { ACTIVATIONS } from '../src/net/activations.js';
import { random } from '../src/net/random.js';
import { checkGradients } from '../src/net/gradient-check.js';

const close = (a, b, tolerance = 1e-12) => assert.ok(Math.abs(a - b) <= tolerance, `${a} is not ${b}`);

/** A net small enough to work out with pen and paper. */
function byHand() {
  const net = new Network({ sizes: [2, 2, 2], activation: 'sigmoid', seed: 1 });
  net.weights[0].set([0.5, -0.5, 0.25, 0.75]);
  net.biases[0].set([0.1, -0.2]);
  net.weights[1].set([1, -1, -1, 1]);
  net.biases[1].set([0, 0.5]);
  return net;
}
const s = (z) => 1 / (1 + Math.exp(-z));

test('the forward pass gives what pen and paper give', () => {
  const net = byHand();
  const out = net.forward([1, 2]);
  const h1 = s(0.5 - 1 + 0.1), h2 = s(0.25 + 1.5 - 0.2);
  close(net.activations[1][0], h1);
  close(net.activations[1][1], h2);
  const z1 = h1 - h2, z2 = -h1 + h2 + 0.5;
  close(out[0], Math.exp(z1) / (Math.exp(z1) + Math.exp(z2)));
  close(out[0] + out[1], 1);
});

test('the backward pass gives what the chain rule gives by hand', () => {
  const net = byHand();
  const p = [...net.forward([1, 2])];
  const loss = net.backward(0);
  close(loss, -Math.log(p[0]));
  const [h1, h2] = net.activations[1];
  const d1 = p[0] - 1, d2 = p[1];                 // output errors: chance minus answer
  close(net.weightGradients[1][0], d1 * h1);
  close(net.weightGradients[1][3], d2 * h2);
  close(net.biasGradients[1][1], d2);
  const e1 = (d1 * 1 + d2 * -1) * h1 * (1 - h1);  // error of the first hidden neuron
  close(net.biasGradients[0][0], e1);
  close(net.weightGradients[0][1], e1 * 2);
  close(net.inputGradient()[0], e1 * 0.5 + (d1 * -1 + d2 * 1) * h2 * (1 - h2) * 0.25);
});

test('gradients of several examples add up until they are cleared', () => {
  const net = byHand();
  net.forward([1, 2]); net.backward(0);
  const once = net.weightGradients[0][1];
  net.forward([1, 2]); net.backward(0);
  close(net.weightGradients[0][1], 2 * once);
  net.clearGradients();
  for (const g of [...net.weightGradients, ...net.biasGradients]) assert.ok(g.every((v) => v === 0));
});

for (const activation of Object.keys(ACTIVATIONS)) {
  test(`backpropagation agrees with measured slopes: ${activation}`, () => {
    const net = new Network({ sizes: [5, 7, 6, 4, 3], activation, seed: 11 });
    const r = random(5);
    for (let n = 0; n < 4; n++) {
      const input = Array.from({ length: 5 }, () => r.normal());
      input[2] = 0; // inputs that are zero take a shortcut
      const { worst, checked } = checkGradients(net, input, n % 3);
      assert.ok(checked > 100, `${checked} checked`);
      assert.ok(worst < 1e-6, `worst difference ${worst}`);
    }
  });
}

test('checking the gradients leaves the net as it was', () => {
  const net = byHand();
  const before = JSON.stringify([net.weights, net.biases].map((a) => a.map((b) => [...b])));
  checkGradients(net, [1, 2], 1);
  assert.equal(JSON.stringify([net.weights, net.biases].map((a) => a.map((b) => [...b]))), before);
  assert.ok(net.weightGradients.every((g) => g.every((v) => v === 0)));
});

test('the check notices a wrong gradient', () => {
  const net = byHand();
  const backward = net.backward.bind(net);
  net.backward = (label) => { const l = backward(label); net.weightGradients[0][2] *= 1.01; return l; };
  assert.ok(checkGradients(net, [1, 2], 1).worst > 1e-4);
});

test('huge sums give neither infinity nor nonsense in softmax and loss', () => {
  const net = new Network({ sizes: [1, 2], activation: 'relu', seed: 1 });
  net.weights[0].set([1000, -1000]);
  const out = net.forward([1]);
  close(out[0], 1); close(out[1], 0);
  assert.equal(net.backward(1), 2000);
});

test('the same seed gives the same net, another seed another', () => {
  const make = (seed) => [...new Network({ sizes: [3, 4, 2], activation: 'tanh', seed }).weights[0]];
  assert.deepEqual(make(3), make(3));
  assert.notDeepEqual(make(3), make(4));
});

test('first weights have the spread that suits the activation', () => {
  const spread = (activation) => {
    const w = new Network({ sizes: [200, 100, 5], activation, seed: 2 }).weights[0];
    return Math.sqrt(w.reduce((t, v) => t + v * v, 0) / w.length);
  };
  close(spread('relu'), Math.sqrt(2 / 200), 0.002);          // He
  close(spread('tanh'), Math.sqrt(2 / 300), 0.002);          // Glorot
});

test('a net needs at least an input and two outputs', () => {
  for (const sizes of [[2], [2, 1], [2, 0, 2], [2, 1.5, 2]]) {
    assert.throws(() => new Network({ sizes, activation: 'relu', seed: 1 }), /sizes/);
  }
  assert.throws(() => new Network({ sizes: [2, 2], activation: 'magic', seed: 1 }), /activation/);
});

test('normal numbers have mean 0 and spread 1, and picks stay in range', () => {
  const r = random(9);
  const v = Array.from({ length: 20000 }, () => r.normal());
  const mean = v.reduce((a, b) => a + b) / v.length;
  close(mean, 0, 0.03);
  close(Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length), 1, 0.03);
  const picks = Array.from({ length: 1000 }, () => r.below(6));
  assert.deepEqual([...new Set(picks)].sort(), [0, 1, 2, 3, 4, 5]);
});
