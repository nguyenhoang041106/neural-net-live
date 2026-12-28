// Weak spots two fresh reviews found, below the page.
import test from 'node:test';
import assert from 'node:assert/strict';
import { Lab } from '../src/app/lab.js';
import { PRESETS } from '../src/app/setup.js';
import { digitFromStrokes } from '../src/draw/strokes.js';
import { openNet, packNet } from '../src/net/file.js';
import * as check from '../src/net/gradient-check.js';
import { imagine } from '../src/net/imagine.js';
import { Network } from '../src/net/network.js';
import { fewDigits } from './helpers-digits.js';

let time = 0;
const lab = (data = 'xor', cost = 1) => { const l = new Lab({ digits: fewDigits, clock: () => (time += cost), seed: 1 }); l.load(data); return l; };
const run = (l, frames) => { for (let i = 0; i < frames; i++) l.frame(1000 / 60); };

test('start over or a new shape during one step does not set off endless training', () => {
  for (const act of [(l) => l.restart(), (l) => l.change({ hidden: [3, 3] })]) {
    const l = lab();
    l.oneStep(); run(l, 30);
    act(l); run(l, 300);
    assert.equal(l.running, false);
    assert.equal(l.trainer.seen, 0);
  }
});

test('one step stays one step when a setting changes or the net is saved on the way', () => {
  for (const act of [(l) => l.change({ rate: 0.01 }), (l) => l.pack()]) {
    const l = lab();
    l.oneStep(); run(l, 30);
    act(l); run(l, 1000);
    assert.equal(l.trainer.steps, 1);
    assert.equal(l.running, false);
    assert.equal(l.latest.x, l.trainer.seen);
  }
});

test('slow motion goes from one step straight into the next', () => {
  const l = lab();
  l.speed = 'slow'; l.running = true;
  run(l, 1);
  for (let i = 0; i < 1000; i++) { l.frame(1000 / 60); assert.ok(l.stage, `frame ${i}`); }
  assert.ok(l.trainer.steps >= 2);
});

test('a frame at normal speed ends in time, however slow a step is', () => {
  const l = lab('xor', 15); // every look at the clock costs 15 ms
  l.running = true;
  l.frame(100);
  assert.ok(l.trainer.steps <= 3, `${l.trainer.steps} steps`);
  l.frame(1);
  assert.ok(l.trainer.steps <= 3, 'what was left out is not made up for');
});

test('a chosen preset starts from new weights, also when only the step differs', () => {
  const l = lab('digits');
  l.restart(PRESETS.digits.at(-1).settings);
  l.running = true; l.speed = 'fast'; run(l, 20);
  const before = l.network;
  l.restart(PRESETS.digits[0].settings);
  assert.notEqual(l.network, before);
  assert.equal(l.trainer.seen, 0);
  assert.equal(l.settings.rate, PRESETS.digits[0].settings.rate);
});

test('after a blow-up with numbers left, the measured values are those of the ruined net', () => {
  const l = lab('digits');
  l.change({ optimiser: 'momentum', rate: 3, batch: 1 });
  l.running = true; run(l, 600);
  assert.ok(l.broken);
  if (l.network.weights.every((w) => w.every(Number.isFinite))) assert.equal(l.latest.x, l.trainer.seen);
  assert.ok(l.history.every((p) => Number.isFinite(p.testLoss) && Number.isFinite(p.trainLoss)));
});

test('files with impossible contents are refused or put right', () => {
  const net = new Network({ sizes: [2, 4, 2], activation: 'tanh', seed: 1 });
  const packed = (seen = 5) => packNet(net, { data: 'xor', settings: {}, seen });
  for (const seen of [-12345.5, 1.5, -1, 1e300, '7']) assert.equal(openNet(JSON.stringify(packed(seen))).seen, 0);
  assert.equal(openNet(JSON.stringify(packed(5))).seen, 5);
  const huge = net.copy(); huge.weights[1][0] = 1e308;
  assert.throws(() => openNet(JSON.stringify(packNet(huge, { data: 'xor', settings: {}, seen: 0 }))), /damaged/);
  const start = performance.now();
  const empty = { ...packed(), sizes: [2, ...Array(10).fill(2000), 2], weights: Array(11).fill(''), biases: Array(11).fill('') };
  assert.throws(() => openNet(JSON.stringify(empty)), /damaged/);
  assert.ok(performance.now() - start < 200, 'nothing large is built first');
});

test('the gradient check tells how steep the slopes were, so that zero against zero shows', () => {
  const net = new Network({ sizes: [784, 30, 10], activation: 'relu', seed: 2 }), { train } = fewDigits;
  const i = check.unsure(net, train, 0);
  const fine = check.checkGradients(net, train.inputs.subarray(i * 784, (i + 1) * 784), train.labels[i], { limit: 300 });
  assert.ok(fine.steepest > 0.01 && fine.worst < 1e-6);
  // A backpropagation that always says zero must be found out, even on a few hundred of many weights.
  const lazy = net.copy();
  lazy.backward = function (label) { const loss = Network.prototype.backward.call(this, label); this.clearGradients(); return loss; };
  const bad = check.checkGradients(lazy, train.inputs.subarray(i * 784, (i + 1) * 784), train.labels[i], { limit: 300 });
  assert.ok(bad.worst > 0.01, `${bad.worst}`);
  // Of a net that is certain, the example it is least certain of is taken.
  const pick = check.unsure(net, train, 100), loss = (k) => { net.forward(train.inputs.subarray(k * 784, (k + 1) * 784)); return -Math.log(net.activations.at(-1)[train.labels[k]]); };
  for (let k = 100; k < 200; k++) assert.ok(loss(k) <= loss(pick));
});

test('an untrained net has something to imagine too', () => {
  for (const activation of ['relu', 'leaky', 'tanh']) {
    const { input } = imagine(new Network({ sizes: [784, 48, 24, 10], activation, seed: 1 }), 3);
    assert.ok(input.some((v) => v > 0.1), activation);
  }
});

test('an endless drawing does not break the reading', () => {
  const stroke = Array.from({ length: 200000 }, (_, i) => ({ x: 0.5 + 0.3 * Math.cos(i / 9000), y: 0.5 + 0.3 * Math.sin(i / 9000) }));
  assert.equal(digitFromStrokes([stroke]).length, 784);
});
