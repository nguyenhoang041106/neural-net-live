import test from 'node:test';
import assert from 'node:assert/strict';
import { Lab } from '../src/app/lab.js';
import { DATA, PRESETS, cleanSettings, LIMITS, suitableRate } from '../src/app/setup.js';
import { fewDigits, digits } from './helpers-digits.js';
import { packNet, openNet } from '../src/net/file.js';
import { evaluate } from '../src/net/trainer.js';

let time = 0;
const lab = (data = 'xor', set = fewDigits) => { const l = new Lab({ digits: set, clock: () => (time += 1), seed: 1 }); l.load(data); return l; };
const run = (l, frames, dt = 1000 / 60) => { for (let i = 0; i < frames; i++) l.frame(dt); };
const weights = (l) => l.network.weights.map((w) => [...w]);

test('a fresh lab has the usual net, stands still and has measured it once', () => {
  const l = lab('digits');
  assert.deepEqual(l.network.sizes, [784, 48, 24, 10]);
  assert.equal(l.running, false);
  assert.equal(l.history.length, 1);
  assert.equal(l.history[0].x, 0);
  const before = weights(l);
  run(l, 30);
  assert.deepEqual(weights(l), before);
});

test('running trains, measures and keeps the course', () => {
  const l = lab('xor');
  l.running = true;
  run(l, 1200);
  assert.ok(l.latest.testAccuracy > 0.95, `${l.latest.testAccuracy}`);
  assert.ok(l.latest.testLoss < l.history[0].testLoss / 2);
  assert.equal(l.trainer.seen, 1200 * 10); // 60 steps a second
  for (let i = 1; i < l.history.length; i++) assert.ok(l.history[i].x > l.history[i - 1].x);
});

test('the course never gets longer than it can be drawn, and keeps its beginning and end', () => {
  const l = lab('xor');
  l.running = true; l.speed = 'fast';
  run(l, 6000);
  assert.ok(l.history.length <= 400);
  assert.ok(l.history.length > 100);
  assert.equal(l.history[0].x, 0);
  assert.equal(l.history.at(-1), l.latest);
});

test('after a pause the numbers are those of the net as it stands', () => {
  const l = lab('digits');
  l.running = true;
  run(l, 25);
  l.pause();
  const { loss, accuracy } = evaluate(l.network, l.data.test);
  assert.equal(l.latest.testLoss, loss);
  assert.equal(l.latest.testAccuracy, accuracy);
  assert.equal(l.latest.x, l.trainer.seen);
});

test('slow motion: forward, compare, back, change; the weights move only in the last stage', () => {
  const l = lab('digits');
  l.running = true; l.speed = 'slow';
  const before = weights(l), names = [];
  for (let i = 0; i < 1000 && l.trainer.steps === 0; i++) {
    l.frame(50);
    const name = l.stage?.name;
    if (name && names.at(-1) !== name) names.push(name);
    if (l.trainer.steps === 0) { assert.deepEqual(weights(l), before); assert.ok(l.stage.at >= 0 && l.stage.at <= 1); }
  }
  assert.deepEqual(names, ['forward', 'compare', 'back', 'change']);
  assert.notDeepEqual(weights(l), before);
});

test('slow motion shows the very example, its answer and its errors', () => {
  const l = lab('digits');
  l.oneStep();
  l.frame(50);
  const s = l.signals();
  assert.equal(s.kind, 'training');
  assert.equal(s.label, l.data.train.labels[s.index]);
  assert.equal(s.index, l.trainer.used.at(-1));
  const top = s.errors.at(-1), out = s.activations.at(-1);
  top.forEach((e, j) => assert.ok(Math.abs(e - (out[j] - (j === s.label))) < 1e-12));
});

test('one step stops by itself after exactly one step', () => {
  const l = lab('xor');
  l.oneStep();
  assert.equal(l.running, true);
  run(l, 2000);
  assert.equal(l.running, false);
  assert.equal(l.trainer.steps, 1);
  assert.equal(l.stage, null);
  assert.equal(l.latest.x, 10);
});

test('leaving slow motion halfway completes the step', () => {
  const l = lab('xor');
  l.running = true; l.speed = 'slow';
  l.frame(100);
  assert.equal(l.trainer.steps, 0);
  l.speed = 'normal';
  l.frame(0.001);
  assert.equal(l.stage, null);
  assert.equal(l.trainer.steps, 1);
});

test('a new shape or activation starts a new net, the rest changes while it learns', () => {
  const l = lab('xor');
  l.running = true; run(l, 20);
  const net = l.network;
  l.change({ rate: 0.1 }); l.change({ batch: 5 }); l.change({ decay: 0.001 });
  assert.equal(l.network, net);
  assert.deepEqual([l.trainer.rate, l.trainer.batch, l.trainer.decay], [0.1, 5, 0.001]);
  l.change({ optimiser: 'sgd' });
  assert.equal(l.network, net);
  assert.equal(l.trainer.optimiser.kind, 'sgd');
  assert.equal(l.settings.rate, suitableRate('xor', 'sgd'));
  assert.equal(l.running, true);
  l.change({ hidden: [3, 3] });
  assert.notEqual(l.network, net);
  assert.deepEqual(l.network.sizes, [2, 3, 3, 2]);
  assert.equal(l.trainer.seen, 0);
  assert.equal(l.running, true); // it goes on learning
});

test('start over gives other weights and stops nothing else', () => {
  const l = lab('xor'), before = weights(l);
  l.restart();
  assert.notDeepEqual(weights(l), before);
  assert.equal(l.history.length, 1);
});

test('numbers that blow up stop the run and say so; start over helps', () => {
  const l = lab('spirals');
  l.change({ optimiser: 'sgd' }); l.change({ rate: 3 }); l.change({ hidden: [64, 64, 64, 64] });
  l.trainer.rate = 1e7;
  l.running = true; run(l, 600);
  assert.equal(l.broken, true);
  assert.equal(l.running, false);
  l.restart();
  assert.equal(l.broken, false);
});

test('while nothing is chosen, unseen examples take turns; a choice stays', () => {
  const l = lab('digits');
  l.running = true;
  const seen = new Set();
  for (let i = 0; i < 300; i++) { l.frame(1000 / 60); seen.add(l.signals().index); }
  assert.ok(seen.size > 3 && seen.size < 12, `${seen.size}`);
  assert.equal(l.signals().kind, 'test');
  const drawing = new Float32Array(784).fill(0.5);
  l.look({ kind: 'drawing', input: drawing });
  run(l, 200);
  assert.equal(l.signals().kind, 'drawing');
  assert.equal(l.signals().label, null);
  assert.equal(l.signals().activations[0][3], 0.5);
  l.look({ kind: 'test', index: 7 });
  run(l, 200);
  assert.equal(l.signals().index, 7);
  l.look(null);
  run(l, 100);
  assert.notEqual(l.signals().index, 7);
});

test('another kind of data brings its own usual settings and forgets the chosen example', () => {
  const l = lab('digits');
  l.look({ kind: 'drawing', input: new Float32Array(784) });
  l.load('spirals');
  assert.equal(l.signals().activations[0].length, 2);
  assert.deepEqual(l.settings.hidden, DATA.spirals.usual.hidden);
});

test('a net goes to a file and back with its data, settings and progress', () => {
  const a = lab('digits');
  a.running = true; run(a, 10); a.pause();
  const text = JSON.stringify(a.pack());
  const b = lab('xor');
  b.open(openNet(text));
  assert.equal(b.name, 'digits');
  assert.deepEqual(weights(b), weights(a));
  assert.equal(b.trainer.seen, a.trainer.seen);
  assert.equal(b.latest.testLoss, a.latest.testLoss);
  assert.deepEqual(b.settings, a.settings);
  assert.equal(b.running, false);
});

test('a file that does not suit the page is refused and changes nothing', () => {
  const l = lab('xor'), net = l.network;
  const file = (change) => ({ ...openNet(JSON.stringify(packNet(l.network, { data: 'xor', settings: l.settings, seen: 0 }))), ...change });
  for (const change of [{ data: 'cats' }, { data: 'digits' }, { data: '__proto__' }, { data: 'arms' }]) {
    assert.throws(() => l.open(file(change)), /This file/);
    assert.equal(l.network, net);
    assert.equal(l.name, 'xor');
  }
  l.open(file({ settings: { rate: 'x', batch: -4, optimiser: 'toString', wiggle: 3 } }));
  assert.deepEqual(l.settings, { ...DATA.xor.usual, hidden: [4] }); // nonsense falls back to the usual
});

test('settings are kept within the limits', () => {
  const u = DATA.digits.usual;
  assert.deepEqual(cleanSettings('digits', { hidden: Array(9).fill(500) }).hidden, Array(LIMITS.layers).fill(LIMITS.neurons));
  assert.deepEqual(cleanSettings('digits', { hidden: [0, 2.6] }).hidden, [1, 3]);
  assert.deepEqual(cleanSettings('digits', { hidden: 'no' }), u);
  assert.deepEqual(cleanSettings('digits', null), u);
});

test('every preset is within what the page can show, and the first is the usual one', () => {
  for (const [name, presets] of Object.entries(PRESETS)) {
    presets.forEach((p) => assert.deepEqual(cleanSettings(name, p.settings), p.settings, `${name}: ${p.name}`));
    assert.deepEqual(presets[0].settings, DATA[name].usual);
  }
});

test('digits wiggle on the way in only if wanted', () => {
  const l = lab('digits');
  const same = () => { l.trainer.findSlopes(); const i = l.trainer.used.at(-1) * 784; return l.network.activations[0].every((v, k) => v === l.data.train.inputs[i + k]); };
  assert.equal(same(), false);
  l.change({ wiggle: false });
  assert.equal(same(), true);
});

test('a frame that comes late does not make up for hours', () => {
  const l = lab('xor');
  l.running = true;
  l.frame(3600e3);
  assert.ok(l.trainer.steps < 20);
});

test('the whole digit set trains through the lab', () => {
  const l = new Lab({ digits, clock: () => performance.now(), seed: 2 });
  l.load('digits'); l.running = true; l.speed = 'fast';
  while (l.trainer.round < 2) l.frame(1000 / 60);
  l.pause();
  assert.ok(l.latest.testAccuracy > 0.88, `${l.latest.testAccuracy}`);
});
