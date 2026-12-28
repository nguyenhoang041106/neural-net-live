import test from 'node:test';
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import { unpackDigits } from '../src/data/digits.js';
import { Network } from '../src/net/network.js';
import { Trainer, evaluate } from '../src/net/trainer.js';
import { DIGITS } from '../src/data/digits.js';
import { wiggle, WIGGLE } from '../src/data/wiggle.js';

const text = fs.readFileSync(new URL('../data/digits.txt', import.meta.url), 'utf8');
const digits = unpackDigits(text);
const sha = (bytes) => crypto.createHash('sha256').update(bytes).digest('hex');

test('the packed digits are exactly those of the MNIST files, in 16 levels of grey', () => {
  // The fingerprints were made from the MNIST files by numpy, without the packing.
  const wanted = JSON.parse(fs.readFileSync(new URL('./digits-fingerprint.json', import.meta.url)));
  for (const part of ['train', 'test']) {
    const d = digits[part];
    assert.equal(d.count, wanted[part].count);
    assert.equal(d.size, 784);
    assert.equal(d.classes, 10);
    assert.equal(sha(d.labels), wanted[part].labels);
    assert.equal(sha(Uint8Array.from(d.inputs, (v) => Math.round(v * 15))), wanted[part].sha256);
  }
});

test('damaged digits are refused', () => {
  const lines = text.split('\n');
  assert.throws(() => unpackDigits(''), /digits/);
  assert.throws(() => unpackDigits([...lines.slice(0, 5), lines[5].slice(0, 1000)].join('\n')), /digits/);
});

test('the usual net learns to read digits it has never seen, better from round to round', () => {
  const u = DIGITS.usual;
  const network = new Network({ sizes: [784, ...u.hidden, 10], activation: u.activation, seed: 1 });
  const trainer = new Trainer({ network, data: digits.train, seed: 1, ...u, change: (x, r) => wiggle(x, WIGGLE.pick(r)) });
  const after = (rounds) => { while (trainer.round < rounds) trainer.step(); return evaluate(network, digits.test).accuracy; };
  const [start, first, eighth] = [after(0), after(1), after(8)];
  assert.ok(start < 0.3, `${start}`);
  assert.ok(first > 0.85, `${first}`);
  assert.ok(eighth > 0.935, `${eighth}`);
});
