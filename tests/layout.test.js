import test from 'node:test';
import assert from 'node:assert/strict';
import { layOut, neuronAt, strongest } from '../src/view/layout.js';

const SIZES = [[784, 48, 24, 10], [784, 10], [784, 128, 128, 128, 128, 128, 10], [2, 4, 2], [2, 2], [2, 16, 16, 3], [784, 1, 10], [2, 128, 2]];
const ROOMS = [[720, 480], [330, 340], [1100, 560], [300, 300]];

for (const sizes of SIZES) for (const [width, height] of ROOMS) {
  test(`${sizes.join('-')} in ${width} x ${height}: every neuron has its own place inside`, () => {
    const layout = layOut({ sizes, width, height });
    assert.equal(layout.layers.length, sizes.length);
    const all = [];
    layout.layers.forEach((layer, l) => {
      if (layer.picture) { assert.equal(l, 0); assert.equal(sizes[0], 784); return; }
      assert.equal(layer.neurons.length, sizes[l]);
      layer.neurons.forEach((n) => all.push({ ...n, r: layer.radius, l }));
    });
    for (const n of all) {
      assert.ok(n.r >= 1.5, `radius ${n.r}`);
      assert.ok(n.x - n.r >= 0 && n.x + n.r <= width && n.y - n.r >= layout.top - 1 && n.y + n.r <= height, `${n.l}: ${n.x} ${n.y}`);
    }
    for (let i = 0; i < all.length; i++) for (let j = 0; j < i; j++) {
      const a = all[i], b = all[j];
      assert.ok(Math.hypot(a.x - b.x, a.y - b.y) >= a.r + b.r + 0.4, `layers ${a.l} ${b.l} overlap`);
    }
    for (let l = 1; l < sizes.length; l++) { // layers run from left to right, with room for the lines
      const right = layout.layers[l - 1].right, left = layout.layers[l].left;
      assert.ok(left - right >= 6, `gap ${left - right}`);
    }
    const p = layout.layers[0].picture;
    if (p) assert.ok(p.x >= 0 && p.side >= 40 && p.y >= 0 && p.y + p.side <= height);
    assert.ok(layout.layers.at(-1).right + layout.answers <= width);
  });
}

test('a neuron is found under the finger, also a little beside it', () => {
  const layout = layOut({ sizes: [784, 48, 24, 10], width: 720, height: 480 });
  const n = layout.layers[2].neurons[7];
  assert.deepEqual(neuronAt(layout, n.x + 1, n.y - 1), { layer: 2, neuron: 7 });
  const end = layout.layers[3].neurons[0];
  assert.deepEqual(neuronAt(layout, end.x, end.y - layout.layers[3].radius - 3), { layer: 3, neuron: 0 });
  assert.equal(neuronAt(layout, 1, 1), null);
  const p = layout.layers[0].picture;
  assert.equal(neuronAt(layout, p.x + 5, p.y + 5), null); // the dots of the picture cannot be chosen
});

test('strongest finds the places of the largest weights of either sign', () => {
  const w = Float64Array.from([0.1, -3, 0.5, 2, 0, -0.2]);
  assert.deepEqual([...strongest(w, 3)].sort(), [1, 2, 3]);
  assert.deepEqual([...strongest(w, 100)].sort(), [0, 1, 2, 3, 4, 5]);
  assert.equal(strongest(new Float64Array(500), 20).length <= 20, true); // all the same: still no more than asked
});
