import assert from 'node:assert/strict';
import test from 'node:test';
import { PRESETS } from '../src/app/setup.js';
import { openPage } from './helpers-page.js';

const learn = (page, frames) => { page.speed('fast'); page.press('start'); for (let i = 0; i < frames; i++) page.tick(); page.press('start'); };
const layer = (p, key) => p.press(p.all('#layers button').find((b) => b.dataset.key === key));
const options = (p) => [...p.$('preset').options].map((o) => o.textContent);

test('every preset of every kind of data can be chosen and runs', () => {
  const p = openPage();
  for (const [data, presets] of Object.entries(PRESETS)) {
    p.data(data);
    for (const preset of presets) {
      p.preset(preset.name);
      assert.equal(p.$('preset').selectedOptions[0].textContent, preset.name, `${data}: ${preset.name}`);
      assert.equal(p.text('preset-note'), preset.note);
      learn(p, 2);
    }
  }
  assert.deepEqual(p.errors, []);
});

test('layers can be added, changed and removed', () => {
  const p = openPage();
  p.data('xor');
  assert.match(p.text('size'), /^2 → 4 → 2: 16 weights and 6 biases/);
  layer(p, 'more 0');
  assert.match(p.text('size'), /^2 → 5 → 2/);
  assert.equal(p.text('preset-note'), 'Your own mixture.');
  assert.ok(options(p).includes('Your own'));
  layer(p, 'less 0');
  assert.ok(!options(p).includes('Your own'));
  for (let i = 0; i < 4; i++) p.press('add-layer');
  assert.match(p.text('size'), /^2 → 4 → 4 → 4 → 4 → 4 → 2/);
  assert.equal(p.$('add-layer').disabled, true);
  layer(p, 'remove 4');
  assert.equal(p.$('add-layer').disabled, false);
  for (let i = 0; i < 4; i++) layer(p, 'remove 0');
  assert.match(p.text('size'), /^2 → 2: 4 weights and 2 biases/);
  assert.equal(p.text('preset-note'), PRESETS.xor[1].note);
  learn(p, 5);
  p.key('view', 'ArrowRight'); p.key('view', 'ArrowRight');
  assert.match(p.text('neuron-title'), /^Output/);
  p.press('add-layer');
  assert.match(p.text('size'), /^2 → 8 → 2/);
  for (let i = 0; i < 30; i++) if (!p.all('#layers button')[1].disabled) layer(p, 'more 0');
  assert.match(p.text('size'), /^2 → 128 → 2/);
  for (let i = 0; i < 30; i++) if (!p.all('#layers button')[0].disabled) layer(p, 'less 0');
  assert.match(p.text('size'), /^2 → 1 → 2/);
  learn(p, 3);
  assert.deepEqual(p.errors, []);
});

test('the focus stays on + when a layer grows', () => {
  const p = openPage();
  const plus = p.all('#layers button').find((b) => b.dataset.key === 'more 1');
  plus.focus(); p.press(plus);
  assert.equal(p.window.document.activeElement.dataset.key, 'more 1');
  const cross = p.all('#layers button').find((b) => b.dataset.key === 'remove 1');
  cross.focus(); p.press(cross);
  assert.equal(p.window.document.activeElement.id, 'add-layer');
});

test('the method brings a suitable step with it, and learning goes on', () => {
  const p = openPage();
  learn(p, 10);
  const seen = p.text('seen');
  p.set('optimiser', 'sgd');
  assert.equal(p.$('rate').value, '0.1');
  assert.equal(p.text('seen'), seen);
  p.set('rate', '0.5'); p.set('batch', '10'); p.set('decay', '0.001'); p.press('wiggle');
  assert.equal(p.text('seen'), seen);
  assert.equal(p.$('wiggle').checked, false);
  p.set('activation', 'tanh');
  assert.equal(p.text('seen'), '0');
});

test('steps far too large: the page says what happened and how to go on', () => {
  const p = openPage();
  p.preset('No hidden layer');
  p.set('optimiser', 'sgd'); p.set('rate', '3'); p.set('decay', '0.01'); p.set('batch', '1');
  p.data('xor');
  p.set('activation', 'relu'); p.set('optimiser', 'momentum'); p.set('rate', '3'); p.set('batch', '1');
  p.speed('fast'); p.press('start');
  for (let i = 0; i < 200 && !p.message(); i++) p.tick();
  assert.match(p.message(), /run away.*smaller size of step, then start over/);
  assert.equal(p.$('start').disabled, true);
  assert.equal(p.$('restart').disabled, false);
  assert.doesNotMatch(p.window.document.querySelector('main').textContent, /NaN|Infinity|undefined/);
  p.set('rate', '0.01');
  p.press('restart');
  assert.equal(p.message(), '');
  assert.equal(p.$('start').disabled, false);
  learn(p, 5);
  assert.equal(p.message(), '');
  assert.deepEqual(p.errors, []);
});

test('a saved net comes back exactly as it was', async () => {
  const p = openPage();
  learn(p, 20);
  const was = [p.text('right'), p.text('loss'), p.text('seen'), p.text('size')];
  p.press('save');
  assert.equal(p.downloads[0].name, 'neural-net-digits.json');
  const text = await p.handed();
  const q = openPage({ dice: 0.8 });
  q.data('spirals');
  await q.open(text);
  assert.equal(q.message(), '');
  assert.deepEqual([q.text('right'), q.text('loss'), q.text('seen'), q.text('size')], was);
  assert.equal(q.all('#data [aria-pressed="true"]')[0].dataset.data, 'digits');
  learn(q, 5);
  assert.deepEqual(q.errors, []);
});

test('other files are turned down in a sentence, and the net stays', async () => {
  const p = openPage();
  learn(p, 5);
  const seen = p.text('seen');
  for (const text of ['', 'hello', '{}', 'null', '[]', '{"format":"neural-net","version":2}', '{"format":"neural-net","version":1,"sizes":[784,10]}']) {
    await p.open(text);
    assert.match(p.message(), /^This file /);
    assert.equal(p.text('seen'), seen);
  }
  p.press('restart');
  assert.equal(p.message(), '');
  assert.deepEqual(p.errors, []);
});

test('the check of the backpropagation finds next to no difference, and changes nothing', () => {
  const p = openPage();
  learn(p, 10);
  const was = [p.text('loss'), p.text('answer')];
  p.press('check');
  const [, count, worst, steep] = p.text('checked').match(/^Nudged (\d+) weights .* was (.*?)\. The slopes themselves go up to (.*)\.$/);
  assert.ok(count > 200 && count <= 300);
  assert.ok(worst === 'less than a millionth' || Number(worst.replace('−', '-')) < 1e-5, worst);
  assert.ok(Number(steep) > 0.01, steep);
  assert.deepEqual([p.text('loss'), p.text('answer')], was);
});

test('mistakes, mix-ups and what the net imagines', () => {
  const p = openPage();
  learn(p, 20);
  p.run(0.1);
  const wrong = Number(p.text('insight-note').match(/^Wrong on (\d+) of 200/)[1]);
  assert.equal(`${((200 - wrong) / 2).toFixed(1)}%`, p.text('right'));
  const first = p.all('#insight-body button')[0], [, label, guess] = first.textContent.match(/(\d) read as (\d)/);
  p.press(first); p.tick(200);
  assert.match(p.text('answer'), new RegExp(`says ${guess}, .*Wrong, it is ${label}`));
  p.tab('mixed');
  const cells = p.all('#matrix td').map((c) => Number(c.textContent));
  assert.equal(cells.length, 100);
  assert.equal(cells.reduce((a, b) => a + b, 0), 200);
  assert.equal(cells.filter((_, i) => i % 11 === 0).reduce((a, b) => a + b, 0), 200 - wrong);
  p.tab('imagined');
  assert.equal(p.all('#insight-body figure').length, 10);
  assert.ok(p.all('#insight-body figure').every((f) => parseInt(f.textContent.split(', ')[1], 10) > 90), p.text('insight-body'));
});

test('the thumbnails that excite a neuron can be sent through', () => {
  const p = openPage();
  learn(p, 10);
  p.key('view', 'ArrowRight'); p.key('view', 'ArrowRight');
  const thumbs = p.all('#neuron-body .thumbs button');
  assert.ok(thumbs.length > 0);
  p.press(thumbs[0]);
  p.run(0.5);
  assert.match(p.text('look-note'), /never trained on/);
  assert.ok(p.all('#neuron-body .thumbs button')[0].isConnected);
});
