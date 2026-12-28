import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';
import { buildPage } from '../tools/build.mjs';
import { openPage } from './helpers-page.js';
import { digits } from './helpers-digits.js';

const learn = (page, frames) => { page.speed('fast'); page.press('start'); for (let i = 0; i < frames; i++) page.tick(); page.press('start'); };
/** The colour of the middle of a circle of 3 dots around a place. */
const dot = (picture, x, y) => [...picture.getContext('2d').getImageData(Math.round(x), Math.round(y), 1, 1).data].slice(0, 3);

test('the built page is the one in the folder', () => {
  assert.ok(fs.readFileSync(new URL('../neural-net.html', import.meta.url), 'utf8') === buildPage(), 'run npm run build');
});

test('the page needs nothing but itself', () => {
  const page = buildPage(), withoutDigits = page.replace(/<script type="text\/plain"[\s\S]*?<\/script>/, '');
  assert.doesNotMatch(withoutDigits, /(src|href)\s*=\s*["'](?!#)/i);
  assert.doesNotMatch(withoutDigits, /https?:|@import|\burl\(/i);
  assert.match(page, /default-src 'none'/);
});

test('the full page opens with all digits and an untrained net', () => {
  const p = openPage({ full: true });
  assert.deepEqual(p.errors, []);
  assert.equal(p.text('size'), '784 → 48 → 24 → 10: 39,024 weights and 82 biases to learn.');
  const right = parseFloat(p.text('right'));
  assert.ok(right > 2 && right < 25, `${right}%`);
  assert.equal(p.text('seen'), '0');
  assert.equal(p.text('start'), 'Start learning');
  assert.match(p.text('caption'), /knows nothing yet/);
  learn(p, 30);
  assert.ok(parseFloat(p.text('right')) > 60);
  assert.deepEqual(p.errors, []);
  assert.deepEqual(p.loads, []);
});

test('start, pause and start over', () => {
  const p = openPage();
  p.speed('normal'); p.press('start');
  assert.equal(p.text('start'), 'Pause');
  p.run(2);
  const seen = p.text('seen');
  assert.equal(seen, '3,824'); // 120 steps of 32, but the last of the first round had only 16 left
  p.press('start');
  assert.equal(p.text('start'), 'Go on learning');
  p.run(1);
  assert.equal(p.text('seen'), seen);
  assert.ok(parseFloat(p.text('right')) > 60, p.text('right'));
  p.press('restart');
  assert.equal(p.text('seen'), '0');
  assert.ok(parseFloat(p.text('right')) < 35);
});

test('one step shows forward, compare, back and change, then rests', () => {
  const p = openPage();
  p.press('step');
  const seen = [];
  for (let i = 0; i < 400; i++) {
    const c = p.text('caption').slice(0, 9);
    if (/^\d\./.test(c) && seen.at(-1) !== c) seen.push(c);
    p.tick(20);
  }
  assert.deepEqual(seen.map((c) => c.replace(/\..*/, '')), ['1', '2', '3', '4']);
  assert.equal(p.text('seen'), '32');
  assert.match(p.text('caption'), /Bright neurons/);
});

test('the chances on the page are those of the net and add up', () => {
  const p = openPage();
  learn(p, 20);
  const sum = p.chances().reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 100) <= 5, String(sum));
  const first = p.all('#chances .first');
  assert.equal(first.length, 1);
  assert.match(p.text('answer'), new RegExp(`^The net says ${first[0].firstElementChild.textContent}, ${Math.max(...p.chances())}% sure`));
  assert.equal(p.all('#chances .tick').filter((t) => t.textContent).length, 1);
});

test('while the signal is on its way the answer is not given away', () => {
  const p = openPage();
  p.press('step'); p.tick(100);
  assert.match(p.text('answer'), /on its way/);
  assert.ok(p.all('#chances .share').every((e) => e.textContent === ''));
});

test('every set of points can be chosen, and the net fits it', () => {
  const p = openPage();
  for (const [key, classes] of [['xor', 2], ['circles', 2], ['moons', 2], ['spirals', 2], ['arms', 3], ['digits', 10]]) {
    p.data(key);
    assert.equal(p.all('#chances li').length, classes, key);
    assert.equal(p.shown('insight'), key === 'digits', key);
    assert.equal(p.shown('clear'), key === 'digits', key);
    assert.equal(p.all('#data [aria-pressed="true"]').length, 1);
    p.tick(200);
  }
  assert.deepEqual(p.errors, []);
});

test('the map of the square shows both colours where the points are, once learned', () => {
  const p = openPage();
  p.data('xor');
  learn(p, 80);
  assert.ok(parseFloat(p.text('right')) >= 95, p.text('right'));
  const picture = p.picture('pad');
  // The middles of the four quarters: the 1st and 3rd have one colour, the others the second.
  const [a, b, c, d] = [[210, 70], [70, 210], [70, 70], [210, 210]].map(([x, y]) => dot(picture, x, y));
  const violet = ([r, , b2]) => b2 > r, yellow = ([r, , b2]) => r > b2 + 30;
  assert.ok(violet(a) && violet(b), `${a} ${b}`);
  assert.ok(yellow(c) && yellow(d), `${c} ${d}`);
});

test('pressing a place in the square sends it through the net', () => {
  const p = openPage();
  p.data('xor');
  learn(p, 80);
  p.pointer('pad', 'pointerdown', 210, 70); p.pointer('pad', 'pointerup', 210, 70); p.tick(200);
  assert.match(p.text('answer'), /says violet/);
  p.pointer('pad', 'pointerdown', 70, 70); p.pointer('pad', 'pointermove', 60, 60); p.pointer('pad', 'pointerup', 60, 60); p.tick(200);
  assert.match(p.text('answer'), /says yellow/);
  p.key('view', 'ArrowLeft'); p.key('view', 'ArrowDown');
  assert.match(p.text('neuron-body'), /now 0\.657/); // (1 - 60 / 140) * 1.15
});

test('a neuron can be chosen with the mouse and with the keys', () => {
  const p = openPage();
  learn(p, 10);
  p.key('view', 'ArrowRight');
  assert.equal(p.text('neuron-title'), 'Layer 1, neuron 1');
  assert.equal(p.all('#neuron-body canvas.face').length, 1);
  p.key('view', 'ArrowDown');
  assert.equal(p.text('neuron-title'), 'Layer 1, neuron 2');
  p.key('view', 'ArrowRight'); p.key('view', 'ArrowRight'); p.key('view', 'ArrowRight');
  assert.match(p.text('neuron-title'), /^Output/);
  p.key('view', 'ArrowUp');
  assert.match(p.text('neuron-title'), /^Output “(0|9)”/);
  p.key('view', 'Escape');
  assert.equal(p.text('neuron-title'), 'Inside a neuron');
});

test('the numbers of a neuron add up', () => {
  const p = openPage();
  p.data('circles');
  learn(p, 10);
  p.key('view', 'ArrowRight'); p.key('view', 'ArrowRight');
  const value = (i) => parseFloat(p.all('#neuron-body dd')[i].textContent.replace('−', '-'));
  assert.ok(Math.abs(value(0) + value(1) - value(2)) < 0.02);
  assert.ok(Math.abs(Math.tanh(value(2)) - value(3)) < 0.01);
  const products = p.all('#neuron-body tbody tr').map((r) => parseFloat(r.lastElementChild.textContent.replace('−', '-')));
  assert.equal(products.length, 2);
  assert.ok(Math.abs(products[0] + products[1] - value(0)) < 0.02);
});

test('a change of data or shape forgets the chosen neuron', () => {
  const p = openPage();
  p.key('view', 'ArrowRight');
  for (let i = 0; i < 40; i++) p.key('view', 'ArrowDown');
  p.data('xor');
  p.run(0.3);
  assert.equal(p.text('neuron-title'), 'Inside a neuron');
  assert.deepEqual(p.errors, []);
});

test('the table repeats what the charts show', () => {
  const p = openPage();
  learn(p, 30);
  p.$('numbers').open = true;
  p.tick();
  const rows = p.all('#rows tr').map((r) => [...r.children].map((c) => c.textContent));
  assert.ok(rows.length > 3 && rows.length <= 12);
  assert.equal(rows[0][0], '0');
  assert.equal(rows.at(-1)[2], p.text('right'));
  assert.equal(rows.at(-1)[4], p.text('loss'));
  assert.equal(p.text('accuracy-test'), p.text('right'));
});

test('pointing at a chart shows the numbers of that moment on both', () => {
  const p = openPage();
  learn(p, 30);
  const now = p.text('accuracy-train');
  p.pointer('accuracy', 'pointermove', 38, 60); p.tick();
  assert.equal(p.text('where'), 'After 0 examples');
  assert.notEqual(p.text('accuracy-train'), now);
  assert.ok(parseFloat(p.text('loss-train')) > 1.5);
  p.pointer('accuracy', 'pointerleave', 0, 0); p.tick();
  assert.equal(p.text('accuracy-train'), now);
});

test('a page at rest stops drawing, and wakes up', () => {
  const p = openPage();
  p.run(4);
  const ctx = p.picture('view').getContext('2d');
  ctx.fillStyle = '#ff0000'; ctx.fillRect(0, 0, 5, 5);
  p.run(1);
  assert.deepEqual(dot(p.picture('view'), 2, 2), [255, 0, 0]);
  p.window.dispatchEvent(new p.window.Event('resize')); p.tick();
  assert.deepEqual(dot(p.picture('view'), 2, 2), [0, 0, 0]);
});

test('narrow and tiny canvases draw without errors', () => {
  const p = openPage({ sizes: { view: [300, 340], pad: [200, 200], accuracy: [260, 150], losses: [260, 150] } });
  p.key('view', 'ArrowRight');
  p.resize('view', 1, 1); p.resize('view', 0, 0); p.resize('pad', 0, 0); p.resize('accuracy', 0, 0);
  p.run(0.3);
  p.data('arms'); p.run(0.3);
  assert.deepEqual(p.errors, []);
});

test('there are no two labels on one another and every control has a name', () => {
  const p = openPage();
  const ids = p.all('[id]').map((e) => e.id);
  assert.equal(new Set(ids).size, ids.length);
  for (const e of p.all('button')) assert.ok(e.textContent.trim() || e.getAttribute('aria-label'), e.outerHTML);
  for (const e of p.all('select, input:not([hidden])')) assert.ok(e.closest('label')?.textContent.trim(), e.outerHTML);
  assert.equal(digits.train.count, 10000);
});
