// Weak spots two fresh reviews found, on the page.
import test from 'node:test';
import assert from 'node:assert/strict';
import { openPage } from './helpers-page.js';
import { HAND } from './helpers-strokes.js';

const focused = (p) => p.window.document.activeElement;

test('Start learning during one step starts learning', () => {
  const p = openPage();
  p.press('step'); p.run(0.5);
  p.press('start');
  assert.equal(p.text('start'), 'Pause');
  p.run(1);
  assert.ok(parseInt(p.text('seen').replace(',', ''), 10) > 1000, p.text('seen'));
});

test('a page opened in the background shows itself when its turn comes', () => {
  const p = openPage({ first: 9000 });
  assert.notEqual(p.text('caption'), '');
  p.run(5); // asleep
  p.window.document.dispatchEvent(new p.window.Event('visibilitychange'));
  let drawn = 0;
  const box = p.$('view').getBoundingClientRect;
  p.$('view').getBoundingClientRect = function () { drawn++; return box.call(this); };
  p.tick();
  assert.ok(drawn > 0);
});

test('the preset Usual helps after steps far too large', () => {
  const p = openPage();
  p.preset('Steps far too large'); p.press('start'); p.speed('fast'); p.run(1);
  p.preset('Usual');
  assert.equal(parseFloat(p.text('rounds')) < 1, true, 'a new net');
  assert.equal(p.text('start'), 'Pause', 'the learning goes on');
});

test('at rest nothing is worked out again', () => {
  const p = openPage();
  p.data('xor'); p.key('view', 'ArrowRight'); p.key('view', 'ArrowRight'); p.run(2);
  const count = p.countDots();
  for (let i = 0; i < 100; i++) { p.pointer('view', 'pointermove', 5, i); p.tick(50); }
  assert.equal(count(), 0);
  p.press('step'); p.run(8);
  assert.ok(count() > 0, 'after a step it is');
});

test('the drawing of the net says what it is and which neuron is chosen', () => {
  const p = openPage();
  assert.ok(p.$('view').getAttribute('aria-label'));
  assert.equal(p.$('view').getAttribute('role'), 'application');
  assert.equal(p.$('neuron-title').getAttribute('aria-live'), 'polite');
  p.key('view', 'ArrowRight');
  assert.match(p.text('neuron-title'), /Layer 1/);
});

test('the keyboard focus is never lost at the limits of a layer', () => {
  const p = openPage();
  p.data('xor');
  const button = (key) => p.all('#layers button').find((b) => b.dataset.key === key);
  while (button('less 0') && !button('less 0').disabled) { button('less 0').focus(); p.press(button('less 0')); }
  assert.equal(focused(p).dataset.key, 'more 0');
  p.$('add-layer').focus();
  while (!p.$('add-layer').disabled) { assert.equal(focused(p).id, 'add-layer'); p.press('add-layer'); }
  assert.equal(focused(p).dataset.key, 'remove 4');
});

test('only a ReLU neuron is called dead', () => {
  for (const [activation, dead] of [['relu', true], ['leaky', false], ['tanh', false]]) {
    const p = openPage();
    p.set('activation', activation); p.set('rate', '0.1'); p.press('start'); p.speed('fast'); p.run(0.5); p.press('start');
    const said = [];
    p.key('view', 'ArrowRight');
    for (let i = 0; i < 48; i++) { said.push(p.text('neuron-body')); p.key('view', 'ArrowDown'); }
    assert.equal(said.some((t) => /dead/.test(t)), dead, activation);
    assert.ok(said.some((t) => (dead ? /dead/ : /never above zero/).test(t)), activation);
  }
});

test('messages come and go when they should', async () => {
  const p = openPage();
  await p.open('nonsense');
  assert.match(p.message(), /not a saved net/);
  p.press('start');
  assert.equal(p.message(), '', 'gone with the next action');
  p.data('xor'); p.set('activation', 'relu'); p.set('optimiser', 'momentum'); p.set('rate', '3'); p.set('batch', '1');
  p.press('start'); p.run(5);
  assert.match(p.message(), /run away/);
  assert.equal(p.$('save').disabled, true, 'a ruined net is not worth keeping');
  p.set('rate', '0.02');
  assert.match(p.message(), /run away/, 'still true');
  await p.open('nonsense');
  assert.match(p.message(), /not a saved net/, 'an answer to what was just done');
  p.press('restart');
  assert.equal(p.message(), '');
  assert.equal(p.$('save').disabled, false);
});

test('clearing in the middle of a stroke, and in slow motion', () => {
  const p = openPage();
  p.pointer('pad', 'pointerdown', 50, 50); p.pointer('pad', 'pointermove', 90, 90);
  for (const id of ['clear', 'next']) {
    p.press(id);
    p.pointer('pad', 'pointermove', 120, 120); p.tick();
    assert.deepEqual(p.errors, []);
    p.pointer('pad', 'pointerdown', 50, 50); p.pointer('pad', 'pointermove', 90, 90);
  }
  p.press('step'); p.run(1);
  p.press('clear');
  assert.doesNotMatch(p.text('caption'), /^\d\./);
});

test('many moves of the pen between two frames are worked out once', () => {
  const p = openPage();
  p.pointer('pad', 'pointerdown', 40, 40);
  const start = performance.now();
  for (let i = 0; i < 3000; i++) p.pointer('pad', 'pointermove', 140 + 100 * Math.cos(i / 40), 140 + 100 * Math.sin(i / 40));
  p.tick();
  assert.ok(performance.now() - start < 1500);
  assert.match(p.text('look-note'), /Your drawing/);
});

test('text can be read: at least 4.5 to 1', () => {
  const light = (rgb) => { const [r, g, b] = rgb.map((v) => { v /= 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; }); return 0.2126 * r + 0.7152 * g + 0.0722 * b; };
  const contrast = (a, b) => { const [x, y] = [light(a), light(b)].sort((m, n) => n - m); return (x + 0.05) / (y + 0.05); };
  const numbers = (s) => (s[0] === '#' ? [1, 3, 5].map((i) => parseInt(s.slice(i, i + 2), 16)) : s.match(/\d+/g).map(Number));
  const p = openPage();
  const css = p.window.document.querySelector('style').textContent;
  const ink = css.match(/button\.main \{[^}]*[^-]color: (#\w{6})/)[1];
  for (const [, back] of css.matchAll(/button\.main[^{]*\{ background: (#\w{6})/g)) assert.ok(contrast(numbers(ink), numbers(back)) >= 4.5, back);
  p.tab('mixed');
  p.speed('fast'); p.press('start'); p.run(0.05); p.press('start');
  const cells = p.all('#matrix td').filter((c) => c.style.color);
  assert.ok(cells.length > 10);
  for (const c of cells) assert.ok(contrast(numbers(c.style.color), numbers(c.style.background)) >= 4.5, `${c.style.color} on ${c.style.background}`);
});

test('the test of the backpropagation says when there was nothing to compare', () => {
  const p = openPage();
  p.press('check');
  assert.match(p.text('checked'), /slopes themselves go up to/);
});

test('drawings of digits still arrive', () => {
  const p = openPage();
  p.draw(HAND[7]);
  assert.match(p.text('look-note'), /Your drawing/);
  assert.match(p.text('answer'), /The net says \d/);
});
