import assert from 'node:assert/strict';
import test from 'node:test';
import { HAND, moved } from './helpers-strokes.js';
import { openPage } from './helpers-page.js';

test('a trained page reads digits drawn on the pad, while they are drawn', () => {
  const p = openPage({ full: true });
  p.speed('fast'); p.press('start');
  while (parseFloat(p.text('seen')) < 30) p.tick();
  p.press('start');
  let right = 0;
  for (const [digit, strokes] of Object.entries(HAND)) {
    p.press('clear');
    p.draw(moved(strokes, { zoom: 0.8, x: 0.1 }));
    if (p.text('answer').startsWith(`The net says ${digit},`)) right++;
  }
  assert.ok(right >= 8, `${right} of 10`);
  assert.equal(p.all('#chances .tick').filter((t) => t.textContent).length, 0); // nobody knows what was meant
  assert.deepEqual(p.errors, []);
});

test('clear brings the unseen digits back, and a new stroke starts a new drawing', () => {
  const p = openPage();
  p.draw(HAND[1]);
  assert.match(p.text('look-note'), /Your drawing/);
  p.press('clear');
  assert.match(p.text('look-note'), /never trained on/);
  p.draw(HAND[7]);
  assert.match(p.text('look-note'), /Your drawing/);
  p.press('next');
  assert.match(p.text('look-note'), /never trained on/);
});

test('a drawing in slow motion pauses it', () => {
  const p = openPage();
  p.speed('slow'); p.press('start'); p.run(1);
  assert.match(p.text('caption'), /^1\./);
  p.draw(HAND[0]);
  assert.match(p.text('look-note'), /Your drawing/);
  assert.equal(p.text('start'), 'Go on learning');
});

test('a drawing stays while the net learns', () => {
  const p = openPage();
  p.draw(HAND[0]);
  p.speed('normal'); p.press('start'); p.run(3);
  assert.match(p.text('look-note'), /Your drawing/);
});

test('a mere dot, a second finger and a stroke that leaves the pad do no harm', () => {
  const p = openPage();
  p.pointer('pad', 'pointerdown', 100, 100); p.pointer('pad', 'pointerup', 100, 100); p.tick(200);
  assert.match(p.text('look-note'), /Your drawing/);
  p.pointer('pad', 'pointerdown', 50, 50, { isPrimary: false, pointerId: 2 });
  p.pointer('pad', 'pointermove', 90, 90, { isPrimary: false, pointerId: 2 });
  p.pointer('pad', 'pointerdown', 50, 50); p.pointer('pad', 'pointermove', 9000, -9000); p.pointer('pad', 'pointercancel', 0, 0);
  p.pointer('pad', 'pointermove', 20, 20);
  p.tick(200);
  assert.deepEqual(p.errors, []);
});
