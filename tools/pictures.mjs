// Draws the pictures in docs/ with the page's own code, but without a browser.
// node tools/pictures.mjs

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { createCanvas } from '@napi-rs/canvas';
import { openPage } from '../tests/helpers-page.js';
import { HAND } from '../tests/helpers-strokes.js';

const docs = path.join(path.dirname(fileURLToPath(import.meta.url)), '../docs');
const learn = (page, until) => {
  page.speed('fast'); page.press('start');
  while (until(page)) page.tick();
  page.press('start');
};
function save(name, page, ids) {
  const parts = ids.map((id) => page.picture(id)), gap = 32;
  const out = createCanvas(parts.reduce((w, p) => w + p.width + gap, gap), Math.max(...parts.map((p) => p.height)) + 2 * gap);
  const ctx = out.getContext('2d');
  ctx.fillStyle = '#191919'; ctx.fillRect(0, 0, out.width, out.height);
  let x = gap;
  for (const p of parts) { ctx.drawImage(p, x, (out.height - p.height) / 2); x += p.width + gap; }
  fs.writeFileSync(path.join(docs, name), out.toBuffer('image/png'));
}

const page = openPage({ full: true, sharp: 2, sizes: { view: [760, 480] } });
learn(page, (p) => parseFloat(p.text('rounds')) < 5);
page.draw(HAND[3]);
page.press('faces');
save('digits.png', page, ['view', 'pad']);
page.press('faces');
page.press('step');
while (!page.text('caption').startsWith('3.')) page.tick();
page.run(1);
save('backpropagation.png', page, ['view']);
page.data('spirals');
learn(page, (p) => parseFloat(p.text('right')) < 99.9);
save('spirals.png', page, ['view', 'pad']);
