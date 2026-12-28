import fs from 'node:fs';
import { unpackDigits } from '../src/data/digits.js';

export const digitsText = fs.readFileSync(new URL('../data/digits.txt', import.meta.url), 'utf8');
export const digits = unpackDigits(digitsText);

/** A few digits, for tests in which reading well is not the point. */
export const fewDigits = { train: part(digits.train, 640), test: part(digits.test, 200) };
function part(d, count) {
  return { ...d, count, inputs: d.inputs.subarray(0, count * d.size), labels: d.labels.subarray(0, count) };
}

/** Packs digits as tools/make-digits.py does, for a page with fewer of them. */
function pack(d, count) {
  const halves = [];
  for (let i = 0, end = count * d.size; i < end;) {
    const digitEnd = (Math.floor(i / d.size) + 1) * d.size;
    if (d.inputs[i]) { halves.push(Math.round(d.inputs[i++] * 15)); continue; }
    let n = 0;
    while (i < digitEnd && !d.inputs[i] && n < 255) { n++; i++; }
    halves.push(0, n >> 4, n & 15);
  }
  const base64 = (list) => Buffer.from(Array.from({ length: Math.ceil(list.length / 2) }, (_, i) => (list[2 * i] << 4) | (list[2 * i + 1] ?? 0))).toString('base64');
  return [count, base64([...d.labels.subarray(0, count)]), base64(halves)];
}
export const fewDigitsText = [...pack(digits.train, 2000), ...pack(digits.test, 200)].join('\n');
