import fs from 'node:fs';
import { unpackDigits } from '../src/data/digits.js';

export const digitsText = fs.readFileSync(new URL('../data/digits.txt', import.meta.url), 'utf8');
export const digits = unpackDigits(digitsText);

/** A few digits, for tests in which reading well is not the point. */
export const fewDigits = { train: part(digits.train, 640), test: part(digits.test, 200) };
function part(d, count) {
  return { ...d, count, inputs: d.inputs.subarray(0, count * d.size), labels: d.labels.subarray(0, count) };
}
