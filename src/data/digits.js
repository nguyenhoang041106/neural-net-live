/** Handwritten digits from MNIST. tools/make-digits.py says how they are packed. */
export const DIGITS = {
  name: 'Digits', classes: 10, size: 784, side: 28,
  usual: { hidden: [48, 24], activation: 'relu', optimiser: 'adam', rate: 0.002, batch: 32, decay: 0 },
};

export function unpackDigits(text) {
  const lines = text.trim().split('\n').map((l) => l.trim());
  if (lines.length !== 6) throw new Error('The digits in this page are damaged');
  const [train, test] = [lines.slice(0, 3), lines.slice(3)].map(([count, labels, dots]) => unpack(Number(count), bytes(labels), bytes(dots)));
  return { train, test };
}

function bytes(base64) {
  const raw = atob(base64), out = new Uint8Array(raw.length);
  for (let i = 0; i < raw.length; i++) out[i] = raw.charCodeAt(i);
  return out;
}

function unpack(count, packedLabels, packed) {
  const { size, classes } = DIGITS;
  const half = (from, i) => (i & 1 ? from[i >> 1] & 15 : from[i >> 1] >> 4);
  const labels = Uint8Array.from({ length: count }, (_, i) => half(packedLabels, i));
  const inputs = new Float32Array(count * size);
  let at = 0;
  for (let i = 0; i < inputs.length;) {
    if (at >= packed.length * 2) throw new Error('The digits in this page are damaged');
    const v = half(packed, at++);
    if (v) inputs[i++] = v / 15;
    else { i += half(packed, at) * 16 + half(packed, at + 1); at += 2; }
  }
  return { size, classes, count, inputs, labels };
}
