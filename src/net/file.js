import { ACTIVATIONS } from './activations.js';
import { Network } from './network.js';

const FORMAT = 'neural-net', VERSION = 1, MOST_LAYERS = 12, MOST_NEURONS = 2000;
const LARGEST = 1e6; // no weight of a net that works comes near it

/** The net as plain data for a file, every number exact. */
export function packNet(network, { data, settings, seen }) {
  return {
    format: FORMAT, version: VERSION, data, settings, seen,
    sizes: network.sizes, activation: network.activation,
    weights: network.weights.map(toBase64), biases: network.biases.map(toBase64),
  };
}

/** Reads such a file. Whatever else it is given, it says so in a sentence. */
export function openNet(text) {
  let file;
  try { file = JSON.parse(text); } catch { throw new Error('This file is not a saved net.'); }
  if (file?.format !== FORMAT) throw new Error('This file is not a saved net.');
  if (file.version !== VERSION) throw new Error('This file comes from another version of the page.');
  const { sizes, activation, weights, biases } = file;
  const sound = Array.isArray(sizes) && sizes.length >= 2 && sizes.length <= MOST_LAYERS
    && sizes.every((n) => Number.isInteger(n) && n > 0 && n <= MOST_NEURONS) && sizes.at(-1) > 1
    && typeof activation === 'string' && Object.hasOwn(ACTIVATIONS, activation)
    && [weights, biases].every((list) => Array.isArray(list) && list.length === sizes.length - 1);
  if (!sound) throw new Error('This file is damaged: its layers make no net.');
  // Everything is read and counted before a net is built, so that a small file cannot ask for a huge one.
  const read = (list, count) => list.map((text, l) => {
    const values = fromBase64(text);
    if (values?.length !== count(l) || !values.every((v) => Math.abs(v) <= LARGEST)) throw new Error('This file is damaged: some of its weights are missing or impossible.');
    return values;
  });
  const all = [read(weights, (l) => sizes[l] * sizes[l + 1]), read(biases, (l) => sizes[l + 1])];
  const network = new Network({ sizes, activation, seed: 1 });
  network.weights.forEach((array, l) => array.set(all[0][l]));
  network.biases.forEach((array, l) => array.set(all[1][l]));
  return { network, data: file.data, settings: file.settings, seen: Number.isSafeInteger(file.seen) && file.seen >= 0 ? file.seen : 0 };
}

function toBase64(array) {
  const bytes = new Uint8Array(array.buffer);
  let raw = '';
  for (let i = 0; i < bytes.length; i += 8192) raw += String.fromCharCode(...bytes.subarray(i, i + 8192));
  return btoa(raw);
}

function fromBase64(text) {
  let raw;
  try { raw = atob(text); } catch { return null; }
  if (raw.length % 8) return null;
  return new Float64Array(Uint8Array.from(raw, (c) => c.charCodeAt(0)).buffer);
}
