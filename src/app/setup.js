import { DIGITS } from '../data/digits.js';
import { TOYS } from '../data/toys.js';
import { ACTIVATIONS } from '../net/activations.js';
import { OPTIMISERS } from '../net/optimiser.js';

/** What the net can learn from, in the order of the page. */
export const DATA = {
  digits: { ...DIGITS, usual: { ...DIGITS.usual, wiggle: true } },
  ...Object.fromEntries(Object.entries(TOYS).map(([key, toy]) => [key, { ...toy, size: 2, usual: { ...toy.usual, wiggle: false } }])),
};

export const LIMITS = { layers: 5, neurons: 128 };
export const CHOICES = {
  rate: [0.0001, 0.0003, 0.001, 0.002, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5, 1, 3],
  batch: [1, 5, 10, 32, 100],
  decay: [0, 0.0001, 0.001, 0.01],
};

/** Plain descent needs far larger steps than Adam, which scales them itself. */
export const suitableRate = (data, optimiser) => (optimiser === 'adam' ? DATA[data].usual.rate : optimiser === 'momentum' ? 0.02 : 0.1);

const from = (data, more) => ({ ...DATA[data].usual, ...more });
const line = (data) => ({
  name: 'No hidden layer', settings: from(data, { hidden: [] }),
  note: 'Can only draw straight lines between the colours. No amount of training helps.',
});
export const PRESETS = {
  digits: [
    { name: 'Usual', settings: from('digits'), note: 'Two hidden layers. Reads about 9 in 10 after a round, about 95% after ten.' },
    { name: 'Large', settings: from('digits', { hidden: [128, 64], rate: 0.001 }), note: 'Reads about 1 in 100 more than the usual net, and each round takes almost three times as long.' },
    { name: 'No hidden layer', settings: from('digits', { hidden: [] }), note: 'Each answer weighs the dots directly. Levels off at about 90%.' },
    { name: 'As in the 1980s', settings: from('digits', { hidden: [32], activation: 'sigmoid', optimiser: 'sgd', rate: 0.5, batch: 10, wiggle: false }), note: 'One layer of sigmoid neurons and plain descent. Still works.' },
    { name: 'Deep and narrow', settings: from('digits', { hidden: [12, 12, 12, 12, 12] }), note: 'Five thin layers. All a digit has to say must pass through 12 neurons, five times. About 89% after ten rounds.' },
    { name: 'Steps far too large', settings: from('digits', { rate: 0.1 }), note: 'Watch the loss jump about, and most neurons go dark. Going back to small steps does not wake them; a new net does.' },
  ],
  xor: [
    { name: 'Usual', settings: from('xor'), note: 'Four hidden neurons are enough to split the square into quarters.' },
    line('xor'),
    { name: 'Two neurons', settings: from('xor', { hidden: [2] }), note: 'Two bends are not quite enough: about 9 in 10 at best, and sometimes it gets stuck far below. Start over a few times.' },
  ],
  circles: [
    { name: 'Usual', settings: from('circles'), note: 'A handful of neurons fence in the middle.' },
    line('circles'),
    { name: 'Three ReLU neurons', settings: from('circles', { hidden: [3], activation: 'relu' }), note: 'Three straight cuts make a triangle, just enough for a fence. In about 1 try in 4 the fence stays open, mostly because a neuron dies.' },
  ],
  moons: [
    { name: 'Usual', settings: from('moons'), note: 'The border has to bend twice.' },
    line('moons'),
  ],
  spirals: [
    { name: 'Usual', settings: from('spirals'), note: 'The hardest of the toys. Two layers of 16 neurons get it in 1,000 to 3,000 steps.' },
    line('spirals'),
    { name: 'The same with tanh', settings: from('spirals', { activation: 'tanh' }), note: 'Only the activation differs, yet it almost always stays at about 70%, even after 10,000 steps.' },
    { name: 'One wide layer', settings: from('spirals', { hidden: [64] }), note: 'More neurons, but no second layer to combine them. Gets there too, only later.' },
  ],
  arms: [
    { name: 'Usual', settings: from('arms'), note: 'Three colours, three outputs.' },
    line('arms'),
    { name: 'Small', settings: from('arms', { hidden: [6] }), note: 'Too few neurons for all the bends: about 2 in 3 right at first, 3 in 4 after long training.' },
  ],
};

const oneOf = (value, list, usual) => (list.includes(value) ? value : usual);

/** Settings from anywhere, brought within what the page offers. */
export function cleanSettings(data, raw) {
  const u = DATA[data].usual, s = raw && typeof raw === 'object' ? raw : {};
  const count = (n) => Math.min(LIMITS.neurons, Math.max(1, Math.round(Number(n)) || 1));
  return {
    hidden: Array.isArray(s.hidden) ? s.hidden.slice(0, LIMITS.layers).map(count) : [...u.hidden],
    activation: oneOf(s.activation, Object.keys(ACTIVATIONS), u.activation),
    optimiser: oneOf(s.optimiser, Object.keys(OPTIMISERS), u.optimiser),
    rate: oneOf(s.rate, CHOICES.rate, u.rate),
    batch: oneOf(s.batch, CHOICES.batch, u.batch),
    decay: oneOf(s.decay, CHOICES.decay, u.decay),
    wiggle: typeof s.wiggle === 'boolean' && data === 'digits' ? s.wiggle : u.wiggle,
  };
}
