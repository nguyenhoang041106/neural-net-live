import { unpackDigits } from '../data/digits.js';
import { Chart, short } from '../view/chart.js';
import { NetworkView } from '../view/network-view.js';
import { Insight } from './insight.js';
import { Lab } from './lab.js';
import { Look } from './look.js';
import { NeuronPanel } from './neuron.js';
import { answerName, byId, element, percent, press, whole, write } from './page.js';
import { Settings } from './settings.js';
import { DATA } from './setup.js';

const BROKEN = 'The numbers have run away: the steps were too large and the loss shot up. Choose a smaller size of step, then start over.';

const lab = new Lab({ digits: unpackDigits(byId('digits-data').textContent), clock: () => performance.now(), seed: 1 + Math.floor(Math.random() * 1e6) });
const say = (text) => { byId('message').hidden = !text; write(byId('message'), text); };
/** Takes away what an earlier action had to say, unless it still holds. */
const tidy = () => say(lab.broken ? BROKEN : '');
const showDigit = (index) => {
  if (lab.stage) lab.pause();
  look.drop();
  lab.look({ kind: 'test', index });
};

lab.load('digits');
const view = new NetworkView(byId('view'));
const look = new Look(lab);
const neuron = new NeuronPanel(lab, showDigit);
const insight = new Insight(lab, showDigit);
const settings = new Settings(lab, { renewed, say });

const hover = (point) => { for (const c of charts) c.marked = point; };
const charts = [
  new Chart(byId('accuracy'), { keys: ['trainAccuracy', 'testAccuracy'], format: (v) => percent(v), top: 1, onHover: hover }),
  new Chart(byId('losses'), { keys: ['trainLoss', 'testLoss'], format: (v) => String(+v.toPrecision(2)), onHover: hover }),
];

// ---- what the net learns

byId('data').append(...Object.entries(DATA).map(([key, d]) => {
  const b = element('button', { type: 'button' }, d.name);
  b.dataset.data = key;
  b.addEventListener('click', () => { if (key !== lab.name) { lab.load(key); renewed(); } });
  return b;
}));

let shown = {};
/** After every change that may have brought a new net or other data. */
function renewed() {
  wake();
  if (shown.data !== lab.name) {
    shown.data = lab.name;
    press(byId('data'), (b) => b.dataset.data === lab.name);
    look.reset();
    byId('faces').checked = view.faces = lab.name !== 'digits';
    write(byId('faces-text'), lab.name === 'digits' ? 'Show what the first layer looks for' : 'Show each neuron’s view of the square');
  }
  if (shown.network !== lab.network) {
    shown.network = lab.network;
    view.selected = null;
    view.forget();
    hover(null);
  }
  tidy();
  settings.show();
  look.plane.refresh();
  neuron.refresh();
  insight.refresh();
}

// ---- running

byId('start').addEventListener('click', () => {
  tidy();
  if (lab.running && !lab.onlyOne) lab.pause();
  else { lab.onlyOne = false; lab.running = !lab.broken; }
});
byId('step').addEventListener('click', () => { tidy(); lab.pause(); lab.oneStep(); });
byId('restart').addEventListener('click', () => { lab.restart(); renewed(); });
byId('speed').addEventListener('click', (e) => {
  const speed = e.target.closest('button')?.dataset.speed;
  if (speed) lab.speed = speed;
});

// ---- choosing a neuron

byId('view').addEventListener('click', (e) => choose(view.at(e)));
byId('view').addEventListener('keydown', (e) => {
  const { sizes } = lab.network, first = sizes[0] === 784 ? 1 : 0, at = view.selected;
  const move = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
  if (e.key === 'Escape') choose(null);
  if (!move) return;
  e.preventDefault();
  if (!at) return choose({ layer: first, neuron: 0 });
  const layer = Math.min(sizes.length - 1, Math.max(first, at.layer + move[0]));
  choose({ layer, neuron: move[0] ? Math.min(sizes[layer] - 1, Math.round((at.neuron / sizes[at.layer]) * sizes[layer])) : (at.neuron + move[1] + sizes[layer]) % sizes[layer] });
});
function choose(place) {
  view.selected = place;
  neuron.refresh();
}
byId('faces').addEventListener('change', () => { view.faces = byId('faces').checked; view.forget(); });

// ---- drawing

function caption(signals) {
  const { stage } = lab, name = (j) => answerName(lab.name, j).toLowerCase();
  if (!stage) return lab.trainer.seen ? 'Bright neurons are awake. The lines are the strongest weights, brighter where a signal runs through.' : 'A new net with random weights: it knows nothing yet. Press Start learning.';
  const { label } = signals, chance = signals.activations.at(-1)[label], many = lab.trainer.used.length;
  return {
    forward: '1. Forward. Every neuron adds up what reaches it, times the weights, and passes its value on.',
    compare: `2. Compare. The right answer is ${name(label)}. The net gave it ${percent(chance, 1)}, so its loss is ${(-Math.log(Math.max(chance, 1e-300))).toFixed(2)}.`,
    back: '3. Back. The error runs backwards. The thicker the ring, the more that neuron’s sum had to do with it.',
    change: `4. Change. Every weight moves a small step against its share of the error, here the mean of ${many} ${many === 1 ? 'example' : 'examples'}.`,
  }[stage.name];
}

function numbers() {
  const { latest: p, trainer, data } = lab;
  write(byId('right'), percent(p.testAccuracy, 1));
  write(byId('loss'), p.testLoss.toFixed(3));
  write(byId('seen'), short(trainer.seen));
  write(byId('rounds'), (trainer.seen / data.train.count).toFixed(1));
  const at = charts[0].marked ?? p;
  write(byId('accuracy-train'), percent(at.trainAccuracy, 1));
  write(byId('accuracy-test'), percent(at.testAccuracy, 1));
  write(byId('loss-train'), at.trainLoss.toFixed(3));
  write(byId('loss-test'), at.testLoss.toFixed(3));
  write(byId('where'), charts[0].marked ? `After ${whole(at.x)} examples` : '');
}

let listed = null;
function table() {
  if (!byId('numbers').open || listed === lab.latest) return;
  listed = lab.latest;
  const all = lab.history, step = Math.max(1, (all.length - 1) / 11);
  const picked = [...new Set(Array.from({ length: Math.min(12, all.length) }, (_, i) => all[Math.round(i * step)]))];
  byId('rows').replaceChildren(...picked.map((p) => element('tr', {}, ...[whole(p.x), percent(p.trainAccuracy, 1), percent(p.testAccuracy, 1), p.trainLoss.toFixed(3), p.testLoss.toFixed(3)].map((t) => element('td', {}, t)))));
}

// At rest nothing is drawn, except for a while after somebody has done something.
const AWAKE = 3000;
let before = null, asleepAt = 0, told = null, blank = true; // told: the training whose blow-up has been announced
const wake = () => { asleepAt = performance.now() + AWAKE; };
for (const type of ['pointerdown', 'pointermove', 'click', 'keydown', 'change', 'toggle', 'resize']) window.addEventListener(type, wake, true);
for (const type of ['visibilitychange', 'pageshow', 'focus']) (type === 'visibilitychange' ? document : window).addEventListener(type, wake);

function frame(now) {
  requestAnimationFrame(frame);
  lab.frame(before === null ? 0 : now - before);
  before = now;
  if (lab.running || blank) wake(); // also when the page was opened in the background and is first seen now
  blank = false;
  if (now > asleepAt) return;
  if (lab.broken && told !== lab.trainer) { told = lab.trainer; say(BROKEN); }
  look.send();
  const signals = lab.signals();
  view.draw({ network: lab.network, version: lab.version, signals, stage: lab.stage, now });
  look.draw(signals, now);
  neuron.draw(signals, view.selected, now);
  insight.draw(now);
  for (const c of charts) c.draw(lab.history);
  numbers();
  table();
  write(byId('caption'), caption(signals));
  write(byId('start'), lab.running && !lab.onlyOne ? 'Pause' : lab.trainer.seen ? 'Go on learning' : 'Start learning');
  byId('start').disabled = byId('step').disabled = byId('save').disabled = lab.broken;
  press(byId('speed'), (b) => b.dataset.speed === lab.speed);
}

renewed();
requestAnimationFrame(frame);
