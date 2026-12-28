import { favourites } from '../net/reading.js';
import { ACTIVATIONS } from '../net/activations.js';
import { example } from '../net/trainer.js';
import { digitPicture, weightPicture } from '../view/theme.js';
import { mapPicture, neuronMaps } from '../view/network-view.js';
import { answerName, byId, element, number, percent, write } from './page.js';

const OFTEN = 150, SELDOM = 1500; // ms between two refreshes of the numbers, and of what takes longer
const MAP = 40;

/** What goes on inside the chosen neuron. */
export class NeuronPanel {
  constructor(lab, showDigit) {
    Object.assign(this, { lab, showDigit });
    // Three parts, so that the thumbnails stay in place while the numbers change.
    this.parts = [element('div'), element('div'), element('div')];
    byId('neuron-body').replaceChildren(...this.parts);
    this.refresh();
  }
  refresh() { this.written = -Infinity; this.about = null; }

  draw(signals, chosen, now) {
    if (now - this.written < OFTEN) return;
    this.written = now;
    const { lab } = this, { network } = lab, last = network.sizes.length - 1;
    if (!chosen) return this.#say('Inside a neuron', 'Press a neuron in the picture to see its numbers, what it looks for and what excites it.');
    const { layer: l, neuron: j } = chosen, value = signals.activations[l][j], digits = lab.name === 'digits';
    if (l === 0) return this.#say(`Input ${'xy'[j]}`, `The point's place ${j ? 'from bottom to top' : 'from left to right'}, now ${number(value)}. Inputs do no sums, they only pass on what they are given.`);

    const [numbers, study, table] = this.parts;
    write(byId('neuron-title'), l === last ? `Output “${answerName(lab.name, j)}”` : `Layer ${l}, neuron ${j + 1}`);
    const from = network.sizes[l - 1], weights = network.weights[l - 1].subarray(j * from, (j + 1) * from);
    const bias = network.biases[l - 1][j], sum = signals.sums[l][j];
    const list = element('dl', { className: 'sum' });
    const line = (name, text) => list.append(element('dt', {}, name), element('dd', {}, text));
    line('Weights × inputs, added up', number(sum - bias));
    line('+ bias', number(bias));
    line('= sum', number(sum));
    line(l === last ? 'Share of all outputs (softmax)' : `After ${ACTIVATIONS[network.activation].name}`, l === last ? percent(value, 1) : number(value));
    if (signals.errors) line('Blame: slope of the loss for this sum', number(signals.errors[l][j]));
    numbers.replaceChildren(list);

    const about = `${l} ${j}`;
    if (about !== this.about || (lab.version !== this.version && now - this.studied >= SELDOM && !study.matches(':hover') && !study.contains(document.activeElement))) {
      this.about = about;
      this.version = lab.version;
      this.studied = now;
      study.replaceChildren(...(digits ? this.#studyDigits(l, j) : [this.#picture('Its value all over the square', mapPicture(document, neuronMaps(network, MAP)[l][j], MAP))]));
    }
    table.replaceChildren(...(digits && l === 1 ? [] : [this.#strongest(weights, signals.activations[l - 1], l)]));
  }

  #say(title, text) {
    write(byId('neuron-title'), title);
    this.about = null;
    this.parts[0].replaceChildren(element('p', { className: 'small' }, text));
    this.parts[1].replaceChildren();
    this.parts[2].replaceChildren();
  }

  #picture(title, canvas) {
    canvas.className = 'face';
    return element('div', {}, element('p', { className: 'small' }, title), canvas);
  }

  #studyDigits(l, j) {
    const { network, data } = this.lab, parts = [];
    if (l === 1) parts.push(this.#picture('Its weights, one for each dot: blue dots excite it, red dots hold it back', weightPicture(document, network.weights[0], j)));
    const found = favourites(network, data.test, l, j, 8);
    parts.push(element('div', {},
      element('p', { className: 'small' }, found.length ? 'The unseen digits that excite it most'
        : network.activation === 'relu' && l < network.sizes.length - 1 ? 'No unseen digit excites it at all. It is dead: its sum is always below zero.'
        : 'Its value is never above zero for an unseen digit. It still passes on how far below.'),
      element('div', { className: 'thumbs small-thumbs' }, ...found.map((i) => element('button', { type: 'button', title: 'Show it to the net', 'aria-label': `Show this ${data.test.labels[i]} to the net`, onclick: () => this.showDigit(i) }, digitPicture(document, example(data.test, i)))))));
    return parts;
  }

  /** The connections that push hardest just now. */
  #strongest(weights, before, l) {
    const order = Array.from(weights, (w, i) => i).sort((a, b) => Math.abs(weights[b]) - Math.abs(weights[a])).slice(0, 6);
    const digits = this.lab.name === 'digits';
    const name = (i) => (l > 1 ? `Neuron ${i + 1}` : digits ? `Dot ${(i % 28) + 1}, ${Math.floor(i / 28) + 1}` : `Input ${'xy'[i]}`);
    return element('table', {},
      element('thead', {}, element('tr', {}, ...['Strongest from', 'weight', '× value', '=']
        .map((t) => element('th', {}, t)))),
      element('tbody', {}, ...order.map((i) => element('tr', {}, ...[name(i), number(weights[i]), number(before[i]), number(weights[i] * before[i])].map((t) => element('td', {}, t))))));
  }
}
