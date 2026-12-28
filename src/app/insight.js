import { imagine } from '../net/imagine.js';
import { reading } from '../net/reading.js';
import { example } from '../net/trainer.js';
import { digitPicture, blend, css, inkOn } from '../view/theme.js';
import { byId, element, percent, press, whole } from './page.js';

const SELDOM = 2500, MOST = 24;

/** What the net gets wrong, what it mixes up and what it imagines. Only for the digits. */
export class Insight {
  constructor(lab, showDigit) {
    Object.assign(this, { lab, showDigit, tab: 'wrong' });
    byId('insight-tabs').addEventListener('click', (e) => {
      const tab = e.target.closest('button')?.dataset.tab;
      if (!tab) return;
      this.tab = tab;
      this.refresh();
    });
    this.refresh();
  }
  refresh() { this.drawn = -Infinity; this.key = null; }

  draw(now) {
    const { lab, tab } = this, box = byId('insight');
    box.hidden = lab.name !== 'digits';
    if (box.hidden || now - this.drawn < (lab.running ? SELDOM : 0)) return;
    // A net in the middle of slow motion has not changed; neither has one that rests.
    const key = `${tab} ${lab.version}`;
    if (key === this.key) return;
    const body = byId('insight-body');
    if (this.key && (body.contains(document.activeElement) || body.matches(':hover'))) return; // not under somebody's hand
    this.key = key;
    this.drawn = now;
    press(byId('insight-tabs'), (b) => b.dataset.tab === tab);
    const [note, content] = tab === 'imagined' ? this.#imagined() : this.#read(tab);
    byId('insight-note').textContent = note;
    body.replaceChildren(content);
  }

  #read(tab) {
    const { network, data } = this.lab, { matrix, wrong } = reading(network, data.test);
    if (tab === 'mixed') return [`Rows are the right digit, columns what the net said, for all ${whole(data.test.count)} unseen digits. The brighter a wrong field, the more often it was mixed up.`, table(matrix)];
    return [
      wrong.length ? `Wrong on ${whole(wrong.length)} of ${whole(data.test.count)} unseen digits. These are the ones it was surest of. Press one to send it through.` : 'It reads every unseen digit correctly.',
      element('div', { className: 'thumbs' }, ...wrong.slice(0, MOST).map(({ index, label, guess, chance }) => element('button',
        { type: 'button', title: `${percent(chance)} sure of ${guess}`, onclick: () => this.showDigit(index) },
        digitPicture(document, example(data.test, index)), `${label} read as ${guess}`))),
    ];
  }

  #imagined() {
    const { network, trainer } = this.lab;
    return [
      trainer.seen ? 'The other way round: a faint grey picture is changed in 60 small steps towards each answer. A person would hardly recognise these. The net has learned what tells digits apart, not what a digit looks like.'
        : 'The other way round: a faint grey picture is changed in 60 small steps towards each answer. This net has learned nothing yet, so it is noise. Come back after a round.',
      element('div', { className: 'thumbs imagined' }, ...Array.from({ length: network.sizes.at(-1) }, (_, j) => {
        const { input, chance } = imagine(network, j);
        return element('figure', {}, digitPicture(document, input), `“${j}”, ${percent(chance)} sure`);
      })),
    ];
  }
}

function table(matrix) {
  const most = Math.max(1, ...matrix.flatMap((row, i) => [...row].filter((_, j) => j !== i)));
  const digits = matrix.map((_, j) => element('th', { scope: 'col' }, String(j)));
  const fields = (row, i) => [...row].map((n, j) => {
    const cell = element('td', { title: `${n} × ${i} read as ${j}` }, n ? String(n) : '');
    if (j !== i && n) {
      const back = blend('#0e3d7e', '#cce3fd', n / most);
      cell.style.background = css(back);
      cell.style.color = inkOn(back);
    } else if (j === i) cell.style.background = '#262626';
    return cell;
  });
  return element('div', { id: 'matrix' }, element('table', {},
    element('thead', {}, element('tr', {}, element('th', { 'aria-label': 'Right digit' }), ...digits)),
    element('tbody', {}, ...matrix.map((row, i) => element('tr', {}, element('th', { scope: 'row' }, String(i)), ...fields(row, i))))));
}
