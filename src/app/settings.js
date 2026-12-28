import { ACTIVATIONS } from '../net/activations.js';
import { checkGradients, unsure } from '../net/gradient-check.js';
import { openNet } from '../net/file.js';
import { OPTIMISERS } from '../net/optimiser.js';
import { example } from '../net/trainer.js';
import { byId, element, number, whole, write } from './page.js';
import { CHOICES, LIMITS, PRESETS } from './setup.js';

const NUDGED = 300;
const NICE = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128]; // the steps of + and −

/** The controls on the left. `renewed` is called when there may be a new net, `say` shows a message. */
export class Settings {
  constructor(lab, { renewed, say }) {
    Object.assign(this, { lab, renewed, say });
    const options = (id, list) => byId(id).replaceChildren(...list.map(([value, text]) => element('option', { value }, text)));
    options('activation', Object.entries(ACTIVATIONS).map(([k, a]) => [k, a.name]));
    options('optimiser', Object.entries(OPTIMISERS).map(([k, o]) => [k, o.name]));
    for (const id of ['rate', 'batch', 'decay']) options(id, CHOICES[id].map((v) => [String(v), v === 0 && id === 'decay' ? 'none' : String(v)]));
    for (const id of ['activation', 'optimiser']) byId(id).addEventListener('change', () => this.#change({ [id]: byId(id).value }));
    for (const id of ['rate', 'batch', 'decay']) byId(id).addEventListener('change', () => this.#change({ [id]: Number(byId(id).value) }));
    byId('wiggle').addEventListener('change', () => this.#change({ wiggle: byId('wiggle').checked }));
    byId('preset').addEventListener('change', () => {
      const p = PRESETS[lab.name][byId('preset').value];
      if (!p) return;
      lab.restart(p.settings);
      this.renewed();
    });
    byId('add-layer').addEventListener('click', () => {
      this.#change({ hidden: [...lab.settings.hidden, lab.settings.hidden.at(-1) ?? 8] });
      if (byId('add-layer').disabled) byId('layers').querySelector('li:last-child button:last-child').focus();
    });
    byId('save').addEventListener('click', () => this.#save());
    byId('open').addEventListener('click', () => byId('file').click());
    byId('file').addEventListener('change', () => this.#open());
    byId('check').addEventListener('click', () => this.#check());
  }

  #change(patch) {
    this.lab.change(patch);
    this.show();
    this.renewed();
  }

  /** Brings the controls in line with the lab. */
  show() {
    const { lab } = this, s = lab.settings, presets = PRESETS[lab.name];
    const same = presets.findIndex((p) => JSON.stringify(order(p.settings)) === JSON.stringify(order(s)));
    byId('preset').replaceChildren(...presets.map((p, i) => element('option', { value: String(i) }, p.name)), ...(same < 0 ? [element('option', { value: '' }, 'Your own')] : []));
    byId('preset').value = same < 0 ? '' : String(same);
    write(byId('preset-note'), presets[same]?.note ?? 'Your own mixture.');
    for (const id of ['activation', 'optimiser', 'rate', 'batch', 'decay']) byId(id).value = String(s[id]);
    byId('activation').disabled = !s.hidden.length;
    byId('wiggle').checked = s.wiggle;
    byId('wiggle-line').hidden = lab.name !== 'digits';
    byId('add-layer').disabled = s.hidden.length >= LIMITS.layers;
    this.#showLayers(s.hidden);
    const { weights, biases } = lab.network, count = (list) => list.reduce((n, a) => n + a.length, 0);
    write(byId('size'), `${lab.network.sizes.join(' → ')}: ${whole(count(weights))} weights and ${whole(count(biases))} biases to learn.`);
    write(byId('checked'), '');
  }

  #showLayers(hidden) {
    // Pressing + again and again must work with the keyboard too, so the focus goes back to the same button.
    const held = document.activeElement?.dataset?.key;
    const set = (i, n) => this.#change({ hidden: hidden.map((v, k) => (k === i ? n : v)) });
    byId('layers').replaceChildren(...hidden.map((n, i) => {
      const button = (key, text, label, disabled, onclick) => {
        const b = element('button', { type: 'button', 'aria-label': `${label} layer ${i + 1}`, title: `${label} layer ${i + 1}`, disabled, onclick }, text);
        b.dataset.key = `${key} ${i}`;
        return b;
      };
      return element('li', {}, `Layer ${i + 1}`,
        button('less', '−', 'Fewer neurons in', n <= 1, () => set(i, NICE.findLast((v) => v < n))),
        element('output', {}, String(n)),
        button('more', '+', 'More neurons in', n >= LIMITS.neurons, () => set(i, NICE.find((v) => v > n))),
        button('remove', '×', 'Remove', false, () => this.#change({ hidden: hidden.filter((_, k) => k !== i) })));
    }));
    if (!held) return;
    const [key, i] = held.split(' '), find = (k) => byId('layers').querySelector(`[data-key="${k} ${i}"]:not(:disabled)`);
    (find(key) ?? find(key === 'less' ? 'more' : 'less') ?? byId('add-layer')).focus(); // at a limit, on its neighbour
  }

  #check() {
    const { lab } = this, { train } = lab.data, i = unsure(lab.network, train, lab.trainer.seen % train.count);
    const { worst, steepest, checked } = checkGradients(lab.network.copy(), example(train, i), train.labels[i], { limit: NUDGED, seed: lab.trainer.seen + 1 });
    write(byId('checked'), !checked || !Number.isFinite(worst) ? 'Not one slope could be measured in this net.'
      : steepest < 1e-6 && worst < 1e-6 ? 'All slopes are next to zero here, measured and calculated, so there is nothing to compare. The net is dead or already certain.'
      : `Nudged ${whole(checked)} weights and biases one by one. The largest difference between the measured slope and the calculated one was ${worst < 1e-6 ? 'less than a millionth' : number(worst)}. The slopes themselves go up to ${number(steepest)}.`);
  }

  #save() {
    const { lab } = this;
    const url = URL.createObjectURL(new Blob([JSON.stringify(lab.pack())], { type: 'application/json' }));
    element('a', { href: url, download: `neural-net-${lab.name}.json` }).click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  async #open() {
    const input = byId('file'), [file] = input.files;
    if (!file) return;
    try {
      if (file.size > 50e6) throw new Error('This file is far too large to be a saved net.');
      this.lab.open(openNet(await file.text()));
      this.say('');
      this.show();
      this.renewed();
    } catch (e) {
      this.say(e.message);
    }
    input.value = ''; // so that the same file can be chosen again
  }
}

const order = (s) => ['hidden', 'activation', 'optimiser', 'rate', 'batch', 'decay', 'wiggle'].map((k) => s[k]);
