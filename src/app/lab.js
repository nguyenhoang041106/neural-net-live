import { makeToy } from '../data/toys.js';
import { wiggle, WIGGLE } from '../data/wiggle.js';
import { packNet } from '../net/file.js';
import { Network } from '../net/network.js';
import { Optimiser } from '../net/optimiser.js';
import { evaluate, example, Trainer } from '../net/trainer.js';
import { cleanSettings, DATA, LIMITS, suitableRate } from './setup.js';

const STEPS_A_SECOND = 60;
const LATE = 100;              // ms; a frame that comes later than this counts as this late
const BUDGET = 20;             // ms of training in a frame, whatever the speed
const MEASURE = { budget: 4, chunk: 50, train: 1000, apart: 10 }; // apart: steps between two measurements
const LONGEST_COURSE = 400;
const TURN = 900;              // ms an example is shown
/** Slow motion: what happens in a step, and how long it is shown in ms. */
export const STAGES = [['forward', 2200], ['compare', 1500], ['back', 2200], ['change', 900]];

/** Everything the page does, without the page: the net, its data, the training and what is being shown. */
export class Lab {
  constructor({ digits, clock, seed }) {
    Object.assign(this, { digits, clock, seed });
    this.running = false;
    this.speed = 'normal'; // slow, normal or fast
  }

  load(name, settings = null) {
    this.name = name;
    this.about = DATA[name];
    this.data = name === 'digits' ? this.digits : makeToy(name, { seed: 1 });
    this.settings = cleanSettings(name, settings);
    this.running = false;
    this.#start(this.#newNet());
  }

  restart(settings = this.settings) {
    this.settings = cleanSettings(this.name, settings);
    this.seed++;
    this.#start(this.#newNet());
  }

  /** A new shape or activation needs a new net. Everything else changes in the middle of learning. */
  change(patch) {
    if (patch.optimiser && patch.rate === undefined && patch.optimiser !== this.settings.optimiser) patch = { ...patch, rate: suitableRate(this.name, patch.optimiser) };
    const before = this.settings;
    this.settings = cleanSettings(this.name, { ...before, ...patch });
    const s = this.settings;
    if (s.activation !== before.activation || s.hidden.join() !== before.hidden.join()) return this.#start(this.#newNet());
    this.finishStep();
    Object.assign(this.trainer, { rate: s.rate, batch: s.batch, decay: s.decay, change: this.#wiggler() });
    if (s.optimiser !== before.optimiser) this.trainer.optimiser = new Optimiser(this.network, s.optimiser);
  }

  #newNet() {
    const { hidden, activation } = this.settings;
    return new Network({ sizes: [this.about.size, ...hidden, this.about.classes], activation, seed: this.seed });
  }

  #wiggler() {
    return this.settings.wiggle ? (input, random) => wiggle(input, WIGGLE.pick(random)) : null;
  }

  #start(network, seen = 0) {
    const { rate, batch, decay, optimiser } = this.settings;
    this.network = network;
    this.trainer = new Trainer({ network, data: this.data.train, seed: this.seed, rate, batch, decay, optimiser, change: this.#wiggler() });
    this.trainer.seen = seen;
    this.stage = null;
    if (this.onlyOne) this.running = this.onlyOne = false;
    this.owed = 0;
    this.history = [];
    this.measuring = null;
    this.look(null);
    this.measureAll();
  }

  get broken() { return this.trainer.broken; }
  /** Changes whenever the net does. */
  get version() { return `${this.seed} ${this.trainer.steps} ${this.trainer.seen}`; }
  get latest() { return this.history.at(-1); }

  pause() {
    this.running = false;
    this.onlyOne = false;
    this.finishStep();
    this.measureAll();
  }

  oneStep() {
    this.finishStep();
    this.running = this.onlyOne = !this.broken;
  }

  /** Moves everything on by `dt` ms. */
  frame(dt) {
    dt = Math.min(dt, LATE);
    if (!this.running) return;
    if (this.speed === 'slow' || this.onlyOne) this.#slowly(dt);
    else {
      this.finishStep();
      const end = this.clock() + BUDGET;
      if (this.speed === 'fast') {
        do this.trainer.step(); while (this.clock() < end && !this.broken);
      } else {
        this.owed += (dt / 1000) * STEPS_A_SECOND;
        for (; this.owed >= 1 - 1e-6 && !this.broken; this.owed--) {
          this.trainer.step();
          if (this.clock() >= end) this.owed = 1; // a net too large for this speed simply learns slower
        }
      }
      this.#measureSome();
      this.#takeTurns(dt);
    }
    if (this.broken) { this.running = this.onlyOne = false; this.stage = null; this.measureAll(); }
  }

  #beginStep() {
    this.trainer.findSlopes();
    if (this.broken) return;
    this.stage = { name: STAGES[0][0], at: 0, number: 0 };
    this.moment = this.#snapshot({ kind: 'training', index: this.trainer.used.at(-1) });
  }

  #slowly(dt) {
    if (!this.stage) this.#beginStep();
    if (this.broken) return;
    const s = this.stage;
    s.at += dt / STAGES[s.number][1];
    if (s.at < 1) return;
    if (s.number < STAGES.length - 1) {
      this.stage = { name: STAGES[s.number + 1][0], at: 0, number: s.number + 1 };
      if (this.stage.name === 'change') this.trainer.changeWeights();
      return;
    }
    this.stage = null;
    this.measureAll();
    if (this.onlyOne) this.running = this.onlyOne = false;
    else this.#beginStep();
  }

  /** Completes a step that slow motion has begun. */
  finishStep() {
    if (!this.stage) return;
    if (this.stage.name !== 'change') this.trainer.changeWeights();
    this.stage = null;
    if (this.onlyOne) {
      this.running = this.onlyOne = false;
      this.measureAll();
    }
  }

  // ---- measuring

  /** Measures at once, so that the numbers belong to the net exactly as it is. */
  measureAll() {
    this.measuring = null;
    const { train, test } = this.data;
    const a = evaluate(this.network, train, 0, Math.min(MEASURE.train, train.count)), b = evaluate(this.network, test);
    if (Number.isFinite(a.loss + b.loss)) this.#note(a, b);
  }

  /** Measures a little in every frame, while the training goes on. */
  #measureSome() {
    if (this.broken) return;
    if (!this.measuring && this.trainer.seen < this.latest.x + MEASURE.apart * this.trainer.batch) return;
    const { train, test } = this.data, trainCount = Math.min(MEASURE.train, train.count);
    const m = this.measuring ??= { parts: [{ data: train, end: trainCount }, { data: test, end: test.count }].map((p) => ({ ...p, at: 0, loss: 0, right: 0 })) };
    const stop = this.clock() + MEASURE.budget;
    do {
      const p = m.parts.find((q) => q.at < q.end);
      if (!p) {
        const [a, b] = m.parts.map((q) => ({ loss: q.loss / q.end, accuracy: q.right / q.end }));
        this.measuring = null;
        this.#note(a, b);
        return;
      }
      const end = Math.min(p.at + MEASURE.chunk, p.end), part = evaluate(this.network, p.data, p.at, end);
      p.loss += part.loss * part.count;
      p.right += part.accuracy * part.count;
      p.at = end;
    } while (this.clock() < stop);
  }

  #note(train, test) {
    const point = { x: this.trainer.seen, trainLoss: train.loss, testLoss: test.loss, trainAccuracy: train.accuracy, testAccuracy: test.accuracy };
    if (this.latest?.x === point.x) this.history.pop();
    this.history.push(point);
    if (this.history.length > LONGEST_COURSE) this.history = this.history.filter((p, i, all) => i % 2 === 0 || i === all.length - 1);
  }

  // ---- the example that is shown

  /** Shows { kind: 'drawing', input }, { kind: 'test', index } or, with null, unseen examples in turn. */
  look(at) {
    this.chosen = at;
    this.turn = 0;
    this.current ??= 0;
    this.current %= this.data.test.count;
  }

  #takeTurns(dt) {
    if (this.chosen) return;
    this.turn += dt;
    if (this.turn < TURN) return;
    this.turn = 0;
    this.current = (this.current + 1) % this.data.test.count;
  }

  /** The example on show and what every neuron makes of it. */
  signals() {
    if (this.stage) return this.moment;
    const what = this.chosen ?? { kind: 'test', index: this.current };
    this.network.forward(what.input ?? example(this.data.test, what.index));
    return this.#snapshot(what);
  }

  #snapshot({ kind, index = null }) {
    const from = kind === 'training' ? this.data.train : this.data.test;
    const copy = (arrays) => arrays.map((a) => a.slice());
    return {
      kind, index, label: index === null ? null : from.labels[index],
      activations: copy(this.network.activations), sums: copy(this.network.sums), errors: kind === 'training' ? copy(this.network.errors) : null,
    };
  }

  // ---- files

  pack() {
    this.finishStep();
    return packNet(this.network, { data: this.name, settings: this.settings, seen: this.trainer.seen });
  }

  /** Takes over what openNet read from a file. */
  open({ network, data, settings, seen }) {
    const about = typeof data === 'string' && Object.hasOwn(DATA, data) ? DATA[data] : null;
    if (!about || network.sizes[0] !== about.size || network.sizes.at(-1) !== about.classes) throw new Error('This file holds a net for data that this page does not have.');
    const hidden = network.sizes.slice(1, -1);
    if (hidden.length > LIMITS.layers || hidden.some((n) => n > LIMITS.neurons)) throw new Error('This file holds a net that is too large for this page.');
    this.load(data, { ...settings, hidden, activation: network.activation });
    this.#start(network, seen);
  }
}
