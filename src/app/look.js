import { digitFromStrokes } from '../draw/strokes.js';
import { Plane } from '../view/plane.js';
import { COLOURS, digitPicture, prepare } from '../view/theme.js';
import { answerName, byId, element, percent, write } from './page.js';

/** The square on the right: a digit to look at or draw, or the points, and how sure the net is of each answer. */
export class Look {
  constructor(lab) {
    this.lab = lab;
    this.canvas = byId('pad');
    this.plane = new Plane(this.canvas);
    this.strokes = [];
    this.pen = null;
    const { canvas } = this;
    canvas.addEventListener('pointerdown', (e) => {
      if (!e.isPrimary || e.button) return;
      e.preventDefault();
      if (lab.speed === 'slow' || lab.stage) lab.pause(); // slow motion shows its own example
      try { canvas.setPointerCapture(e.pointerId); } catch { /* the pen is already gone */ }
      this.pen = e.pointerId;
      if (this.isDigits) {
        if (lab.chosen?.kind !== 'drawing' && !this.unsent) this.strokes = [];
        this.strokes.push([]);
      }
      this.#mark(e);
    });
    canvas.addEventListener('pointermove', (e) => {
      if (e.pointerId !== this.pen) return;
      for (const p of e.getCoalescedEvents?.() ?? []) this.#mark(p);
      this.#mark(e);
    });
    for (const end of ['pointerup', 'pointercancel', 'lostpointercapture']) canvas.addEventListener(end, (e) => { if (e.pointerId === this.pen) this.pen = null; });
    byId('clear').addEventListener('click', () => {
      this.drop();
      if (lab.stage) lab.pause();
      lab.look(null);
    });
    byId('next').addEventListener('click', () => {
      this.drop();
      if (lab.stage) lab.pause();
      lab.look({ kind: 'test', index: Math.floor(Math.random() * lab.data.test.count) });
    });
  }

  get isDigits() { return this.lab.name === 'digits'; }

  /** Forgets the drawing, also one that is just being made. */
  drop() {
    this.strokes = [];
    this.pen = null;
    this.unsent = false;
  }

  /** Hands a changed drawing to the net, once for each picture however often the pen has moved. */
  send() {
    if (this.unsent) this.lab.look({ kind: 'drawing', input: digitFromStrokes(this.strokes) });
    this.unsent = false;
  }

  /** To be called for new data. */
  reset() {
    this.drop();
    this.plane.refresh();
    const { lab } = this;
    write(byId('look-title'), this.isDigits ? 'Draw a digit' : 'The square');
    byId('clear').hidden = !this.isDigits;
    this.canvas.setAttribute('aria-label', this.isDigits ? 'A square to draw a digit in with the mouse or a finger' : 'The points, and in the background what the net would say at each place. Press a place to send it through the net.');
    this.canvas.setAttribute('role', 'img');
    this.rows = Array.from({ length: lab.about.classes }, (_, j) => {
      const fill = element('i'), share = element('span', { className: 'share' }), tick = element('span', { className: 'tick' });
      const row = element('li', {}, element('span', {}, answerName(lab.name, j)), element('span', { className: 'bar' }, fill), share, tick);
      if (!this.isDigits) fill.style.backgroundColor = COLOURS.classes[j];
      return { row, fill, share, tick };
    });
    byId('chances').className = this.isDigits ? 'digits' : '';
    byId('chances').replaceChildren(...this.rows.map((r) => r.row));
  }

  #mark(event) {
    if (!this.isDigits) return this.lab.look({ kind: 'point', input: this.plane.at(event) });
    const box = this.canvas.getBoundingClientRect(), edge = (v) => Math.min(1, Math.max(0, v));
    const p = { x: edge((event.clientX - box.left) / box.width), y: edge((event.clientY - box.top) / box.height) };
    const stroke = this.strokes.at(-1), before = stroke.at(-1);
    if (before && Math.hypot(p.x - before.x, p.y - before.y) < 0.004) return;
    stroke.push(p);
    this.unsent = true;
  }

  draw(signals, now) {
    const { lab } = this, chances = signals.activations.at(-1), { label, kind } = signals;
    if (!this.isDigits) this.plane.draw({ network: lab.network, version: lab.version, data: lab.data.train, point: signals.activations[0], now });
    else if (kind === 'drawing') this.#drawStrokes();
    else this.#drawDigit(signals.activations[0]);

    write(byId('look-note'), this.#note(kind));
    // While the signal is still on its way there is no answer yet.
    const known = lab.stage?.name !== 'forward';
    let top = 0;
    chances.forEach((v, j) => { if (v > chances[top]) top = j; });
    const name = answerName(lab.name, top), right = label === null ? '' : top === label ? 'Right.' : `Wrong, it is ${answerName(lab.name, label).toLowerCase()}.`;
    if (Number.isNaN(chances[0])) return write(byId('answer'), 'The net gives no answer any more.');
    write(byId('answer'), known ? `The net says ${name.toLowerCase()}, ${percent(chances[top])} sure. ${right}`.trim() : 'The signal is on its way');
    this.rows.forEach(({ row, fill, share, tick }, j) => {
      fill.style.width = known ? percent(chances[j], 1) : '0%';
      write(share, known ? percent(chances[j]) : '');
      write(tick, j === label ? '✓' : '');
      tick.title = j === label ? 'The right answer' : '';
      row.classList.toggle('first', known && j === top);
    });
  }

  #note(kind) {
    if (!this.isDigits) return kind === 'training' ? 'The ringed point is the last of this step.' : 'Dots are the training points, the background is what the net would say. Press anywhere to send that place through.';
    if (kind === 'training') return 'The last digit of this training step.';
    if (kind === 'drawing') return 'Your drawing. The net sees it centred and scaled, as in the picture on its left side.';
    return 'A digit the net was never trained on. Draw here with the mouse or a finger to try your own.';
  }

  #drawDigit(digit) {
    this.dots = digitPicture(document, digit, this.dots);
    const { ctx, width, height } = prepare(this.canvas);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(this.dots, 0, 0, width, height);
  }

  #drawStrokes() {
    const { ctx, width, height } = prepare(this.canvas);
    ctx.fillStyle = '#0b0b0b';
    ctx.fillRect(0, 0, width, height);
    ctx.strokeStyle = COLOURS.ink; ctx.lineWidth = width * 0.075; ctx.lineCap = ctx.lineJoin = 'round';
    for (const stroke of this.strokes) {
      ctx.beginPath();
      stroke.forEach((p, i) => (i ? ctx.lineTo(p.x * width, p.y * height) : ctx.moveTo(p.x * width, p.y * height)));
      if (stroke.length === 1) ctx.lineTo(stroke[0].x * width + 0.01, stroke[0].y * height);
      ctx.stroke();
    }
  }
}
