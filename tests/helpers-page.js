import { JSDOM, VirtualConsole } from 'jsdom';
import { createCanvas } from '@napi-rs/canvas';
import { buildPage } from '../tools/build.mjs';
import { fewDigitsText } from './helpers-digits.js';

const all = buildPage();
const OUTER = /(<script type="text\/plain" id="digits-data">)[\s\S]*?(<\/script>)/;
const small = all.replace(OUTER, (_, a, b) => `${a}\n${fewDigitsText}\n${b}`);

/**
 * Opens the built page in jsdom, with canvases that really draw and a clock the
 * test moves. jsdom runs the page but does not lay it out, so the canvases get
 * a size here. Unless `full`, the page holds 640 digits instead of 12,000.
 */
export function openPage({ sizes = {}, full = false, dice = 0.37, sharp = 1, first = 0 } = {}) {
  const boxes = { view: [720, 460], pad: [280, 280], accuracy: [340, 150], losses: [340, 150], ...sizes };
  const errors = [], downloads = [], loads = [];
  const virtualConsole = new VirtualConsole();
  virtualConsole.on('jsdomError', (e) => errors.push(e));
  virtualConsole.on('error', (e) => errors.push(e));
  const surfaces = new WeakMap();
  let next = null, now = 0, spent = 0, made = 0;
  const { window } = new JSDOM(full ? all : small, {
    runScripts: 'dangerously', url: 'file:///C:/Users/x/neural-net.html', virtualConsole,
    beforeParse(w) {
      w.HTMLCanvasElement.prototype.getContext = function () {
        let s = surfaces.get(this);
        if (!s || s.width !== this.width || s.height !== this.height) {
          s = createCanvas(this.width, this.height);
          surfaces.set(this, s);
          const ctx = s.getContext('2d'), draw = ctx.drawImage.bind(ctx), put = ctx.putImageData.bind(ctx);
          ctx.putImageData = (...all) => { made++; put(...all); };
          ctx.drawImage = (image, ...rest) => draw(surfaces.get(image) || image, ...rest);
        }
        return s.getContext('2d');
      };
      w.HTMLElement.prototype.getBoundingClientRect = function () {
        const [width, height] = boxes[this.id] ?? [100, 30];
        return { left: 0, top: 0, width, height };
      };
      w.devicePixelRatio = sharp;
      w.requestAnimationFrame = (f) => { next = f; return 1; };
      w.performance.now = () => now + (spent += 0.5); // within a frame every look at the clock costs half a millisecond
      for (const name of ['fetch', 'XMLHttpRequest', 'WebSocket', 'EventSource', 'Image']) w[name] = function () { loads.push(name); throw new Error('no network'); };
      const blobs = new Map();
      w.URL.createObjectURL = (blob) => { blobs.set(`blob:${blobs.size}`, blob); return `blob:${blobs.size - 1}`; };
      w.URL.revokeObjectURL = () => {};
      w.HTMLAnchorElement.prototype.click = function () { downloads.push({ name: this.download, blob: blobs.get(this.href) }); };
      w.Element.prototype.setPointerCapture = () => {};
      if (!w.Blob.prototype.text) w.Blob.prototype.text = function () { return new Promise((done) => { const r = new w.FileReader(); r.onload = () => done(r.result); r.readAsText(this); }); };
      w.Math.random = () => dice;
    },
  });
  const $ = (id) => window.document.getElementById(id);
  const tick = (ms = 16) => { now += ms; spent = 0; const f = next; next = null; f(now); };
  tick(first);
  const page = {
    window, $, errors, downloads, loads, tick,
    all: (selector) => [...window.document.querySelectorAll(selector)],
    text: (id) => $(id).textContent.trim(),
    shown: (id) => { for (let e = $(id); e; e = e.parentElement) if (e.hidden) return false; return true; },
    run: (seconds, fps = 60) => { for (let i = 0; i < Math.round(seconds * fps); i++) tick(1000 / fps); },
    press: (what) => { (typeof what === 'string' ? $(what) : what).click(); tick(); },
    data: (key) => page.press(page.all('#data button').find((b) => b.dataset.data === key)),
    speed: (key) => page.press(page.all('#speed button').find((b) => b.dataset.speed === key)),
    tab: (key) => page.press(page.all('#insight-tabs button').find((b) => b.dataset.tab === key)),
    set: (id, value) => { $(id).value = value; $(id).dispatchEvent(new window.Event('change', { bubbles: true })); tick(); },
    preset: (name) => page.set('preset', [...$('preset').options].find((o) => o.textContent === name).value),
    tickBox: (id) => page.press(id),
    key: (id, key) => { $(id).dispatchEvent(new window.KeyboardEvent('keydown', { key, bubbles: true, cancelable: true })); tick(200); },
    pointer: (id, type, x, y, more = {}) => $(id).dispatchEvent(new window.PointerEvent(type, {
      clientX: x, clientY: y, button: 0, isPrimary: true, pointerId: 1, pointerType: 'mouse', bubbles: true, cancelable: true, ...more })),
    /** Draws strokes, lists of points in a square of 1 by 1, on the pad. */
    draw: (strokes) => {
      const [w, h] = boxes.pad;
      for (const [first, ...rest] of strokes) {
        page.pointer('pad', 'pointerdown', first.x * w, first.y * h);
        for (const p of rest) { page.pointer('pad', 'pointermove', p.x * w, p.y * h); tick(4); }
        page.pointer('pad', 'pointerup', rest.at(-1)?.x * w || 0, rest.at(-1)?.y * h || 0);
      }
      tick(200);
    },
    chances: () => page.all('#chances .share').map((e) => parseInt(e.textContent, 10)),
    handed: () => downloads.at(-1).blob.text(),
    open: async (text) => {
      Object.defineProperty($('file'), 'files', { configurable: true, value: [new window.File([text], 'net.json')] });
      $('file').dispatchEvent(new window.Event('change', { bubbles: true }));
      await new Promise((done) => setTimeout(done, 60));
      tick();
    },
    message: () => ($('message').hidden ? '' : page.text('message')),
    /** Counts how often a small picture is made dot by dot from now on. */
    countDots: () => { const from = made; return () => made - from; },
    picture: (id) => surfaces.get($(id)),
    pictureOf: (canvas) => surfaces.get(canvas),
    resize: (id, width, height) => { boxes[id] = [width, height]; window.dispatchEvent(new window.Event('resize')); tick(); },
  };
  return page;
}
