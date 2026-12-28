/** Small helpers for building the page. */
export const byId = (id) => document.getElementById(id);

/** element('button', { type: 'button', onclick }, 'text', otherElement) */
export function element(tag, more = {}, ...children) {
  const e = document.createElement(tag);
  for (const [key, value] of Object.entries(more)) {
    if (key in e) e[key] = value;
    else e.setAttribute(key, value);
  }
  e.append(...children);
  return e;
}

/** Changes the text only if it differs, so that nothing is laid out again for nothing. */
export const write = (e, text) => { if (e.textContent !== text) e.textContent = text; };

/** Marks one button of a group as the chosen one. */
export function press(group, chosen) {
  for (const b of group.children) b.setAttribute('aria-pressed', String(chosen(b)));
}

export const percent = (v, places = 0) => `${(v * 100).toFixed(places)}%`;
export const whole = (n) => n.toLocaleString('en-US');

/** A number with three digits that count, however large or small. */
export function number(v) {
  if (!Number.isFinite(v)) return 'none';
  const size = Math.abs(v);
  if (size < 5e-7) return '0';
  if (size < 0.001 || size >= 1e5) return v.toExponential(1).replace('-', '−').replace('e−', 'e-').replace('e+', 'e').replace('-', '−');
  return v.toFixed(size >= 100 ? 0 : size >= 10 ? 1 : size >= 1 ? 2 : 3).replace('-', '−');
}

/** What the answers are called: digits by themselves, the classes of the points by their colours. */
export const answerName = (data, j) => (data === 'digits' ? String(j) : ['Violet', 'Yellow', 'Green'][j]);
