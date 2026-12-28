/** Random numbers that come out the same for the same seed. */
export function random(seed) {
  let state = seed >>> 0, spare = null;
  const next = () => { // mulberry32
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    /** A whole number from 0 to n - 1. */
    below: (n) => Math.floor(next() * n),
    between: (a, b) => a + (b - a) * next(),
    /** From the bell curve with mean 0 and spread 1 (Box and Muller). */
    normal() {
      if (spare !== null) { const v = spare; spare = null; return v; }
      const radius = Math.sqrt(-2 * Math.log(1 - next())), angle = 2 * Math.PI * next();
      spare = radius * Math.sin(angle);
      return radius * Math.cos(angle);
    },
  };
}
