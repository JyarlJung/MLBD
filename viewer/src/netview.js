// The model's network at work, drawn over the stage: its real numbers of the last step (Breast.seen), of a part of its neurons.
//   dot     how far a neuron is from where it has lately been, up or down by color: small and gray when the breasts are still
//   line    one of the strongest weights into a neuron, weight x its neuron's dot: the color its sign, the width its size, the dashes run on
const COUNT = [[9, 5, 8, 10], 36, 36, [13, 13]], INTO = 3; // dots per column (the inputs: q, q-1, the linear step, motion; the outputs: left, right); lines into one
const SPLIT = 2, WIDTHS = 6; // dots of room between the breasts; steps of a line's width

export class NetView {
  constructor(canvas) {
    Object.assign(this, { canvas, g: canvas.getContext("2d"), pkg: null, colors: null });
    matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => (this.colors = null));
  }

  show(on) { this.canvas.hidden = !on; }

  of(pkg) { // the neurons with the largest weights stand for their layer, the largest weights into each for all of them
    if (this.pkg === pkg) return;
    const { a, man: { n_q: n } } = pkg, W = ["0", "2", "4"].map(k => { const [r, c] = pkg.shape(`dyn.${k}.weight`); return { w: a[`dyn.${k}.weight`], r, c }; });
    const range = Float32Array.from({ length: n }, (_, i) => a.q_range[n + i] - a.q_range[i]), size = i => (i < 3 * n ? range[i % n] : 1); // the state's numbers have a range of their own
    const row = ({ w, c }, i, s = () => 1) => { let v = 0; for (let j = 0; j < c; j++) v += (w[i * c + j] * s(j)) ** 2; return Math.sqrt(v); };
    const col = ({ w, c, r }, j) => { let v = 0; for (let i = 0; i < r; i++) v += w[i * c + j] ** 2; return Math.sqrt(v); };
    const top = (from, to, count, f) => Array.from({ length: to - from }, (_, i) => [from + i, f(from + i)]).sort((x, y) => y[1] - x[1]).slice(0, count).map(x => x[0]).sort((x, y) => x - y);
    const input = i => size(i) * col(W[0], i), out = i => row(W[2], i) / range[i], [q, before, lin, move] = COUNT[0];
    const pick = [[...top(0, n, q, input), ...top(n, 2 * n, before, input), ...top(2 * n, 3 * n, lin, input), ...top(3 * n, W[0].c, move, input)],
      top(0, W[0].r, COUNT[1], i => row(W[0], i, size) * col(W[1], i)), top(0, W[1].r, COUNT[2], i => row(W[1], i) * col(W[2], i)), [...top(0, n / 2, COUNT[3][0], out), ...top(n / 2, n, COUNT[3][1], out)]];
    const lines = W.map(({ w, c }, l) => {
      const all = pick[l + 1].map((i, to) => pick[l].map((j, from) => ({ from, to, w: (w[i * c + j] * (l ? 1 : size(j))) / (l === 2 ? range[i] : 1) }))), big = (x, y) => Math.abs(y.w) - Math.abs(x.w);
      const list = all.flatMap(into => [...into].sort(big).slice(0, INTO)), has = new Set(list.map(e => e.from)), most = Math.max(...list.map(e => Math.abs(e.w)));
      pick[l].forEach((_, j) => has.has(j) || list.push(all.map(into => into[j]).sort(big)[0])); // no dot without a line
      return list.map(e => ({ ...e, w: Math.sign(e.w) * Math.sqrt(Math.abs(e.w) / most) }));
    });
    Object.assign(this, { pkg, pick, lines, size: [W[0].c, W[0].r, W[1].r, W[2].r], unit: pick[0].map(size), mean: null, dev: pick.map(p => new Float32Array(p.length)), peak: pick.map(() => 0), run: 0 });
  }

  draw(seen, pkg, dt) { // seen: { x, y: [layer, layer, answer] }
    const { canvas, g } = this, w = canvas.clientWidth, h = canvas.clientHeight, d = Math.min(devicePixelRatio, 2);
    if (canvas.hidden || !w || !seen) return;
    this.of(pkg), this.feel(seen, dt);
    if (canvas.width !== Math.round(w * d) || canvas.height !== Math.round(h * d)) (canvas.width = Math.round(w * d)), (canvas.height = Math.round(h * d));
    if (!this.colors) { const s = getComputedStyle(canvas); this.colors = Object.fromEntries(["accent", "minus", "soft", "line", "panel"].map(k => [k, s.getPropertyValue(`--${k}`).trim()])); }
    g.setTransform(d, 0, 0, d, 0, 0), (g.globalAlpha = 1), g.clearRect(0, 0, w, h), this.paint(g, w, h, dt, this.colors);
  }

  feel({ x, y }, dt) { // the numbers -> dev, how far each dot is from where it has lately been, -1..1
    const now = this.pick.map((p, l) => Float32Array.from(p, (i, k) => (l ? y[l - 1][i] : x[i] / this.unit[k]))), slow = 1 - Math.exp(-dt / 1.2), soft = 1 - Math.exp(-dt / 0.05);
    this.mean ??= now.map(v => v.slice());
    now.forEach((v, l) => {
      const m = this.mean[l], dev = this.dev[l], spread = Math.sqrt(v.reduce((s, a, i) => s + (a - m[i]) ** 2, 0) / v.length);
      const full = (this.peak[l] = Math.max(this.peak[l] * Math.exp(-dt / 20), 2.2 * spread, l === 0 || l === 3 ? 1e-3 : 0.03)); // the layer's spread at its liveliest of the last while
      v.forEach((a, i) => ((dev[i] += soft * (Math.min(Math.max((a - m[i]) / full, -1), 1) - dev[i])), (m[i] += slow * (a - m[i]))));
    });
  }

  paint(g, w, h, dt, c) {
    const top = 14, low = h - 26, step = (low - top) / (Math.max(...this.pick.map(p => p.length)) - 1), X = l => 24 + ((w - 48) * l) / 3;
    const Y = (l, i) => { const n = this.pick[l].length, gap = l === 3 ? SPLIT : 0; return (top + low) / 2 + (i - (n - 1 + gap) / 2 + (i >= n / 2 ? gap : 0)) * step; };
    const path = (l, e) => { const a = X(l), b = X(l + 1), p = Y(l, e.from), q = Y(l + 1, e.to), m = (a + b) / 2; g.moveTo(a, p), g.bezierCurveTo(m, p, m, q, b, q); };
    (g.strokeStyle = c.line), (g.lineWidth = 0.6), g.beginPath(), this.lines.forEach((list, l) => list.forEach(e => path(l, e))), g.stroke();
    (this.run = (this.run + 34 * dt) % 8), g.setLineDash([5.5, 2.5]), (g.lineDashOffset = -this.run);
    for (const [sign, color] of [[1, c.accent], [-1, c.minus]]) for (let k = 0; k < WIDTHS; k++) { // all lines of a color and a width in one stroke
      (g.strokeStyle = color), (g.globalAlpha = 0.35 + 0.12 * k), (g.lineWidth = 0.7 + 0.35 * k), g.beginPath();
      this.lines.forEach((list, l) => { for (const e of list) { const s = sign * e.w * this.dev[l][e.from]; if (s > 0.06 && Math.min(Math.floor(s * (WIDTHS + 1)), WIDTHS - 1) === k) path(l, e); } });
      g.stroke();
    }
    g.setLineDash([]);
    this.dev.forEach((dev, l) => {
      dev.forEach((v, i) => {
        const r = 1.6 + 1.4 * Math.abs(v), dot = r => (g.beginPath(), g.arc(X(l), Y(l, i), r, 0, 7), g.fill());
        (g.globalAlpha = 1), (g.fillStyle = c.panel), dot(r + 0.8), (g.fillStyle = c.line), dot(r);
        (g.globalAlpha = Math.min(1.4 * Math.abs(v), 1)), (g.fillStyle = v < 0 ? c.minus : c.accent), dot(r);
      });
      (g.globalAlpha = 1), (g.fillStyle = c.soft), (g.font = "11px system-ui, sans-serif"), (g.textAlign = "center"), g.fillText(this.size[l], X(l), h - 8);
    });
  }
}
