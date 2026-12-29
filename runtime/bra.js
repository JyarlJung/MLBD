// The bra as a force on the breasts' state: its cups' places of the skin hang on the chest. It needs nothing but the state and the
// clavicles' turns. Which places and how strongly: shape.js.
import { matrix } from "./simd.js";

const soft = (v, w) => (v <= 0 ? 0 : v < w ? (v * v) / (2 * w) : v - w / 2), slope = (v, w) => (v <= 0 ? 0 : v < w ? v / w : 1); // a spring that takes hold over w, and its slope

// A soft lining whose pressure stands for the lift and fades as the breast rises out of it, and every covered point hung on the chest:
// hold pushes up what is below its captured height, press pulls down what is above (0: a strapless cup), each with its damping
// against every motion of the point while it acts. Between the cups, where no lining lies, the lining's stiffness pushes up instead.
// A point beside one breast knows only that breast's half of the state: the points are multiplied in up to three blocks.
export class HoldBra {
  // cupNodes(), what a bra does on them (forces()), the model's man.bra: toe m, grip: damping time / a step of the breast's own time
  constructor({ n, J, N, d, Y }, { on, pre, shift }, { toe, grip }) {
    const at = [...Array(n).keys()].filter(i => on.subarray(4 * i, 4 * i + 4).some(v => v)), c = at.length, nq = J.length / (3 * n), K = nq / 2;
    const take = (from, w) => Float64Array.from({ length: w * c }, (_, e) => from[w * at[Math.floor(e / w)] + (e % w)]), left = at.filter(i => i < n / 2).length;
    Object.assign(this, { c, left, pre, toe, grip, on: take(on, 4), N: take(N, 3), Y: take(Y, 6), x0: take(d, 3).map((v, e) => v - shift[e % 3] * (e % 3 === 2 && e >= 3 * left ? -1 : 1)) }); // x0: off its place in the cup, standing
    const kind = [[], [], []]; // rows that move with the left breast, with the right one, with both
    at.forEach((i, e) => { for (let r = 0; r < 3; r++) { const o = (3 * i + r) * nq, l = J.subarray(o, o + K).some(x => x), s = J.subarray(o + K, o + nq).some(x => x); kind[l && s ? 2 : s ? 1 : 0].push([3 * e + r, o]); } });
    this.blocks = kind.map((rows, e) => ({ rows, from: e === 1 ? K : 0, to: e === 0 ? K : nq })).filter(b => b.rows.length).map(({ rows, from, to }) => {
      const w = to - from, m = rows.length, W = new Float32Array(m * w), T = new Float32Array(m * w);
      rows.forEach(([, o], a) => { for (let k = 0; k < w; k++) W[a * w + k] = T[k * m + a] = J[o + from + k]; });
      return { rows: Int32Array.from(rows, r => r[0]), from, to, toSkin: matrix(W, w), toState: matrix(T, m), f: new Float32Array(m) };
    });
    (this.f = new Float64Array(3 * c)), (this.Q = new Float64Array(nq)), (this.now = new Float64Array(3 * c)), (this.was = new Float64Array(3 * c)), (this.q = null);
  }

  skin(q, out) { // J q
    for (const { rows, from, to, toSkin } of this.blocks) { const y = toSkin.run(q.slice(from, to)); for (let i = 0; i < rows.length; i++) out[rows[i]] = y[i]; }
    return out;
  }

  // q, m: the state and the clavicles' turns (18 numbers) now; q1, m1: a step before -> Q, N per state unit
  force(q, m, q1, m1) {
    const { c, pre, on, N, Y, x0, f, toe, grip, Q } = this, x = [0, 0, 0], v = [0, 0, 0];
    if (this.q && q1.every((v, k) => v === this.q[k])) [this.now, this.was] = [this.was, this.now]; else this.skin(q1, this.was); // the last call's: a step ago
    const J = this.skin(q, this.now), J1 = this.was;
    (this.q ??= new Float64Array(q.length)).set(q);
    for (let i = 0; i < c; i++) {
      const o = 3 * i, y = 6 * i, line = on[4 * i], up = on[4 * i + 1], down = on[4 * i + 2], mid = on[4 * i + 3];
      for (let r = 0; r < 3; r++) { // where the point is, off its place in the cup, and its move in the last step
        let s = 0, t = 0;
        for (let e = 0; e < 2; e++) for (let b = 0; b < 3; b++) { const w = Y[y + 3 * e + b], k = 9 * e + 3 * r + b; (s += w * m[k]), (t += w * m1[k]); }
        (x[r] = x0[o + r] + J[o + r] + s), (v[r] = J[o + r] - J1[o + r] + s - t);
      }
      const p = Math.max(pre + N[o] * x[0] + N[o + 1] * x[1] + N[o + 2] * x[2], 0) * line, u = x[0], was = u - v[0];
      const g = grip * (up * slope(-was, toe) + down * slope(was, toe)); // the damping goes by where the point was a step before
      (f[o] = p * N[o] + down * soft(u, toe) - (up + mid) * soft(-u, toe) + g * v[0]), (f[o + 1] = p * N[o + 1] + g * v[1]), (f[o + 2] = p * N[o + 2] + g * v[2]);
    }
    Q.fill(0);
    for (const { rows, from, to, toState, f: s } of this.blocks) { for (let i = 0; i < rows.length; i++) s[i] = f[rows[i]]; const b = toState.run(s); for (let k = from; k < to; k++) Q[k] -= b[k - from]; }
    return Q;
  }

  get held() { // N it held up in its last step, left and right
    const F = [0, 0];
    for (let i = 0; i < this.c; i++) F[i < this.left ? 0 : 1] -= this.f[3 * i];
    return F.map(v => Math.max(v, 0));
  }
}
