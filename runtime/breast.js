// The runtime: chest motion in, moved vertices out. The dynamics carry the whole shape, there is no quasi-static network.
//   per fixed step (1/60 s)   delay layer (lag.js) -> input filter -> linear step q_lin = A q0 + B q-1 + S (inertia + gravity + bra) -> the bra's
//                             stabilisation -> (GPU) contact's answer -> + MLP(state, motion)
//   per frame                 state -> one coefficient per shape of a breast x the baked vectors, contact dent
// The state q: these numbers, left breast first. 0 = the mesh as it is, standing in the normal bra; without a bra it sags.
// Everything the step needs is in the chest's own frame.
// With useGpu() the step and the vertices are the GPU's (gpu.js); the clock and the filter stay here, update() is a promise. The contact
// is only there, solved on every vertex of the model's skin: without WebGPU the breasts move but nothing presses them.
import { Matrix4 } from "three";
import { HoldBra } from "./bra.js";
import { limitSide } from "./clavicle.js";
import { DynFilter } from "./filter.js";
import { MAX, STRIDE } from "./gpu/near.js";
import { DelayLayer } from "./lag.js";
import { linear, motion } from "./motion.js";
import { SimdMLP } from "./simd.js";

const I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], G = 9.81;
const CHANGE = 0.2; // s: one bra lets go while the next takes hold

// lift: % of a breast's weight; hold, press: kPa/m on what hangs below, stands above
export const braSettings = () => ({ on: true, lift: 40, hold: 10, press: 10 });

export class Breast {
  // parts: [{ position, normal (BufferAttributes), L: { idx, delta (in their space) }, R }]; turn { A, b, Ai }: the bake's; bra: settings (braSettings), read every step
  constructor(pkg, parts, { turn: { A, b, Ai } }, bra = braSettings()) {
    const { man, a } = (this.pkg = pkg);
    Object.assign(this, { h: man.h, K: man.modes, bra });
    this.net = new SimdMLP(["0", "2", "4"].map(i => ({ W: a[`dyn.${i}.weight`], b: a[`dyn.${i}.bias`], m: pkg.shape(`dyn.${i}.weight`)[1] })));
    this.prior = Object.fromEntries(["A", "B", "S", "G", "Gc", "Q0", "Gv"].map(k => [k, a[`prior.${k}`]]));
    this.filter = new DynFilter(man.filter);
    (this.lag = new DelayLayer(man.filter)), (this.lag.p.on = true);
    this.stand = [man.stand, man.stand.map((r, i) => r.map((v, j) => ((i === 2) !== (j === 2) ? -v : v)))]; // the clavicles, standing
    this.parts = parts.map(p => ({ ...p, rest: p.position.array.slice() }));
    this.fit = new Matrix4().set(...A[0], b[0], ...A[1], b[1], ...A[2], b[2], 0, 0, 0, 1); // chest -> cup
    this.scale = 1 / Math.cbrt(new Matrix4().set(...Ai[0], 0, ...Ai[1], 0, ...Ai[2], 0, 0, 0, 0, 1).determinant());
    (this.gpu = null), (this.watched = false), (this.seen = null); // watched: keep what the network of the last step took (x) and gave, layer by layer (y)
    this.B = new Float64Array(MAX * STRIDE);
    this.colliders = () => {}; // called once per frame: add()s what the host moves
    this.reset();
  }

  reset() { // the next update starts from the shape at rest in its pose
    const n = this.pkg.man.n_q;
    (this.q = new Float64Array(n)), (this.qm = new Float64Array(n)), (this.hist = []), (this.left = 0), (this.last = null), (this.n = 0), (this.settled = false), (this.alpha = 0);
    (this.worn = this.wear()), (this.old = null);
    this.lag.reset(), this.filter.reset();
  }

  // The chest's pose: R 3x3 rows (columns = up, front, left in the world), p. turns: the clavicles' rotations off the mesh's rest
  // in the chest frame [left, right]; the rest counts as standing
  update(dt, pose) {
    const { h } = this;
    this.n = 0;
    if (!this.settled) this.rest(pose);
    const from = this.last ?? pose, span = Math.min(dt, 0.1);
    this.colliders();
    const fixed = this.n;
    let t = Math.max(h - this.left, 0); // until the next step
    for (; t <= span + 1e-6; t += h) (this.n = fixed), this.step(between(from, pose, span ? t / span : 1));
    this.left = Math.max(h - (t - span), 0);
    (this.last = pose), (this.alpha = this.left / h);
    this.n = fixed;
    return this.draw();
  }

  useGpu(host) { this.gpu = host; } // null: the CPU

  rest(pose) {
    for (let i = 0; i < 3; i++) this.step(pose);
    if (this.gpu) return this.gpu.settle(), void (this.settled = true);
    for (let i = 0, d = 1; i < 90 && d > 1e-3; i++) {
      const q = this.q.slice();
      this.advance(this.hist.at(-1));
      d = Math.max(...q.map((v, k) => Math.abs(this.q[k] - v)));
    }
    this.settled = true;
  }

  // What the step takes from a pose: f the network's inputs of both breasts, each as the left one sees them; g gravity in the
  // chest's frame; pull the clavicles' turns from standing, minus 1
  inputs(pose) {
    const { man } = this.pkg, g = [0, 1, 2].map(i => -pose.R[1][i]), turns = (pose.turns ?? [I3, I3]).map((t, k) => limitSide(mul(t, this.stand[k]), man.clav, k === 1));
    const six = turns.map(d => [d[0][0], d[1][0], d[2][0], d[0][1], d[1][1], d[2][1]]);
    const norm = (rot, g) => [...rot.flatMap((r, k) => r.map((v, i) => (v - man.rot_mean[k][i]) / man.rot_std)), ...g];
    return {
      f: [...norm(six, g), ...norm([six[1], six[0]].map(r => r.map((v, i) => (i % 3 === 2 ? -v : v))), [g[0], g[1], -g[2]])],
      g: g.map(v => G * v),
      pull: turns.flatMap((t, k) => t.flatMap((r, i) => this.stand[k].map((s, j) => r[0] * s[0] + r[1] * s[1] + r[2] * s[2] - (i === j ? 1 : 0)))),
    };
  }

  step(pose) {
    const { h } = this, w = this.lag.step(pose, h), o = this.filter.step(w.R, w.p, h);
    this.advance({ ...this.inputs(pose), R: o.R, p: o.p, span: h });
  }

  advance(cur) { // one step with the filtered pose cur
    if (this.gpu) return this.gpu.record(cur);
    const { h, q, qm, hist, pkg: { a, man } } = this;
    if (hist.length === 2) {
      const [Fm, F0] = hist, m = motion(cur, F0, Fm, h, { g0: man.g0 });
      const lin = this.hold(linear(this.prior, q, qm, m, this.support(cur.pull)));
      const dn = this.net.run([...q, ...qm, ...lin, ...m.kin, ...cur.f, ...F0.f, ...Fm.f]), r = a.q_range, n = q.length;
      if (this.watched) this.seen = this.net;
      qm.set(q);
      for (let i = 0; i < n; i++) q[i] = Math.min(Math.max(lin[i] + dn[i], r[i]), r[n + i]);
    }
    hist.push(cur);
    if (hist.length > 2) hist.shift();
  }

  // ---- the bra: its force at the old state, then its stabilisation of the step's move ----
  wear() { // the settings' bra: the baked level nearest to them
    const { lifts } = this.pkg.man.bra, { on, lift, hold, press } = this.bra;
    const near = (a, v) => a.reduce((b, x, i) => (Math.abs(Math.log(x / v)) < Math.abs(Math.log(a[b] / v)) ? i : b), 0), level = on ? near(lifts, lift) : -1;
    const key = on ? `${lift} ${hold} ${press}` : "";
    if (key === this.worn?.key) return this.worn;
    return { level, key, lift, hold, press, bra: on ? new HoldBra(this.pkg.a, { lift, hold, press }) : null };
  }

  fade() { // one step of a change of bras -> the share of the worn one, the rest is the old one's
    const now = this.wear();
    if (now !== this.worn) (this.old = this.worn), (this.worn = now), (this.change = 0);
    if (this.old && (this.change += this.h / CHANGE) > 1 - 1e-6) this.old = null;
    const c = this.change;
    return (this.ease = this.old ? c * c * (3 - 2 * c) : 1);
  }

  support(pull) { // N per state unit, or null without a bra
    const e = this.fade(), { worn, old, q, qm } = this, was = this.hist.at(-1).pull, Q = worn.bra?.force(q, pull, qm, was);
    if (!old) return Q;
    const Q0 = old.bra?.force(q, pull, qm, was);
    return q.map((_, k) => e * (Q?.[k] ?? 0) + (1 - e) * (Q0?.[k] ?? 0));
  }

  hold(lin) {
    const { q, worn, old, ease: e, pkg: { a: { P } } } = this, n = q.length, by = level => (level < 0 ? lin : q.map((v, i) => { let s = v; for (let j = 0, o = (level * n + i) * n; j < n; j++) s += P[o + j] * (lin[j] - q[j]); return s; }));
    const x = by(worn.level);
    return old ? by(old.level).map((v, k) => v + e * (x[k] - v)) : x;
  }

  get shown() { // the displayed state off the mesh's own
    const { q, qm, alpha, pkg: { a: { q_off } } } = this;
    return q.map((v, i) => qm[i] + alpha * (v - qm[i]) - q_off[i]);
  }

  draw() { // the state between the last two steps onto the vertices
    if (this.gpu) return this.gpu.frame();
    const { K, shown } = this, c = { L: shown.subarray(0, K), R: shown.subarray(K) };
    for (const p of this.parts) {
      const x = p.position.array;
      for (const s of ["L", "R"]) for (const i of p[s].idx) for (let e = 3 * i; e < 3 * i + 3; e++) x[e] = p.rest[e];
      for (const s of ["L", "R"]) {
        const { idx, delta } = p[s], n = idx.length;
        for (let t = 0, o = 0; t < K; t++) for (let v = 0, w = c[s][t]; v < n; v++, o += 3) { const e = 3 * idx[v]; (x[e] += w * delta[o]), (x[e + 1] += w * delta[o + 1]), (x[e + 2] += w * delta[o + 2]); }
      }
      p.position.needsUpdate = true;
    }
  }

  // ---- colliders, cup frame: rounded boxes (gpu/near.js) ----
  add(p, r, h = [0, 0, 0], X = [1, 0, 0], Y = [0, 1, 0], k = 5e6) { // -> its number
    if (this.n < MAX) this.B.set([...p, r, ...X, ...Y, ...h, 0, k, 0], STRIDE * this.n++);
    return this.n - 1;
  }
}

function between(a, b, t) { // two poses; the rotation along its rows, made orthonormal again: they are one frame apart
  const mix = (x, y) => x + t * (y - x), up = [0, 1, 2].map(i => mix(a.R[i][0], b.R[i][0])), fr = [0, 1, 2].map(i => mix(a.R[i][1], b.R[i][1]));
  const l = Math.hypot(...up), u = up.map(v => v / l), d = u[0] * fr[0] + u[1] * fr[1] + u[2] * fr[2], f = fr.map((v, i) => v - d * u[i]), m = Math.hypot(...f), g = f.map(v => v / m);
  const s = [u[1] * g[2] - u[2] * g[1], u[2] * g[0] - u[0] * g[2], u[0] * g[1] - u[1] * g[0]];
  return { R: [0, 1, 2].map(i => [u[i], g[i], s[i]]), p: a.p.map((v, i) => mix(v, b.p[i])), turns: b.turns };
}
const mul = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
