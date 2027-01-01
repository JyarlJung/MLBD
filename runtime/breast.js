// The runtime: chest motion in, moved vertices out. The dynamics carry the whole shape, there is no quasi-static network.
//   per fixed step (1/60 s)   delay layer (lag.js) -> input filter -> linear step q_lin = A q0 + B q-1 + S (inertia + gravity + bra) -> the bra's
//                             stabilisation -> the contact's answer (contact.js) -> + MLP(state, motion)
//   per frame                 state -> the moves of the model's own skin and the dents in it (nodes.js) -> the page's vertices (feedback.js)
// The state q: these numbers, left breast first. 0 = the mesh as it is, standing in the normal bra; without a bra it sags.
// Everything the step needs is in the chest's own frame. The CPU does it all but the vertices, and nothing waits for the GPU.
import { Matrix4 } from "three";
import { limitSide } from "./clavicle.js";
import { DynFilter } from "./filter.js";
import { DelayLayer } from "./lag.js";
import { linear, motion } from "./motion.js";
import { MAX, STRIDE } from "./near.js";
import { Nodes } from "./nodes.js";
import { fitted } from "./shape.js";
import { SimdMLP } from "./simd.js";

const I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], G = 9.81;
const CHANGE = 0.2; // s: one bra lets go while the next takes hold

// lift: % of a breast's weight; hold, press: kPa/m on what hangs below, stands above; shape: the cup's, of a model that takes any (shape.js)
const HOLD = { hold: 5, press: 5 };
export const braSettings = () => ({ on: true, lift: 40, ...HOLD, shape: null });
export const usualBra = pkg => ({ ...pkg.man.bra.worn, ...HOLD }); // what the pages put on: the lift the model stands in, held more loosely than the bra it was tuned with (worn), which the contact keeps

export class Breast {
  // turn { A, b, Ai }: the bake's; bra: settings (braSettings), read every step; made: the character's own nodes (nodes.js), if any
  constructor(pkg, { turn: { A, b, Ai } }, bra = braSettings(), made = null) {
    const { man, a } = (this.pkg = pkg);
    Object.assign(this, { h: man.h, K: man.modes, bra });
    this.net = new SimdMLP(["0", "2", "4"].map(i => ({ W: a[`dyn.${i}.weight`], b: a[`dyn.${i}.bias`], m: pkg.shape(`dyn.${i}.weight`)[1] })));
    this.prior = Object.fromEntries(["A", "B", "S", "G", "Gc", "Q0", "Gv"].map(k => [k, a[`prior.${k}`]]));
    this.filter = new DynFilter(man.filter);
    (this.lag = new DelayLayer(man.filter)), (this.lag.p.on = true);
    this.stand = [man.stand, man.stand.map((r, i) => r.map((v, j) => ((i === 2) !== (j === 2) ? -v : v)))]; // the clavicles, standing
    (this.nodes = new Nodes(pkg, made)), (this.contact = null), (this.page = null); // Contact, Feedback: the host's to add
    this.fit = new Matrix4().set(...A[0], b[0], ...A[1], b[1], ...A[2], b[2], 0, 0, 0, 1); // chest -> cup
    this.scale = 1 / Math.cbrt(new Matrix4().set(...Ai[0], 0, ...Ai[1], 0, ...Ai[2], 0, 0, 0, 0, 1).determinant());
    (this.watched = false), (this.seen = null); // watched: keep what the network of the last step took (x) and gave, layer by layer (y)
    this.B = new Float64Array(MAX * STRIDE);
    this.own = () => {}; // called once per frame with the pose: add()s the character's own arms (arms: how many). At rest the breasts already give way to them
    this.colliders = () => {}; // called once per frame, after it: add()s what the host moves
    // gain: the inertia's scale (> 1 is past the training). slow: the breasts' own time, slower than the body's (the trained step h
    // is made every h / slow s of the body, each seeing the body's true accelerations). speed: the body's time per update's dt
    // (the playback rate, when the motion itself is to be slower; 1: dt is the body's own time, a slowed replay of the same motion)
    Object.assign(this, { gain: 1, slow: 1, speed: 1 });
    this.reset();
  }

  reset() { // the next update starts from the shape at rest in its pose
    const n = this.pkg.man.n_q;
    (this.q = new Float64Array(n)), (this.qm = new Float64Array(n)), (this.hist = []), (this.left = 0), (this.last = null), (this.n = this.arms = 0), (this.settled = false), (this.alpha = 0);
    (this.worn = this.wear()), (this.old = null);
    this.lag.reset(), this.filter.reset();
  }

  // The chest's pose: R 3x3 rows (columns = up, front, left in the world), p. turns: the clavicles' rotations off the mesh's rest
  // in the chest frame [left, right]; the rest counts as standing. toCup: the world -> the cup frame, for the contact
  update(dt, pose) {
    const { contact } = this, b = this.h / this.slow; // b: s of the body from one step to the next
    (this.n = this.arms = 0), contact?.frame(null, this.B, 0);
    this.own(pose), (this.arms = this.n);
    if (!this.settled) contact?.frame(pose.toCup, this.B, this.n, this.arms), this.rest(pose), contact?.frame(null, this.B, 0);
    const from = this.last ?? pose, span = Math.min(dt / this.speed, 0.1);
    this.colliders(), contact?.frame(pose.toCup, this.B, this.n, this.arms);
    let t = Math.max(b - Math.min(this.left, b), 0); // until the next step (left: since the last one)
    for (; t <= span + 1e-6; t += b) this.step(between(from, pose, span ? t / span : 1), b);
    this.left = Math.max(b - (t - span), 0);
    (this.last = pose), (this.alpha = this.left / b);
    this.page?.write(this.nodes.shape(this.shown, contact)); // the state between the last two steps
  }

  rest(pose) {
    for (let i = 0; i < 3; i++) this.step(pose);
    for (let i = 0, d = 1; i < 90 && d > 1e-3; i++) {
      const q = this.q.slice();
      this.advance(this.hist.at(-1));
      d = Math.max(...q.map((v, k) => Math.abs(this.q[k] - v)));
    }
    this.settled = true;
  }

  standing(w) { // the state that hangs still in an upright chest in the bra w (wear()), off the mesh's own. What moves now is not touched
    const n = this.q.length, R = [[0, 0, 1], [1, 0, 0], [0, 1, 0]], p = [0, 0, 0]; // up is up
    const b = Object.assign(Object.create(this), { worn: w, old: null, fade: () => 1, q: new Float64Array(n), qm: new Float64Array(n), hist: [], contact: null, watched: false }), cur = { ...b.inputs({ R, p }), R, p, span: b.h };
    for (let i = 0, d = 1; i < 120 && d > 3e-4; i++) { const was = b.q.slice(); b.advance(cur); if (i > 5) d = Math.max(...was.map((v, k) => Math.abs(b.q[k] - v))); }
    if (w.bra) w.bra.q = null; // it kept its last call's
    return b.q.map((v, i) => v - this.pkg.a.q_off[i]);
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

  step(pose, b = this.h) { // b: s of the body since the last step
    const w = this.lag.step(pose, b), o = this.filter.step(w.R, w.p, b);
    this.advance({ ...this.inputs(pose), R: o.R, p: o.p, span: b });
  }

  advance(cur) { // one step with the filtered pose cur
    const { h, q, qm, hist, pkg: { a, man } } = this;
    if (hist.length === 2) {
      const [Fm, F0] = hist, m = motion(cur, F0, Fm, h, { g0: man.g0, gain: this.gain });
      const lin = this.hold(linear(this.prior, q, qm, m, this.support(cur.pull)));
      this.contact?.step(lin);
      const dn = this.net.run([...q, ...qm, ...lin, ...m.kin, ...cur.f, ...F0.f, ...Fm.f]), r = a.q_range, n = q.length;
      if (this.watched) this.seen = this.net;
      qm.set(q);
      for (let i = 0; i < n; i++) q[i] = Math.min(Math.max(lin[i] + dn[i], r[i]), r[n + i]);
    }
    hist.push(cur);
    if (hist.length > 2) hist.shift();
  }

  // ---- the bra: its force at the old state, then its stabilisation of the step's move ----
  wear() { // the settings' bra
    const { on, lift, hold, press } = this.bra, shape = this.pkg.man.shape ? this.bra.shape ?? null : null;
    const key = on ? `${lift} ${hold} ${press}${shape ? ` ${Object.values(shape).join(" ")}` : ""}` : "";
    if (key === this.worn?.key || key === this.refused) return this.worn;
    this.refused = null;
    if (!on) return { key, bra: null };
    let own = fitted(this.pkg, { lift, hold, press, shape }, this.prior.S);
    if (own.refused && ((this.refused = key), this.worn)) return this.worn; // no such garment: the last one stays
    if (own.refused) own = fitted(this.pkg, { lift, hold, press, shape: null }, this.prior.S);
    return { key, ...own };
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
    const { q, worn, old, ease: e } = this, n = q.length, by = ({ P }) => (!P ? lin : q.map((v, i) => { let s = v; for (let j = 0, o = i * n; j < n; j++) s += P[o + j] * (lin[j] - q[j]); return s; }));
    const x = by(worn);
    return old ? by(old).map((v, k) => v + e * (x[k] - v)) : x;
  }

  get shown() { // the displayed state off the mesh's own
    const { q, qm, alpha, pkg: { a: { q_off } } } = this;
    return q.map((v, i) => qm[i] + alpha * (v - qm[i]) - q_off[i]);
  }

  // ---- colliders, cup frame: rounded boxes (near.js) ----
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
