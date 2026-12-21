// The runtime: chest motion in, moved vertices out.
//   per fixed step (1/60 s)   input filter -> linear step q_lin = A q0 + B q-1 + S f -> contact's answer -> + MLP(state, motion)
//   per frame                 quasi-static MLP (clavicles, gravity) + state -> 49 coefficients per breast x the baked vectors, contact dent
// The state q: 48 numbers per breast, left first. Everything the step needs is in the chest's own frame.
import { Group, Matrix4, Vector3 } from "three";
import { Balls, CORE, TAIL, ballSettings } from "./balls.js";
import { limitSide } from "./clavicle.js";
import { MAX, STRIDE, Contact } from "./contact.js";
import { DynFilter } from "./filter.js";
import { SimdMLP } from "./simd.js";

const I6 = [1, 0, 0, 0, 1, 0], I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], G = 9.81;

export class Breast {
  // parts: [{ position (BufferAttribute, chest frame), L: { idx, delta }, R, dent: { K, idx, ids, w } }], points: the contact
  // points and fit { A, b, Ai } of the bake
  constructor(pkg, parts, points, { A, b, Ai }) {
    const { man, a } = (this.pkg = pkg), nets = (name, ids) => ids.map(i => ({ W: a[`${name}.${i}.weight`], b: a[`${name}.${i}.bias`], m: pkg.shape(`${name}.${i}.weight`)[1] }));
    this.h = man.h;
    this.net = new SimdMLP(nets("dyn", ["0", "2", "4"]));
    this.still = new SimdMLP(nets("morph", ["l0", "l2", "l4"]));
    this.prior = Object.fromEntries(["A", "B", "S", "G", "Gc"].map(k => [k, a[`prior.${k}`]]));
    this.filter = new DynFilter(man.filter);
    this.K = man.targets + man.modes;
    this.parts = parts.map(p => ({ ...p, rest: p.position.array.slice() }));
    this.contact = new Contact(a, this.prior.S, parts.map(p => ({ ...p.dent, attr: p.position, B: Float32Array.from({ length: 9 * p.dent.idx.length }, (_, i) => Ai[((i % 9) / 3) | 0][i % 3]) })));
    this.contact.base.set(points); // the torso is rigid here: the points stay in the chest frame
    this.fit = new Matrix4().set(...A[0], b[0], ...A[1], b[1], ...A[2], b[2], 0, 0, 0, 1); // chest -> cup
    this.scale = 1 / Math.cbrt(new Matrix4().set(...Ai[0], 0, ...Ai[1], 0, ...Ai[2], 0, 0, 0, 0, 1).determinant());
    this.balls = new Balls(ballSettings());
    this.view = new Group().add(this.balls.group);
    this.toCup = new Matrix4();
    this.B = new Float64Array(MAX * STRIDE);
    this.support = true; // false: without the standing support (the force of a bra at rest) the model was trained with
    this.colliders = () => {}; // called once per frame: add()s what the host moves
    this.reset();
  }

  reset() {
    const n = this.pkg.man.n_q;
    (this.q = new Float64Array(n)), (this.qm = new Float64Array(n)), (this.hist = []), (this.left = 0), (this.last = null), (this.n = 0);
    this.filter.reset(), this.contact.reset(), this.balls.clear();
  }

  // The chest's pose: R 3x3 rows (columns = up, front, left in the world), p. turns: the clavicles' rotations off their rest in
  // the chest frame [left, right]
  update(dt, pose, toWorld) {
    const { h } = this, from = this.last ?? pose, span = Math.min(dt, 0.1);
    this.toCup.copy(toWorld).invert().premultiply(this.fit);
    this.n = 0;
    this.colliders();
    const fixed = this.n;
    let t = h - this.left; // until the next step
    for (; t <= span + 1e-9; t += h) (this.n = fixed), this.step(between(from, pose, span ? t / span : 1));
    this.left = Math.max(h - (t - span), 0);
    (this.last = pose), (this.alpha = this.left / h);
    this.n = fixed;
    this.draw(pose, dt);
  }

  inputs(pose) { // the networks' normalised pose inputs of both breasts, each as the left one sees them
    const { man } = this.pkg, g = [0, 1, 2].map(i => -pose.R[1][i]), turns = pose.turns ?? [I3, I3];
    const six = turns.map((t, k) => { const d = limitSide(t, man.clav, k === 1); return [d[0][0], d[1][0], d[2][0], d[0][1], d[1][1], d[2][1]]; });
    const norm = (rot, g) => [...rot.flatMap((r, k) => r.map((v, i) => (v - man.rot_mean[k][i]) / man.rot_std)), ...g];
    return { L: norm(six, g), R: norm([six[1], six[0]].map(r => r.map((v, i) => (i % 3 === 2 ? -v : v))), [g[0], g[1], -g[2]]) };
  }

  coefficients(x) { // [1 (the mean), 24 quasi-static coefficients], clamped to the training range
    const { coef_min: lo, coef_max: hi } = this.pkg.man;
    return [1, ...Array.from(this.still.run(x), (v, t) => Math.min(Math.max(v, lo[t]), hi[t]))];
  }

  asState(f) { // the quasi-static shape as a state, for the contact
    const { Cq } = this.pkg.a, n = this.q.length, out = new Float64Array(n);
    [...this.coefficients(f.L), ...this.coefficients(f.R)].forEach((c, t) => { for (let k = 0, o = t * n; k < n; k++) out[k] += c * Cq[o + k]; });
    return out;
  }

  step(pose) {
    const { h, q, qm, hist, contact, balls, pkg: { a } } = this, f = this.inputs(pose), o = this.filter.step(pose.R, pose.p, h), cur = { R: o.R, p: o.p, f: [...f.L, ...f.R] };
    if (hist.length === 2) {
      const [Fm, F0] = hist, R1 = cur.R, acc = [0, 1, 2].map(i => (cur.p[i] - 2 * F0.p[i] + Fm.p[i]) / (h * h));
      const along = [0, 1, 2].map(k => (R1[0][k] * acc[0] + R1[1][k] * acc[1] + R1[2][k] * acc[2]) / G);
      const turn = (R, k) => { // (R1^T R) columns 0, 1 minus identity, / (10 k h)
        const r = (i, j) => R1[0][i] * R[0][j] + R1[1][i] * R[1][j] + R1[2][i] * R[2][j];
        return [r(0, 0), r(1, 0), r(2, 0), r(0, 1), r(1, 1), r(2, 1)].map((v, i) => (v - I6[i]) / (10 * k * h));
      };
      const lin = this.linear(R1, F0.R, Fm.R, acc), fixed = this.n, still = this.asState(f), at = lin.map((v, k) => v + still[k]), free = balls.list.length;
      if (free) contact.place(at), balls.before(h, contact, this.toCup, this.scale, this.ball);
      const dq = contact.press(free ? null : at, this.B, this.n);
      if (free) balls.after(h, contact), (this.n = fixed);
      if (dq) for (let k = 0; k < lin.length; k++) lin[k] += dq[k];
      const dn = this.net.run([...q, ...qm, ...lin, ...along, ...turn(F0.R, 1), ...turn(Fm.R, 2), ...cur.f, ...F0.f, ...Fm.f]), r = a.q_range, n = q.length;
      qm.set(q);
      for (let i = 0; i < n; i++) q[i] = Math.min(Math.max(lin[i] + dn[i], r[i]), r[n + i]);
    }
    hist.push(cur);
    if (hist.length > 2) hist.shift();
  }

  linear(R1, R0, Rm, acc) { // the linear step under the chest's rigid acceleration
    const { h, q, qm, prior: { A, B, S, G, Gc }, support, pkg: { a: { Qbare } } } = this, n = q.length, D = new Float64Array(9), f = new Float64Array(n), out = new Float64Array(n);
    for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) {
      let s0 = 0, sm = 0;
      for (let i = 0; i < 3; i++) (s0 += R0[i][a] * R1[i][b]), (sm += Rm[i][a] * R1[i][b]);
      D[3 * a + b] = ((a === b ? 1 : 0) - 2 * s0 + sm) / (h * h);
    }
    const c = [0, 1, 2].map(b => R1[0][b] * acc[0] + R1[1][b] * acc[1] + R1[2][b] * acc[2]);
    for (let k = 0; k < n; k++) {
      let s = support ? 0 : Qbare[k];
      for (let ab = 0; ab < 9; ab++) s += D[ab] * G[ab * n + k];
      for (let b = 0; b < 3; b++) s += c[b] * Gc[b * n + k];
      f[k] = s;
    }
    for (let i = 0, o = 0; i < n; i++, o += n) { let s = 0; for (let j = 0; j < n; j++) s += A[o + j] * q[j] + B[o + j] * qm[j] + S[o + j] * f[j]; out[i] = s; }
    return out;
  }

  draw(pose, dt) { // the state between the last two steps onto the vertices
    const { q, qm, alpha, K, contact, pkg: { man, a: { T } } } = this, half = q.length / 2, N = man.n_morph + man.modes, f = this.inputs(pose);
    const shown = q.map((v, i) => qm[i] + alpha * (v - qm[i])), c = {};
    ["L", "R"].forEach((side, s) => {
      const w = new Float64Array(K);
      w.set(this.coefficients(f[side]));
      for (let i = 0; i < half; i++) for (let j = 0, x = shown[s * half + i]; j < N; j++) w[1 + j] += x * T[N * i + j] * man.scale[j];
      c[side] = w;
    });
    for (const p of this.parts) {
      const x = p.position.array;
      for (const s of ["L", "R"]) for (const i of p[s].idx) for (let e = 3 * i; e < 3 * i + 3; e++) x[e] = p.rest[e];
      for (const s of ["L", "R"]) {
        const { idx, delta } = p[s], n = idx.length;
        for (let t = 0, o = 0; t < K; t++) for (let v = 0, w = c[s][t]; v < n; v++, o += 3) { const e = 3 * idx[v]; (x[e] += w * delta[o]), (x[e + 1] += w * delta[o + 1]), (x[e + 2] += w * delta[o + 2]); }
      }
      p.position.needsUpdate = true;
    }
    this.balls.show(alpha, this.toCup, this.scale, this.ball);
    const still = this.asState(f);
    contact.dent(shown.map((v, k) => v + still[k]), this.B, this.n, dt);
    (this.shown = shown), (this.coef = c);
  }

  // ---- colliders, cup frame: rounded boxes (contact.js) ----
  add(p, r, h = [0, 0, 0], X = [1, 0, 0], Y = [0, 1, 0], k = 5e6, give = 0, core = 1) { // -> its number
    if (this.n < MAX) this.B.set([...p, r, ...X, ...Y, ...h, core, k, give], STRIDE * this.n++);
    return this.n - 1;
  }

  ball = (p, r, k, give, D) => { // with a tail out of the body (D): the skin cannot be behind it, however deep it goes
    const c = Math.abs(D[0]) < 0.6 ? 0 : 1, Y = [0, 1, 2].map(i => (i === c ? 1 : 0) - D[c] * D[i]), l = Math.hypot(...Y);
    return this.add(p.map((v, i) => v + TAIL * D[i]), r, [TAIL, 0, 0], D, Y.map(v => v / l), k, give, CORE * r);
  };

  // How far along a ray (world) the breasts' surface is: at the contact points it passes, else level with the chest
  aim(eye, dir, chest) {
    const { base: S, N } = this.contact, o = eye.clone().applyMatrix4(this.toCup), d = dir.clone().transformDirection(this.toCup);
    let best = Infinity;
    for (let i = 0; i < 3 * N; i += 3) { const x = S[i] - o.x, y = S[i + 1] - o.y, z = S[i + 2] - o.z, t = x * d.x + y * d.y + z * d.z; if (x * x + y * y + z * z - t * t < 1e-4) best = Math.min(best, t); }
    return best < Infinity ? best / this.scale : Math.max(new Vector3().copy(chest).sub(eye).dot(dir), 0.3);
  }
}

function between(a, b, t) { // two poses; the rotation along its rows, made orthonormal again: they are one frame apart
  const mix = (x, y) => x + t * (y - x), up = [0, 1, 2].map(i => mix(a.R[i][0], b.R[i][0])), fr = [0, 1, 2].map(i => mix(a.R[i][1], b.R[i][1]));
  const l = Math.hypot(...up), u = up.map(v => v / l), d = u[0] * fr[0] + u[1] * fr[1] + u[2] * fr[2], f = fr.map((v, i) => v - d * u[i]), m = Math.hypot(...f), g = f.map(v => v / m);
  const s = [u[1] * g[2] - u[2] * g[1], u[2] * g[0] - u[0] * g[2], u[0] * g[1] - u[1] * g[0]];
  return { R: [0, 1, 2].map(i => [u[i], g[i], s[i]]), p: a.p.map((v, i) => mix(v, b.p[i])), turns: b.turns };
}
