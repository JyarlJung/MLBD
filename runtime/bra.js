// The bra as a force on the breasts' state. d: the model's arrays; the covered points move by Jn q, so it needs nothing but the state.
import { SimdMLP } from "./simd.js";

// soft relu: 0, v^2 / 2w up to w, then v - w / 2; o = [value, slope]
export const relu2 = (v, w, o) => {
  if (v <= 0) (o[0] = 0), (o[1] = 0);
  else if (v < w) (o[0] = (v * v) / (2 * w)), (o[1] = v / w);
  else (o[0] = v - w / 2), (o[1] = 1);
};
// The lining's pressure per unit stiffness at penetration p; b.slope: its slope. b: { thick, stiff, stiffToe, contactToe, o }
export function lining(b, p) {
  const { o, contactToe: w } = b;
  if (p <= 0) return (b.slope = 0);
  let f = p, s = 1;
  if (w > 0) relu2(p, w, o), (f = o[0]), (s = o[1]);
  if (b.thick > 0 && p > b.thick) relu2(p - b.thick, b.stiffToe, o), (f += (b.stiff - 1) * o[0]), (s += (b.stiff - 1) * o[1]);
  b.slope = s;
  return f;
}

// A soft lining whose pressure stands for the lift and fades as the breast rises out of it, and every covered point hung on the chest:
// hold pushes up what is below its captured height, press pulls down what is above (0: a strapless cup), each with its damping
// against every motion of the point while it acts. Between the cups, where no lining lies, the lining's stiffness pushes up instead.
export class HoldBra {
  constructor(d, { lift, hold, press }) { // % of a breast's weight, kPa/m, kPa/m
    const n = (this.n = d.bra_pen.length), nq = (this.nq = d.bra_Jn.length / n), N = (this.N = d.hold_aw.length);
    const [pre, thick, stiff, stiffToe, contactToe, perLift] = d.bra_law, k = perLift * lift;
    Object.assign(this, { thick, stiff, stiffToe, contactToe, pull: d.bra_pull, Y: d.hold_Y, u0: d.hold_u0 });
    [this.toe, this.grip] = d.hold_law; // m; damping time / a step of the breast's own time
    this.pen0 = d.bra_pen.map(v => v + pre);
    this.kaw = d.bra_aw.map(v => v * k);
    this.up = d.hold_aw.map(v => v * hold * 1e3), this.down = d.hold_aw.map(v => v * press * 1e3), this.mid = d.hold_am.map(v => v * k);
    // rows: the lining's points along their normals, then the hung points' three directions
    const m = (this.m = n + 3 * N), J = new Float32Array(m * nq), W = new Float32Array(m * nq);
    J.set(d.bra_Jn), J.set(d.hold_J, n * nq);
    for (let i = 0; i < m; i++) for (let c = 0; c < nq; c++) W[c * m + i] = J[i * nq + c];
    this.toSkin = new SimdMLP([{ W: J, b: new Float32Array(m), m: nq }]);
    this.toState = new SimdMLP([{ W, b: new Float32Array(nq), m }]);
    (this.f = new Float64Array(m)), (this.Q = new Float64Array(nq)), (this.o = [0, 0]), (this.dq = new Float64Array(nq)), (this.move = new Float64Array(3 * N));
  }

  reset() {}

  // q, m: the state and the clavicles' turns (18 numbers) now; q1, m1: a step before -> Q, N per state unit
  force(q, m, q1, m1) {
    const { n, N, nq, pull, pen0, kaw, Y, u0, up, down, mid, f, o, toe, grip, dq, move, Q } = this, soft = v => (relu2(v, toe, o), o);
    for (let k = 0; k < nq; k++) dq[k] = q[k] - q1[k];
    const Jd = this.toSkin.run(dq);
    for (let i = 0; i < N; i++)
      for (let a = 0; a < 3; a++) {
        let s = Jd[n + 3 * i + a];
        for (let e = 0; e < 2; e++) for (let b = 0; b < 3; b++) s += Y[6 * i + 3 * e + b] * (m[9 * e + 3 * a + b] - m1[9 * e + 3 * a + b]);
        move[3 * i + a] = s;
      }
    const J = this.toSkin.run(q);
    for (let i = 0, b = 0; i < n; i++, b += 18) {
      let s = pen0[i] + J[i];
      for (let k = 0; k < 18; k++) s += pull[b + k] * m[k];
      f[i] = lining(this, s) * kaw[i];
    }
    for (let i = 0; i < N; i++) {
      let u = u0[i] + J[n + 3 * i];
      for (let e = 0; e < 2; e++) for (let b = 0; b < 3; b++) u += Y[6 * i + 3 * e + b] * m[9 * e + b];
      const was = u - move[3 * i]; // the damping goes by where the point was a step before
      let F = -(up[i] + mid[i]) * soft(-u)[0] + down[i] * soft(u)[0];
      const g = grip * (up[i] * soft(-was)[1] + down[i] * soft(was)[1]);
      const j = n + 3 * i;
      (f[j] = F + g * move[3 * i]), (f[j + 1] = g * move[3 * i + 1]), (f[j + 2] = g * move[3 * i + 2]);
    }
    const b = this.toState.run(f);
    for (let k = 0; k < nq; k++) Q[k] = -b[k];
    return Q;
  }
}
