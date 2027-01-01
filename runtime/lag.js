// The delay layer: a lagged chest frame follows the chest through a spring (hz) and a damper (zeta), 2 substeps per step, position
// and rotation. The damper acts on the velocity relative to the body's travel (its velocity through a low-pass at trav Hz): at the
// rhythm of steps a plain low-pass without gain, and steady travel or turning leaves no offset. The offset is scaled per axis of the
// chest frame, axes [up, front, side], rotAxes [twist, roll, nod] on the rotation vector, and has no upper limit: a limit jerks the
// frame when it is reached. The networks run in a frame "mix" of the way from the chest to the lagged one: a softer jiggle.
export class DelayLayer {
  constructor(cut = null) { // cut: { tel, v_tel } of the input filter: a jump of the body beyond both carries the lagged frame along
    this.p = { on: false, hz: 3.5, zeta: 0.5, trav: 1, mix: 0.5, axes: [1, 0, 0], rotAxes: [0, 0, 0] };
    this.cut = cut;
    this.alpha = 0; // display position between the last two steps
    this.reset();
  }

  reset() {
    this.state = null; // lagged frame p, v, R, w; the body's last frame pp, pR, its last velocity vb and travel velocities vt, wt
    this.last = [null, null]; // offsets at the last two steps { e: rotation vector, t } (chest frame)
  }

  shift(d) { // the world moved by d: the body's history too
    const s = this.state, by = p => p.map((v, i) => v + d[i]);
    if (s) (s.p = by(s.p)), (s.pp = by(s.pp));
  }

  // One step of h seconds toward the frame cur { R 3x3 rows (columns = up, front, side in the world), p, sc: its scale, ... } ->
  // the networks' frame, cur's other fields kept
  step(cur, h) {
    const L = this.p;
    if (!L.on) return cur;
    const w0 = 2 * Math.PI * L.hz, c = 2 * L.zeta * w0, n = 2, dt = h / n, a = 1 - Math.exp(-2 * Math.PI * L.trav * h), sc = cur.sc ?? 1;
    const s = (this.state ??= { p: cur.p.slice(), v: [0, 0, 0], R: copy(cur.R), w: [0, 0, 0], pp: cur.p.slice(), pR: copy(cur.R), vb: null, vt: null, wt: null });
    let vb = sub(cur.p, s.pp).map(x => x / h);
    if (s.vb && this.cut && Math.hypot(...vb) > this.cut.v_tel && Math.hypot(...sub(vb, s.vb)) / h > this.cut.tel) this.shift(sub(vb, s.vb).map(x => x * h)), (vb = s.vb);
    const wb = logR(mulT(s.pR, cur.R)).map(x => x / h); // body velocity, angular velocity (body frame)
    s.vt = s.vt ? s.vt.map((x, i) => x + a * (vb[i] - x)) : vb;
    s.wt = s.wt ? s.wt.map((x, i) => x + a * (wb[i] - x)) : wb;
    for (let k = 0; k < n; k++) {
      for (let i = 0; i < 3; i++) (s.v[i] += dt * (w0 * w0 * (cur.p[i] - s.p[i]) + c * (s.vt[i] - s.v[i]))), (s.p[i] += dt * s.v[i]);
      const D = mulT(s.R, cur.R), e = logR(D); // cur.R = R~ exp(e)
      const wr = [0, 1, 2].map(i => D[i][0] * s.wt[0] + D[i][1] * s.wt[1] + D[i][2] * s.wt[2]); // travel angular velocity in the lagged frame
      for (let i = 0; i < 3; i++) s.w[i] += dt * (w0 * w0 * e[i] + c * (wr[i] - s.w[i]));
      s.R = mul(s.R, expR(s.w.map(x => x * dt)));
    }
    (s.pp = cur.p.slice()), (s.pR = copy(cur.R)), (s.vb = vb);
    const d = sub(s.p, cur.p), t = [0, 1, 2].map(j => (L.axes[j] * (cur.R[0][j] * d[0] + cur.R[1][j] * d[1] + cur.R[2][j] * d[2])) / sc);
    const e = logR(mulT(cur.R, s.R)).map((x, j) => L.rotAxes[j] * x);
    this.last = [this.last[1], { e, t }];
    const tw = [0, 1, 2].map(i => sc * (cur.R[i][0] * t[0] + cur.R[i][1] * t[1] + cur.R[i][2] * t[2])); // the scaled offset in the world
    return { ...cur, R: mul(cur.R, expR(e.map(x => x * L.mix))), p: cur.p.map((x, i) => x + L.mix * tw[i]) };
  }

  // The offset in the chest frame { R, t } between the last two steps, k x as large (to look at); null while off or before the first step
  offset(k = 1) {
    const [L0, L1] = this.last, mix = (x, y) => y.map((v, i) => k * (x[i] + this.alpha * (v - x[i])));
    return this.p.on && L1 ? { R: expR(mix((L0 ?? L1).e, L1.e)), t: mix((L0 ?? L1).t, L1.t) } : null;
  }
}

const copy = R => R.map(r => r.slice()), sub = (a, b) => a.map((v, i) => v - b[i]);
const mul = (A, B) => [0, 1, 2].map(i => [0, 1, 2].map(j => A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j]));
const mulT = (A, B) => [0, 1, 2].map(i => [0, 1, 2].map(j => A[0][i] * B[0][j] + A[1][i] * B[1][j] + A[2][i] * B[2][j])); // A^T B
function expR(e) {
  const th = Math.hypot(...e), [x, y, z] = e, a = th > 1e-8 ? Math.sin(th) / th : 1, b = th > 1e-8 ? (1 - Math.cos(th)) / (th * th) : 0.5;
  const K = [[0, -z, y], [z, 0, -x], [-y, x, 0]], K2 = mul(K, K);
  return [0, 1, 2].map(i => [0, 1, 2].map(j => (i === j ? 1 : 0) + a * K[i][j] + b * K2[i][j]));
}
function logR(R) {
  const c = Math.min(Math.max((R[0][0] + R[1][1] + R[2][2] - 1) / 2, -1), 1), th = Math.acos(c), k = th > 1e-6 ? th / (2 * Math.sin(th)) : 0.5;
  return [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]].map(v => v * k);
}
