// Causal input filter of the dynamics, the same as in training: teleport cut (more than tel acceleration and v_tel speed: the
// jump goes into an offset) and one soft knee (identity up to knee, tanh toward cap) on the rigid acceleration of the breast's
// points, a + alpha x r + w x (w x r), through a PD tracking loop. The parameters come with the model.

export class DynFilter {
  constructor(p) {
    Object.assign(this, p); // h, knee, cap, aknee, acap, tel, atel, v_tel, w_tel, kp, kd (+ points: combined mode)
    this.points = p.points || null;
    this.reset();
  }

  reset() {
    this.n = 0;
    this.off = [0, 0, 0];
    this.C = eye();
    this.pc = this.pc1 = this.Rc = this.Rc1 = null;
    this.pf = this.vf = this.Rf = this.wf = null;
    this.cuts = this.sat = 0;
  }

  // The world moved by d (a loop unwrapped): the filter's positions with it
  shift(d) {
    for (const k of ["pc", "pc1", "pf"]) if (this[k]) this[k] = add(this[k], d);
    this.off = sub(this.off, d);
  }

  // The time between steps changed: the last but one frame moves, so the velocity stays
  respace(h) {
    if (this.n >= 2) {
      const k = h / this.h;
      this.pc1 = sub(this.pc, scale(sub(this.pc, this.pc1), k));
      this.Rc1 = mul(expm(scale(rotvec(mul(this.Rc, transpose(this.Rc1))), -k)), this.Rc);
    }
    this.h = h;
  }

  step(R, p, h0 = this.h) { // R row-major 3x3, p [3], h0: s since the last step -> { R, p, C } filtered
    if (h0 !== this.h) this.respace(h0);
    const h = this.h;
    if (this.n === 0) {
      this.pc = this.pf = p.slice();
      this.Rc = this.Rf = R.map(r => r.slice());
      this.vf = [0, 0, 0], this.wf = [0, 0, 0];
      this.n = 1;
      return this.out();
    }
    let pc = sub(p, this.off), Rc = mul(this.C, R);
    if (this.n >= 2) {
      const a = scale(add(sub(pc, scale(this.pc, 2)), this.pc1), 1 / (h * h));
      if (norm(a) > this.tel && norm(sub(pc, this.pc)) / h > this.v_tel) {
        const want = add(this.pc, sub(this.pc, this.pc1));
        this.off = add(this.off, sub(pc, want));
        pc = want;
        this.cuts++;
      }
      const w0 = scale(rotvec(mul(this.Rc, transpose(this.Rc1))), 1 / h);
      const w1 = scale(rotvec(mul(Rc, transpose(this.Rc))), 1 / h);
      if (norm(sub(w1, w0)) / h > this.atel && norm(w1) > this.w_tel) {
        const want = mul(expm(scale(w0, h)), this.Rc);
        this.C = mul(want, transpose(R));
        Rc = want;
        this.cuts++;
      }
    }
    const v = scale(sub(pc, this.pc), 1 / h);
    const w = scale(rotvec(mul(Rc, transpose(this.Rc))), 1 / h);
    if (this.n === 1) {
      this.vf = v.slice(), this.wf = w.slice();
      this.pc1 = this.pc, this.pc = pc, this.Rc1 = this.Rc, this.Rc = Rc;
      this.pf = pc.slice(), this.Rf = Rc.map(r => r.slice());
      this.n = 2;
      if (this.points) { // combined: limit the start spin, the excess rotation into C
        const m = this.pointAcc([0, 0, 0], [0, 0, 0], this.wf, this.Rf);
        if (m > this.knee) {
          this.wf = scale(this.wf, Math.sqrt(curve(m, this.knee, this.cap) / m));
          this.Rf = mul(expm(scale(this.wf, h)), this.Rc1);
          this.C = mul(this.Rf, transpose(R));
          this.Rc = this.Rf.map(r => r.slice());
          this.sat++;
        }
      }
      return this.out();
    }
    const v0 = scale(sub(this.pc, this.pc1), 1 / h);
    const w0 = scale(rotvec(mul(this.Rc, transpose(this.Rc1))), 1 / h);
    const aCmd = add(add(scale(sub(v, v0), 1 / h), scale(sub(v0, this.vf), this.kd)), scale(sub(this.pc, this.pf), this.kp));
    const eR = rotvec(mul(this.Rc, transpose(this.Rf)));
    const alCmd = add(add(scale(sub(w, w0), 1 / h), scale(sub(w0, this.wf), this.kd)), scale(eR, this.kp));
    let aSat, alSat, sat = false;
    if (!this.points) {
      aSat = softKnee(aCmd, this.knee, this.cap);
      alSat = softKnee(alCmd, this.aknee, this.acap);
      this.sat += (norm(aCmd) > this.knee ? 1 : 0) + (norm(alCmd) > this.aknee ? 1 : 0);
    } else { // combined: one scale s on both commands, from the cup points' acceleration after the step
      const m = s => this.pointAcc(scale(aCmd, s), scale(alCmd, s), add(this.wf, scale(alCmd, h * s)), this.Rf);
      const m1 = m(1);
      let s = 1;
      if (m1 > this.knee) {
        sat = true;
        const T = curve(m1, this.knee, this.cap);
        if (m(0) > T) s = 0;
        else {
          let lo = 0, hi = 1;
          for (let i = 0; i < 12; i++) {
            const mid = 0.5 * (lo + hi);
            if (m(mid) <= T) lo = mid;
            else hi = mid;
          }
          s = lo;
        }
        this.sat++;
      }
      aSat = scale(aCmd, s), alSat = scale(alCmd, s);
    }
    const Rf0 = this.Rf;
    this.vf = add(this.vf, scale(aSat, h));
    this.pf = add(this.pf, scale(this.vf, h));
    this.wf = add(this.wf, scale(alSat, h));
    this.Rf = mul(expm(scale(this.wf, h)), this.Rf);
    if (sat) { // combined: no rotation catch-up, the cut history restarts on the filtered rotation
      this.C = mul(this.Rf, transpose(R));
      this.pc1 = this.pc, this.pc = pc, this.Rc1 = Rf0, this.Rc = this.Rf.map(r => r.slice());
    } else this.pc1 = this.pc, this.pc = pc, this.Rc1 = this.Rc, this.Rc = Rc;
    this.n++;
    return this.out();
  }

  // largest rigid acceleration of the cup points in frame R: |a + al x r + w x (w x r)|
  pointAcc(a, al, w, R) {
    let best = 0;
    for (const q of this.points) {
      const r = [0, 1, 2].map(i => R[i][0] * q[0] + R[i][1] * q[1] + R[i][2] * q[2]);
      const acc = add(add(a, cross(al, r)), cross(w, cross(w, r)));
      best = Math.max(best, acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
    }
    return Math.sqrt(best);
  }

  out() {
    return { R: this.Rf.map(r => r.slice()), p: this.pf.slice(), C: this.C.map(r => r.slice()) };
  }
}

// Frames P0, Pm of h1, h2 s before P1 -> the frames h and 2 h before it of the same acceleration and turning (quadratic through the three)
export function respaced(P1, P0, Pm, h1, h2, h) {
  const d = P => ({ p: sub(P.p, P1.p), r: rotvec(mul(transpose(P1.R), P.R)) }), a = d(P0), b = d(Pm);
  return [h, 2 * h].map(t => {
    const u = (t * (h2 - t)) / (h1 * (h2 - h1)), w = (t * (t - h1)) / (h2 * (h2 - h1)), mix = (x, y) => add(scale(x, u), scale(y, w));
    return { p: add(P1.p, mix(a.p, b.p)), R: mul(P1.R, expm(mix(a.r, b.r))) };
  });
}

export function softKnee(v, knee, cap) {
  const m = norm(v);
  if (m <= knee || cap <= knee) return v;
  return scale(v, (knee + (cap - knee) * Math.tanh((m - knee) / (cap - knee))) / m);
}

export function curve(m, knee, cap) {
  return m <= knee || cap <= knee ? m : knee + (cap - knee) * Math.tanh((m - knee) / (cap - knee));
}

export function rotvec(R) {
  const c = Math.min(1, Math.max(-1, (R[0][0] + R[1][1] + R[2][2] - 1) / 2));
  const th = Math.acos(c);
  const w = [R[2][1] - R[1][2], R[0][2] - R[2][0], R[1][0] - R[0][1]];
  if (th < 1e-6) return scale(w, 0.5);
  if (th > Math.PI - 1e-4) {
    const A = [0, 1, 2].map(i => [0, 1, 2].map(j => (R[i][j] + (i === j ? 1 : 0)) / 2));
    let k = 0;
    for (let i = 1; i < 3; i++) if (A[i][i] > A[k][k]) k = i;
    const s = Math.sqrt(Math.max(A[k][k], 1e-12));
    const axis = [A[0][k] / s, A[1][k] / s, A[2][k] / s];
    return scale(axis, th / norm(axis));
  }
  return scale(w, th / (2 * Math.sin(th)));
}

export function expm(w) {
  const th = norm(w);
  const K = [[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]];
  const I = eye();
  if (th < 1e-9) return I.map((r, i) => r.map((v, j) => v + K[i][j]));
  const a = Math.sin(th) / th, b = (1 - Math.cos(th)) / (th * th), K2 = mul(K, K);
  return I.map((r, i) => r.map((v, j) => v + a * K[i][j] + b * K2[i][j]));
}

const eye = () => [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const add = (a, b) => a.map((v, i) => v + b[i]);
const sub = (a, b) => a.map((v, i) => v - b[i]);
const scale = (a, s) => a.map(v => v * s);
const norm = a => Math.hypot(a[0], a[1], a[2]);
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const mul = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
const transpose = A => [0, 1, 2].map(i => [0, 1, 2].map(j => A[j][i]));
