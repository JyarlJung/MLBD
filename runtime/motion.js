// One fixed step's arithmetic, for the CPU and the GPU: what the step takes from the chest's last three filtered frames, and the
// linear step under it.
import { respaced } from "./filter.js";

const G = 9.81, I6 = [1, 0, 0, 0, 1, 0], R3 = [0, 1, 2];

// cur, F0, Fm: the newest frame and the two before it { R rows, p, g, span: s since the one before }; h: the trained step; g0: gravity
// when standing, or null (an older model); gain scales the inertia; real: with other spans than h, the true accelerations
// -> D 9: (I - 2 R0^T R1 + R-1^T R1) / h^2, c 3: R1^T (p1 - 2 p0 + p-1) / h^2, dg 3 or null: the step's mean gravity off the standing
// one, kin 15: c / 9.81, (R1^T R0 - I) 6D / 10h, (R1^T R-1 - I) 6D / 20h (all in the chest frame)
export function motion(cur, F0, Fm, h, { g0 = null, gain = 1, real = true } = {}) {
  const R1 = cur.R, [P0, Pm] = real && (cur.span !== h || F0.span !== h) ? respaced(cur, F0, Fm, cur.span, cur.span + F0.span, h) : [F0, Fm];
  const acc = R3.map(i => (cur.p[i] - 2 * P0.p[i] + Pm.p[i]) / (h * h)), rel = (R, i, j) => R1[0][i] * R[0][j] + R1[1][i] * R[1][j] + R1[2][i] * R[2][j];
  const c = R3.map(k => gain * (R1[0][k] * acc[0] + R1[1][k] * acc[1] + R1[2][k] * acc[2]));
  const turn = (R, k) => [rel(R, 0, 0), rel(R, 1, 0), rel(R, 2, 0), rel(R, 0, 1), rel(R, 1, 1), rel(R, 2, 1)].map((v, i) => (gain * (v - I6[i])) / (10 * k * h));
  return {
    D: R3.flatMap(a => R3.map(b => (gain * ((a === b ? 1 : 0) - 2 * rel(P0.R, b, a) + rel(Pm.R, b, a))) / (h * h))), c,
    dg: g0 && R3.map(b => (cur.g[b] + 2 * F0.g[b] + Fm.g[b]) / 4 - g0[b]),
    kin: [...c.map(v => v / G), ...turn(P0.R, 1), ...turn(Pm.R, 2)],
  };
}

// A q + B q-1 + S f, f = D . G + c . Gc + Q (a force from outside, N per state unit, or null) + Q0 + dg . Gv (what standing bare
// leaves on the mesh's own shape, and the change of gravity; not without dg)
export function linear({ A, B, S, G, Gc, Q0, Gv }, q, qm, { D, c, dg }, Q) {
  const n = q.length, f = new Float64Array(n), out = new Float64Array(n);
  for (let k = 0; k < n; k++) {
    let s = (Q ? Q[k] : 0) + (dg ? Q0[k] + dg[0] * Gv[k] + dg[1] * Gv[n + k] + dg[2] * Gv[2 * n + k] : 0);
    for (let ab = 0; ab < 9; ab++) s += D[ab] * G[ab * n + k];
    for (let b = 0; b < 3; b++) s += c[b] * Gc[b * n + k];
    f[k] = s;
  }
  for (let i = 0, o = 0; i < n; i++, o += n) {
    let s = 0;
    for (let j = 0; j < n; j++) s += A[o + j] * q[j] + B[o + j] * qm[j] + S[o + j] * f[j];
    out[i] = s;
  }
  return out;
}
