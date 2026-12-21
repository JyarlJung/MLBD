// Runtime contact: pressures on 256 points per breast, in the cup frame (x up, y front, z left).
//   press()  one solve per dynamics step. Pressures f >= 0 with  gap + n . C f = -depth(f / area):
//            C = response table (the local dent, from FEM) + J S J^T (what the step itself gives way),
//            so contact, dent and dynamics agree and nothing is explicit
//   dent()   the same law on the displayed state, C = the table only, and the skin sheet's move for the drawing
// Each collider has its own stiffness k (Pa per m of depth, soft start up to 800 Pa); a point answers to one collider only,
// the one that would press it hardest at its depth, and is only ever pushed into the body (wayOut), toward the rib cage no
// further than its room.
// Colliders: one kind, the rounded box (half extents h along its axes + radius r; h = 0 a sphere, one extent a capsule):
// 16 floats each: centre xyz, r | axes X, Y | h xyz, core, k, give. core: the deepest it sinks into the skin, m (1 = no such
// limit). give: 0 = the host moves it; a free ball's way back within the step per N (balls.js), solved with the pressures.
import { Axpy, SimdMLP } from "./simd.js";

export const STRIDE = 16, MAX = 64;
const CORE = 13, K = 14, GIVE = 15, TOE = 800; // slots; Pa where the soft start ends
const TURN = 0.5; // cos 60 deg: a collider's way out further than this from the skin's inward normal turns towards it
const REACH = 0.004, NEAR = 0.01; // m: points this close to a collider join the solve; margin of the cull
const SIGMA = 0.004, BLUR = 10; // the dent between sheet nodes: the same blend as the drawn vertices'
const RELEASE = 0.03; // s: the drawn dent lets go over this time (pressed at once)

export class Contact {
  // run: the package's arrays, S: the linear step's answer (nq x nq), meshes: [{ attr, K, idx, ids, w, B }] that take the dent
  constructor(run, S, meshes) {
    const N = (this.N = run.c_area.length), nq = (this.nq = run.Qbare.length), z = n => new Float64Array(n);
    Object.assign(this, { run, half: N / 2, area: run.c_area, ns: run.sheet_X.length / 3 });
    Object.assign(this, { base: z(3 * N), S: z(3 * N), u: z(3 * N), s: z(N), n: z(3 * N), k: z(N), at: new Int32Array(N), moved: z(3 * MAX), room: z(N), dq: z(nq), sum: 0, count: 0 });
    Object.assign(this, { act: new Int32Array(N), on: new Int32Array(N), b: z(N), ca: z(N), ce: z(N), cd: z(N), F: new Float32Array(3 * N), G: new Float32Array(3 * N * N) });
    (this.f = z(N)), (this.fd = z(N)), (this.shown = new Float32Array(3 * N)); // pressures (N) of the step, of the drawing (both warm-started); the drawn force vectors
    (this.near = [new Int32Array(MAX), new Int32Array(MAX)]), (this.nNear = [0, 0]), (this._n = z(3));
    this.move = new SimdMLP([{ W: Float32Array.from(run.c_Jx), b: new Float32Array(3 * N), m: nq }]); // the points' moves at a state
    this.sheet = this.table();
    this.Cdent = this.compliance(null);
    this.Cstep = this.compliance(S);
    // the sweeps' matrix rows and unknowns live in the memory of the row kernel
    const W = (this.W = (N + 15) & ~15), g = new SimdMLP([{ W: new Float32Array(N * W), b: new Float32Array(N), m: W }]), l = g.L[0], mem = g.x.buffer;
    Object.assign(this, { gs: g, C: new Float32Array(mem, l.W, N * W), x: new Float32Array(mem, l.x, W) });
    this.parts = meshes;
  }

  // The response table as columns: move of every sheet node per N on a point (the right points mirror the left ones)
  table() {
    const { run: { table: T, table_scale: T_scale, sheet_mirror: mir }, ns, N, half } = this, A = new Axpy(ns, N);
    for (let v = 0; v < ns; v++)
      for (let r = 0; r < 3; r++)
        for (let h = 0; h < half; h++)
          for (let c = 0; c < 3; c++) {
            const at = v => T[((v * 3 + r) * half + h) * 3 + c] * T_scale[h];
            A.set(v, h, r, c, at(v));
            A.set(v, half + h, r, c, (r === 2) === (c === 2) ? at(mir[v]) : -at(mir[v]));
          }
    return A;
  }

  // Point moves per N on a point (columns). SP: the linear step's answer; null: the table only, for the drawing, blended between the
  // sheet nodes as the drawn vertices are
  compliance(SP) {
    const { run, N, nq, sheet: A } = this, M = 3 * N, out = new Axpy(N, N);
    const D = SP && new Float64Array(nq * M); // the state's change per N at a point
    if (SP) for (let m = 0; m < M; m++) for (let i = 0; i < nq; i++) { let s = 0; for (let k = 0; k < nq; k++) s += SP[i * nq + k] * run.c_Jf[m * nq + k]; D[i * M + m] = s; }
    this.blend ??= this.blends();
    const acc = new Float64Array(M);
    for (let p = 0; p < N; p++)
      for (let a = 0; a < 3; a++) {
        acc.fill(0);
        for (const [v, w] of SP ? [[run.c_pts[p], 1]] : this.blend[p]) for (let m = 0; m < M; m++) acc[m] += w * A.A[m * A.stride + a * A.P + v];
        if (SP) for (let i = 0, r = (3 * p + a) * nq; i < nq; i++) { const x = run.c_Jx[r + i]; for (let m = 0; m < M; m++) acc[m] += x * D[i * M + m]; }
        for (let m = 0; m < M; m++) out.set(p, (m / 3) | 0, a, m % 3, acc[m]);
      }
    if (SP) this.toState = new SimdMLP([{ W: Float32Array.from(D), b: new Float32Array(nq), m: M }]);
    return out;
  }

  blends() { // per point: [sheet node, weight] of its neighbourhood
    const { run: { sheet_X: X, c_pts }, ns } = this;
    return Array.from(c_pts, i => {
      const d = [];
      for (let v = 0; v < ns; v++) { const r = (X[3 * v] - X[3 * i]) ** 2 + (X[3 * v + 1] - X[3 * i + 1]) ** 2 + (X[3 * v + 2] - X[3 * i + 2]) ** 2; if (r < 0.0009) d.push([v, r]); }
      d.sort((a, b) => a[1] - b[1]);
      const g = r => Math.exp(-r / (2 * SIGMA * SIGMA)), cut = g(d[BLUR][1]), w = d.slice(0, BLUR).map(([v, r]) => [v, g(r) - cut]), sum = w.reduce((s, e) => s + e[1], 0);
      return w.map(([v, x]) => [v, x / sum]);
    });
  }

  reset() { this.f.fill(0), this.fd.fill(0), this.shown.fill(0), (this.sum = 0); }

  place(q) { // S = the pose's points + the moves at state q
    const { N, S, base, room, run: { c_X: X, c_room, c_away: w } } = this, y = this.move.run(q);
    for (let i = 0; i < 3 * N; i++) S[i] = base[i] + y[i];
    for (let p = 0, i = 0; p < N; p++, i += 3) // the drawn surface stands further out than the sheet: that much more room
      room[p] = Math.max(c_room[p] + w[i] * (S[i] - X[i]) + w[i + 1] * (S[i + 1] - X[i + 1]) + w[i + 2] * (S[i + 2] - X[i + 2]), 0);
  }

  cull(B, count) { // the colliders that can reach each breast
    const { S, half } = this;
    for (let s = 0; s < 2; s++) {
      const lo = [9, 9, 9], hi = [-9, -9, -9];
      for (let i = 3 * half * s; i < 3 * half * (s + 1); i++) { const c = i % 3; if (S[i] < lo[c]) lo[c] = S[i]; if (S[i] > hi[c]) hi[c] = S[i]; }
      let n = 0;
      for (let j = 0, o = 0; j < count; j++, o += STRIDE) {
        const r = B[o + 3] + Math.hypot(B[o + 10], B[o + 11], B[o + 12]) + NEAR;
        let d = 0;
        for (let c = 0; c < 3; c++) d += Math.max(lo[c] - B[o + c], B[o + c] - hi[c], 0) ** 2;
        if (d < r * r) this.near[s][n++] = o;
      }
      this.nNear[s] = n;
    }
    return this.nNear[0] + this.nNear[1];
  }

  pick(B) { // every point's collider: the largest pressure at its depth (none pressed: the nearest) -> s, n, k
    const { N, half, S, u, s, n, k, at, _n: g, run: { c_in: inward } } = this;
    for (let p = 0, i = 0; p < N; p++, i += 3) {
      const h = p < half ? 0 : 1, L = this.near[h], x = S[i] + u[i], y = S[i + 1] + u[i + 1], z = S[i + 2] + u[i + 2];
      let best = -Infinity;
      s[p] = Infinity;
      for (let j = 0, e = this.nNear[h]; j < e; j++) {
        const o = L[j], d = wayOut(B, o, x, y, z, inward, i, g), kk = B[o + K], t = TOE / kk, v = -d;
        const w = (v <= 0 ? 0 : v < t ? (kk * v * v) / (2 * t) : kk * (v - t / 2)) - 1e-3 * d;
        if (w > best) (best = w), (s[p] = d), (k[p] = kk), (at[p] = o), (n[i] = g[0]), (n[i + 1] = g[1]), (n[i + 2] = g[2]);
      }
    }
  }

  // f: warm-started pressures (N per point), ax: compliance columns. Leaves f, F (force vectors of the active points), count
  solve(B, count, f, ax, outer, sweeps) {
    const { N, W, S, u, s, n, k, at, moved, act, on, b, x, C, G, area, F, ca, ce, cd, room, run: { c_away: away } } = this, P = ax.P, row = this.gs, l = row.L[0], xy = row.y[0];
    u.fill(0), F.fill(0), (this.count = 0);
    if (!count || !this.cull(B, count)) return f.fill(0), 0;
    let m = 0;
    const free = []; // colliders that give way
    for (let j = 0, o = 0; j < count; j++, o += STRIDE) if (B[o + GIVE]) free.push(o);
    moved.fill(0);
    const shift = sg => { for (const o of free) for (let c = 0, e = (3 * o) / STRIDE; c < 3; c++) B[o + c] += sg * moved[e + c]; };
    for (let it = 0; it < outer; it++) {
      shift(1), this.pick(B), shift(-1), (m = 0);
      for (let p = 0; p < N; p++) if (s[p] < REACH || (f[p] > 0 && s[p] < 9)) act[m++] = p; else f[p] = 0;
      if (!m) return f.fill(0), F.fill(0), 0;
      for (let a = 0; a < m; a++) { // column a: every point's move per N here
        const p = act[a], i = 3 * p, v = F.subarray(i, i + 3);
        (v[0] = n[i]), (v[1] = n[i + 1]), (v[2] = n[i + 2]), (one[0] = p);
        G.set(ax.sum(one, F), a * 3 * P);
        let gap = s[p] - n[i] * u[i] - n[i + 1] * u[i + 1] - n[i + 2] * u[i + 2]; // without the surface's own move
        if (B[at[p] + GIVE]) { const e = (3 * at[p]) / STRIDE; gap += n[i] * moved[e] + n[i + 1] * moved[e + 1] + n[i + 2] * moved[e + 2]; } // nor the ball's
        const toward = -(n[i] * away[i] + n[i + 1] * away[i + 1] + n[i + 2] * away[i + 2]);
        if (-gap * toward > room[p]) gap = -room[p] / toward; // at the dish limit the push grows no more
        (b[a] = gap), (x[a] = f[p]);
      }
      for (let a = 0; a < m; a++) for (let c = 0, o = a * 3 * P; c < m; c++) { const q = act[c], j = 3 * q; C[a * W + c] = n[j] * G[o + q] + n[j + 1] * G[o + P + q] + n[j + 2] * G[o + 2 * P + q]; }
      for (let a = 0; a < m; a++) for (let c = 0; c < a; c++) C[a * W + c] = C[c * W + a] = (C[a * W + c] + C[c * W + a]) / 2;
      if (free.length) for (let a = 0; a < m; a++) { // a ball moves away from all its points at once
        const o = at[act[a]], g = B[o + GIVE], i = 3 * act[a];
        if (g) for (let c = 0; c < m; c++) if (at[act[c]] === o) { const j = 3 * act[c]; C[a * W + c] += g * (n[i] * n[j] + n[i + 1] * n[j + 1] + n[i + 2] * n[j + 2]); }
      }
      const wide = (m + 15) >> 4;
      for (let c = m; c < 16 * wide; c++) x[c] = 0;
      for (let a = 0; a < m; a++) { const A = area[act[a]], kk = k[act[a]]; (ca[a] = Math.sqrt((2 * TOE) / (kk * kk * A))), (ce[a] = 1 / (kk * A)), (cd[a] = B[at[act[a]] + CORE]); }
      for (let t = 0; t < sweeps; t++)
        for (let a = 0; a < m; a++) { // projected Gauss-Seidel with each point's own depth(pressure)
          row.f(l.W + 4 * a * W, l.x, xy.byteOffset, l.b, 1, wide);
          const cc = Math.max(C[a * W + a], 1e-12), r = b[a] + xy[0] - cc * x[a];
          if (r >= 0) { x[a] = 0; continue; }
          const e = ca[a], y = (-e + Math.sqrt(e * e - 4 * cc * r)) / (2 * cc); // soft start: depth = e sqrt(f)
          let v = y * y;
          if (v > (TOE * area[act[a]]) / 2) v = -(r + TOE / (2 * k[act[a]])) / (cc + ce[a]);
          if (r + cc * v < -cd[a]) v = -(r + cd[a]) / cc; // sunk in to its core
          x[a] = v > 0 ? v : 0;
        }
      f.fill(0), F.fill(0), u.fill(0);
      let c = 0;
      for (let a = 0; a < m; a++) { const v = x[a], p = act[a], i = 3 * p; if (v) (f[p] = v), (on[c++] = p), (F[i] = v * n[i]), (F[i + 1] = v * n[i + 1]), (F[i + 2] = v * n[i + 2]); }
      this.count = c;
      if (it + 1 < outer && free.length) {
        moved.fill(0);
        for (let a = 0; a < c; a++) { const p = on[a], o = at[p], g = B[o + GIVE], e = (3 * o) / STRIDE; if (g) for (let r = 0; r < 3; r++) moved[e + r] -= g * F[3 * p + r]; }
      }
      if (it + 1 < outer) { const y = ax.sum(on.subarray(0, c), F); for (let p = 0, i = 0; p < N; p++, i += 3) (u[i] = y[p]), (u[i + 1] = y[P + p]), (u[i + 2] = y[2 * P + p]); } // a point may be carried into another collider
    }
    let sum = 0;
    for (let p = 0; p < N; p++) sum += f[p];
    return sum;
  }

  // One dynamics step at the linear step's state: -> dq, its answer; sum (N)
  press(q, B, count, outer = 2, sweeps = 8) { // q null: the points are placed
    if (!count) return this.f.fill(0), (this.sum = 0), null;
    if (q) this.place(q);
    this.sum = this.solve(B, count, this.f, this.Cstep, outer, sweeps);
    return this.sum ? this.toState.run(this.F) : null;
  }

  // ---- free balls (balls.js), with the points placed by the step's press() or place() ----
  push(o) { // N on the collider at offset o from the last solve
    const { N, F, f, at } = this, out = [0, 0, 0];
    for (let p = 0; p < N; p++) if (f[p] > 0 && at[p] === o) (out[0] -= F[3 * p]), (out[1] -= F[3 * p + 1]), (out[2] -= F[3 * p + 2]);
    return out;
  }

  skin() { // the step's points with their last dent, into S2
    const { N, S, f, F, on, Cdent } = this, S2 = (this.S2 ??= new Float64Array(3 * N));
    let m = 0;
    for (let p = 0; p < N; p++) if (f[p] > 0) on[m++] = p;
    const y = m ? Cdent.sum(on.subarray(0, m), F) : null, P = Cdent.P;
    for (let p = 0, i = 0; p < N; p++, i += 3) for (let c = 0; c < 3; c++) S2[i + c] = S[i + c] + (y ? y[c * P + p] : 0);
  }

  meets(a, b, r) { // share of the way a -> b until a ball of radius r touches the skin
    const { N, S2: S } = this, d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], L = Math.hypot(...d);
    let t = 0;
    for (let e = 0; e < 40 && t < L; e++) {
      let g = Infinity;
      for (let i = 0; i < 3 * N; i += 3) { const x = a[0] + (t / L) * d[0] - S[i], y = a[1] + (t / L) * d[1] - S[i + 1], z = a[2] + (t / L) * d[2] - S[i + 2]; g = Math.min(g, x * x + y * y + z * z); }
      g = Math.sqrt(g) - r;
      if (g < 1e-4) return t / L;
      t += g;
    }
    return 1;
  }

  outward(q) { // the skin's outward normal around a place
    const { N, S2: S, run: { c_in } } = this, o = [0, 0, 0];
    let best = Infinity;
    const d = i => (S[i] - q[0]) ** 2 + (S[i + 1] - q[1]) ** 2 + (S[i + 2] - q[2]) ** 2;
    for (let i = 0; i < 3 * N; i += 3) best = Math.min(best, d(i));
    for (let i = 0; i < 3 * N; i += 3) { const w = Math.exp((best - d(i)) / 4e-4); for (let c = 0; c < 3; c++) o[c] -= w * c_in[i + c]; }
    const l = Math.hypot(...o) || 1;
    return o.map(v => v / l);
  }

  // The rib cage under a ball at q (radius r) that came in against D, a fixed direction out of the body: how far its centre is above
  // its lowest place (the skin pushed down by its whole room, and sink m into the ball) and above the free skin. null: no skin there
  bed(q, r, D, sink) {
    const { N, S, room, run: { c_away: away } } = this, w2 = Math.max(r, 0.015) ** 2, at = q[0] * D[0] + q[1] * D[1] + q[2] * D[2];
    let W = 0, skin = 0, deep = 0;
    for (let p = 0, i = 0; p < N; p++, i += 3) {
      const out = away[i] * D[0] + away[i + 1] * D[1] + away[i + 2] * D[2];
      if (out < 0.3) continue; // the skin facing the ball
      const x = S[i] - q[0], y = S[i + 1] - q[1], z = S[i + 2] - q[2], z0 = x * D[0] + y * D[1] + z * D[2], l2 = x * x + y * y + z * z - z0 * z0;
      if (l2 > w2) continue;
      const w = (1 - l2 / w2) ** 2 + 1e-6;
      (W += w), (skin += w * (z0 + at)), (deep += w * room[p] / out);
    }
    if (!W) return null;
    return { floor: at - r - (skin - deep) / W + sink, free: at - r - skin / W };
  }

  // The displayed state: pressures again (the network and the display's interpolation came after the step), onto the meshes
  dent(q, B, count, dt, outer = 2, sweeps = 8) {
    const { N, F, shown, on, ns, sheet } = this;
    if (count) this.place(q), this.solve(B, count, this.fd, this.Cdent, outer, sweeps);
    else F.fill(0), this.fd.fill(0);
    const keep = Math.exp(-dt / RELEASE);
    let m = 0;
    for (let i = 0; i < 3 * N; i += 3) {
      const now = Math.hypot(F[i], F[i + 1], F[i + 2]), old = Math.hypot(shown[i], shown[i + 1], shown[i + 2]), a = now < old ? keep : 0;
      for (let c = i; c < i + 3; c++) shown[c] = F[c] + a * (shown[c] - F[c]);
      if (Math.max(now, a * old) > 1e-5) on[m++] = i / 3; else shown[i] = shown[i + 1] = shown[i + 2] = 0;
    }
    if (!m) return false;
    const y = sheet.sum(on.subarray(0, m), shown), P = sheet.P;
    for (const { attr, idx, ids, w, B: M, K: n } of this.parts) {
      const a = attr.array;
      for (let v = 0, e = 0; v < idx.length; v++) {
        let X = 0, Y = 0, Z = 0;
        for (const end = e + n; e < end; e++) { const j = ids[e], c = w[e]; (X += c * y[j]), (Y += c * y[P + j]), (Z += c * y[2 * P + j]); }
        const i = 3 * idx[v], o = 9 * v;
        a[i] += M[o] * X + M[o + 1] * Y + M[o + 2] * Z;
        a[i + 1] += M[o + 3] * X + M[o + 4] * Y + M[o + 5] * Z;
        a[i + 2] += M[o + 6] * X + M[o + 7] * Y + M[o + 8] * Z;
      }
      attr.needsUpdate = true;
    }
    return true;
  }
}
const one = [0];

// Signed distance of a point to the rounded box at offset o of B; n = the way out
export function distance(B, o, X, Y, Z, n) {
  const px = X - B[o], py = Y - B[o + 1], pz = Z - B[o + 2], ax = B[o + 4], ay = B[o + 5], az = B[o + 6], bx = B[o + 7], by = B[o + 8], bz = B[o + 9];
  const cx = ay * bz - az * by, cy = az * bx - ax * bz, cz = ax * by - ay * bx;
  const x = px * ax + py * ay + pz * az, y = px * bx + py * by + pz * bz, z = px * cx + py * cy + pz * cz;
  const qx = Math.abs(x) - B[o + 10], qy = Math.abs(y) - B[o + 11], qz = Math.abs(z) - B[o + 12];
  const ex = qx > 0 ? qx : 0, ey = qy > 0 ? qy : 0, ez = qz > 0 ? qz : 0, l = Math.sqrt(ex * ex + ey * ey + ez * ez);
  let gx = 0, gy = 0, gz = 0, s;
  if (l > 1e-9) (gx = (x < 0 ? -ex : ex) / l), (gy = (y < 0 ? -ey : ey) / l), (gz = (z < 0 ? -ez : ez) / l), (s = l);
  else if (qx >= qy && qx >= qz) (gx = x < 0 ? -1 : 1), (s = qx);
  else if (qy >= qz) (gy = y < 0 ? -1 : 1), (s = qy);
  else (gz = z < 0 ? -1 : 1), (s = qz);
  (n[0] = gx * ax + gy * bx + gz * cx), (n[1] = gx * ay + gy * by + gz * cy), (n[2] = gx * az + gy * bz + gz * cz);
  return s - B[o + 3];
}

// The same, but a push may only go into the body: past a finger's axis its own way out points back through the skin. Where it
// leaves the skin's inward normal (D at i, of the standing shape) by more than 60 deg it turns smoothly, over the next 30 deg,
// to the exit along that normal, with the depth measured along it
const _w = [0, 0, 0];
function wayOut(B, o, x, y, z, D, i, n) {
  const s = distance(B, o, x, y, z, n);
  if (s >= 0) return s;
  const X = D[i], Y = D[i + 1], Z = D[i + 2], c = n[0] * X + n[1] * Y + n[2] * Z;
  if (c >= TURN) return s;
  const v = Math.min((TURN - c) / TURN, 1), w = v * v * (3 - 2 * v);
  let t = -s;
  for (let e = 0; e < 24; e++) { const d = -distance(B, o, x + t * X, y + t * Y, z + t * Z, _w); if (d < 1e-5) break; t += d; } // sphere tracing
  for (let a = 0; a < 3; a++) n[a] = (1 - w) * n[a] + w * D[i + a];
  const l = Math.sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]) || 1;
  (n[0] /= l), (n[1] /= l), (n[2] /= l);
  return (1 - w) * s - w * Math.min(t, 0.06);
}
