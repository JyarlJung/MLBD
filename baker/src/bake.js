// The baker: puts a trained model on a mesh (runtime/carrier.js) as shape keys. No training and no simulation, only geometry.
// Nothing here depends on the page.
import { BLEND, Carrier, apply3, inv3, placement, upright } from "../../runtime/carrier.js";

export const FIT = { up: 0, front: 0, scale: 1, width: 1, height: 1, depth: 1, tilt: 0 };

const STILL = 2e-6; // m per state unit: a vertex that moves less is left out
const long = r => Math.hypot(...r);

// The sliders nearest to a placement
export function toFit(pkg, { A, b }) {
  const K = inv3(A), [height, depth, width] = K.map(long), scale = Math.cbrt(height * depth * width), tilt = (Math.atan2(K[0][1], K[0][0]) + Math.atan2(-K[1][0], K[1][1])) / 2;
  const [up, front] = apply3(K, [0, 0, 0], ...[pkg.man.apex[0], pkg.man.apex[1], 0].map((v, i) => v - b[i]));
  return { up, front, scale, width: width / scale, height: height / scale, depth: depth / scale, tilt: (tilt * 180) / Math.PI };
}

function vertexNormals(P, T, n = P.length / 3) { // weighted by the corners' angles
  const N = new Float64Array(3 * n), v = i => [P[3 * i], P[3 * i + 1], P[3 * i + 2]], sub = (a, b) => a.map((x, c) => x - b[c]), dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (let t = 0; t < T.length; t += 3) {
    const q = [v(T[t]), v(T[t + 1]), v(T[t + 2])], e = sub(q[1], q[0]), f = sub(q[2], q[0]);
    const m = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]], l = Math.hypot(...m);
    if (!l) continue;
    for (let c = 0; c < 3; c++) {
      const a = sub(q[(c + 1) % 3], q[c]), b = sub(q[(c + 2) % 3], q[c]), w = Math.acos(Math.min(Math.max(dot(a, b) / (Math.hypot(...a) * Math.hypot(...b)), -1), 1)) / l;
      for (let i = 0; i < 3; i++) N[3 * T[t + c] + i] += w * m[i];
    }
  }
  for (let i = 0; i < N.length; i += 3) { const l = Math.hypot(N[i], N[i + 1], N[i + 2]) || 1; (N[i] /= l), (N[i + 1] /= l), (N[i + 2] /= l); }
  return N;
}

export class Baker extends Carrier {
  get outline() { return this.pkg.a.outline; }

  sdf(q) { // the signed distance to the torso's surface; outside the samples: the nearest one
    const { a: { body: F, body_scale }, man: { sdf: { lo, h, dims } } } = this.pkg, i = [], u = [];
    [q[0], q[1], Math.abs(q[2])].forEach((v, c) => { const x = Math.min(Math.max((v - lo[c]) / h, 0), dims[c] - 1.000001); (i[c] = Math.floor(x)), (u[c] = x - i[c]); });
    let s = 0;
    for (let k = 0; k < 8; k++) {
      const o = [k & 1, (k >> 1) & 1, k >> 2];
      s += o.reduce((w, e, c) => w * (e ? u[c] : 1 - u[c]), 1) * F[((i[0] + o[0]) * dims[1] + i[1] + o[1]) * dims[2] + i[2] + o[2]];
    }
    return s * body_scale[0];
  }

  shares(meshes, { A, b }, blend = BLEND) { // only how much each vertex goes with the breasts (0..1), to see it before a bake
    return meshes.map(({ p, carried }) => Float32Array.from(carried, (c, i) => (c > 1e-4 && this.place(apply3(A, b, p[3 * i], p[3 * i + 1], p[3 * i + 2]), blend, c)?.share) || 0));
  }

  // meshes: [{ name, p (chest frame), triangles, carried (0..1 per vertex: 0 where an arm or the neck carries), back(v) (3x3, a
  // displacement in the chest frame -> the space the result should be in; null: the chest frame) }]
  // rigid: the mesh's small pieces (ornaments) keep their shape. membrane { free, bnd, W }: cloth that hangs between the vertices bnd
  // that touch the body: its vertices free take the moves W (free x bnd) of these. turn: upright()
  bake(meshes, { A, b }, turn = upright(this.pkg, { A, b }), blend = BLEND) {
    const { targets: K, moving, pkg: { a: { basis: B, basis_scale: scale } } } = this, Ai = inv3(A), Ti = inv3(turn.A), out = [];
    for (const m of meshes) {
      const n = m.p.length / 3, { q, share, ...places } = this.locate(m, { A, b }, blend), e = { name: m.name, vertices: n, share, q, where: places.L };
      const parts = m.rigid ? pieces(m.triangles, n) : [];
      if (m.membrane) hang(m.membrane, e);
      for (const side of ["L", "R"]) {
        const idx = [], rows = [];
        for (const [i, { ids, w }] of places[side]) {
          const row = new Float32Array(3 * K);
          let most = 0;
          for (let t = 0; t < K; t++) {
            const d = [0, 0, 0];
            for (let k = 0; k < 3; k++) { const s = 3 * (t * moving + ids[k]), x = w[k] * scale[t]; (d[0] += x * B[s]), (d[1] += x * B[s + 1]), (d[2] += x * B[s + 2]); }
            if (side === "R") d[2] = -d[2];
            most = Math.max(most, Math.hypot(...d));
            for (let c = 0; c < 3; c++) row[3 * t + c] = Ti[c][0] * d[0] + Ti[c][1] * d[1] + Ti[c][2] * d[2];
          }
          if (most > STILL) idx.push(i), rows.push(row);
        }
        if (m.membrane) hangRows(m.membrane, idx, rows, K);
        for (const p of parts) stiffen(p, m.p, idx, rows, K);
        const nk = idx.length, delta = new Float32Array(K * nk * 3);
        if (m.back) rows.forEach((r, v) => { const M = m.back(idx[v]); for (let o = 0; o < r.length; o += 3) r.set(M.map(e => e[0] * r[o] + e[1] * r[o + 1] + e[2] * r[o + 2]), o); });
        rows.forEach((r, v) => { for (let t = 0; t < K; t++) for (let c = 0; c < 3; c++) delta[3 * (t * nk + v) + c] = r[3 * t + c]; });
        e[side] = { idx: Int32Array.from(idx), delta };
      }
      const moved = new Set([...e.L.idx, ...e.R.idx]);
      for (const p of parts) if (moved.has(p[0])) { // a rigid piece takes the dent of its middle
        const own = new Set(p), at = this.place([0, 1, 2].map(c => p.reduce((s, i) => s + q[3 * i + c], 0) / p.length), blend), mean = p.reduce((s, i) => s + share[i], 0) / p.length;
        e.where = e.where.filter(([i]) => !own.has(i));
        for (const i of p) (share[i] = mean), at && e.where.push([i, at]);
      }
      out.push(e);
    }
    return { meshes: out, A, b, Ai, blend, turn: { ...turn, Ai: Ti } };
  }
}

const PIECE = 1000; // vertices: larger parts of a mesh are not rigid
function pieces(T, n) { // [[vertices]] of the parts whose triangles hang together
  const up = Int32Array.from({ length: n }, (_, i) => i), root = i => { while (up[i] !== i) i = up[i] = up[up[i]]; return i; }, of = new Map();
  for (let t = 0; t < T.length; t += 3) (up[root(T[t + 1])] = root(T[t])), (up[root(T[t + 2])] = root(T[t]));
  for (const i of new Set(T)) { const r = root(i); of.has(r) ? of.get(r).push(i) : of.set(r, [i]); }
  return [...of.values()].filter(p => p.length <= PIECE);
}

const MOST = 24; // carrier vertices a hanging vertex takes its dent from at most
function hang({ free, bnd, W }, e) { // its places: the ones of the vertices it hangs on, together
  const at = new Map(e.where), own = new Set(free);
  e.where = e.where.filter(([i]) => !own.has(i));
  free.forEach((f, r) => {
    const sum = new Map();
    let share = 0;
    bnd.forEach((b, c) => { const x = W[r][c], p = at.get(b); (share += x * e.share[b]), p?.ids.forEach((i, k) => sum.set(i, (sum.get(i) ?? 0) + x * p.w[k])); });
    e.share[f] = share;
    const all = [...sum].filter(v => v[1]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])), most = all.slice(0, MOST), k = all.reduce((s, v) => s + v[1], 0) / most.reduce((s, v) => s + v[1], 0);
    if (most.length) e.where.push([f, { ids: most.map(v => v[0]), w: most.map(v => k * v[1]) }]);
  });
}
function hangRows({ free, bnd, W }, idx, rows, K) {
  const at = new Map(idx.map((v, i) => [v, i])), own = free.map((_, r) => {
    const row = new Float32Array(3 * K);
    bnd.forEach((b, c) => { const i = at.get(b); if (i !== undefined && W[r][c]) for (let o = 0; o < 3 * K; o++) row[o] += W[r][c] * rows[i][o]; });
    return row;
  });
  free.forEach((f, r) => { if (at.has(f)) rows[at.get(f)] = own[r]; else if (own[r].some(v => Math.abs(v) > STILL)) idx.push(f), rows.push(own[r]); });
}

// The moves of a piece -> the nearest ones of a rigid body, shift + w x (p - middle); the whole piece moves once one of its vertices does
function stiffen(piece, P, idx, rows, K) {
  const at = new Map(idx.map((v, i) => [v, i]));
  if (!piece.some(v => at.has(v))) return;
  for (const v of piece) if (!at.has(v)) at.set(v, idx.length), idx.push(v), rows.push(new Float32Array(3 * K));
  const n = piece.length, mid = [0, 1, 2].map(c => piece.reduce((s, v) => s + P[3 * v + c], 0) / n), r = piece.map(v => mid.map((m, c) => P[3 * v + c] - m)), H = [0, 1, 2].map(() => [0, 0, 0]);
  for (const x of r) for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) H[i][j] += (i === j ? x[0] ** 2 + x[1] ** 2 + x[2] ** 2 : 0) - x[i] * x[j];
  const size = H[0][0] + H[1][1] + H[2][2];
  for (let i = 0; i < 3; i++) H[i][i] += 1e-7 * size + 1e-18; // a piece along a line does not turn about it
  const Hi = inv3(H), own = piece.map(v => rows[at.get(v)]);
  for (let o = 0; o < 3 * K; o += 3) {
    const t = [0, 0, 0], l = [0, 0, 0];
    own.forEach((d, i) => { const [x, y, z] = r[i], [a, b, c] = [d[o], d[o + 1], d[o + 2]]; (t[0] += a / n), (t[1] += b / n), (t[2] += c / n), (l[0] += y * c - z * b), (l[1] += z * a - x * c), (l[2] += x * b - y * a); });
    const w = Hi.map(e => e[0] * l[0] + e[1] * l[1] + e[2] * l[2]);
    own.forEach((d, i) => { const [x, y, z] = r[i]; (d[o] = t[0] + w[1] * z - w[2] * y), (d[o + 1] = t[1] + w[2] * x - w[0] * z), (d[o + 2] = t[2] + w[0] * y - w[1] * x); });
  }
}

// The placement whose torso lies best on the front of the torso (robust least squares, left-right symmetric)
export function autoFit(baker, meshes) {
  const { pkg } = baker, P = [];
  for (const m of meshes) {
    const n = vertexNormals(m.p, m.triangles);
    for (let i = 0; i < m.p.length / 3; i++) if (m.carried[i] > 0.9 && n[3 * i + 1] > 0) P.push([m.p[3 * i], m.p[3 * i + 1], m.p[3 * i + 2], n[3 * i + 1]]);
  }
  let tip = null;
  for (const p of P) if (p[3] > 0.3 && Math.abs(p[2]) > 0.04 && Math.abs(p[2]) < 0.13 && Math.abs(p[0]) < 0.2 && (!tip || p[1] > tip[1])) tip = p;
  if (!tip) return null;
  const keys = ["up", "front", "scale", "width", "height", "depth", "tilt"], x0 = [tip[0], tip[1], Math.abs(tip[2]) / pkg.man.apex[2], 1, 1, 1, 0], unit = [0.01, 0.01, 0.1, 0.1, 0.1, 0.1, 5], soft = [Infinity, Infinity, 0.3, 0.1, 0.1, 0.1, 15];
  let Q = P.filter(p => Math.abs(p[0] - tip[0]) < 0.11 && Math.abs(p[2]) < 0.15);
  if (Q.length > 3000) Q = Q.filter((_, i) => i % Math.ceil(Q.length / 3000) === 0);
  const asFit = x => Object.fromEntries(keys.map((k, i) => [k, x[i]])), stiff = 0.2 * Math.sqrt(Q.length);
  const cost = x => {
    const f = asFit(x), { A, b } = placement(pkg, f), r = Q.map(p => { const q = apply3(A, b, p[0], p[1], p[2]); return Math.min(Math.max(baker.sdf(q) * f.scale, -0.03), 0.03) / 0.004; });
    return [...r, ...x.slice(2).map((v, i) => (stiff * (v - x0[i + 2])) / soft[i + 2])];
  };
  const rho = r => r.reduce((s, v) => s + 2 * (Math.sqrt(1 + v * v) - 1), 0);
  let x = x0.slice(), r = cost(x), c = rho(r), damp = 1e-2;
  for (let it = 0; it < 40 && damp < 1e6; it++) { // Levenberg-Marquardt, soft L1
    const w = r.map(v => 1 / Math.sqrt(1 + v * v)), J = keys.map((_, k) => { const y = x.slice(); y[k] += 1e-3 * unit[k]; return cost(y).map((v, i) => (v - r[i]) / 1e-3); });
    const H = J.map(a => J.map(b => a.reduce((s, v, i) => s + w[i] * v * b[i], 0))), g = J.map(a => a.reduce((s, v, i) => s + w[i] * v * r[i], 0));
    for (let i = 0; i < 7; i++) H[i][i] *= 1 + damp;
    const y = x.map((v, i) => v - solve(H, g)[i] * unit[i]), r1 = cost(y), c1 = rho(r1);
    if (c1 < c) { const done = c - c1 < 1e-6 * c; (x = y), (r = r1), (c = c1), (damp /= 4); if (done) break; } else damp *= 6;
  }
  const d = r.slice(0, Q.length).map(v => Math.abs(v) * 4).sort((p, q) => p - q);
  const fit = asFit(x), mean = Math.cbrt(fit.width * fit.height * fit.depth); // the common part of the three belongs to the size
  (fit.scale *= mean), (fit.width /= mean), (fit.height /= mean), (fit.depth /= mean);
  if (!(fit.scale > 0.3 && fit.scale < 3)) return null; // it ran away
  const reshaped = Math.hypot(...["width", "height", "depth"].map(k => Math.log(fit[k]))); // 0: the model's own proportions, only larger or smaller
  return { fit, median: d[d.length >> 1], p90: d[Math.floor(d.length * 0.9)], reshaped };
}

function solve(H, g) { // Gauss with pivoting
  const n = g.length, M = H.map((r, i) => [...r, g[i]]);
  for (let i = 0; i < n; i++) {
    let p = i;
    for (let j = i + 1; j < n; j++) if (Math.abs(M[j][i]) > Math.abs(M[p][i])) p = j;
    [M[i], M[p]] = [M[p], M[i]];
    for (let j = i + 1; j < n; j++) { const t = M[j][i] / (M[i][i] || 1e-12); for (let k = i; k <= n; k++) M[j][k] -= t * M[i][k]; }
  }
  const x = Array(n).fill(0);
  for (let i = n - 1; i >= 0; i--) { x[i] = M[i][n]; for (let k = i + 1; k < n; k++) x[i] -= M[i][k] * x[k]; x[i] /= M[i][i] || 1e-12; }
  return x;
}
