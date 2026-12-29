// Where a character's vertices lie on a trained model: only geometry, no page, no training.
//
//   chest frame  meters from the chest bone along the character's up, front and left (its rest pose)
//   cup frame    the model's own frame: x up, y front, z left; the right breast is the left one with z mirrored
//   fit          cup = A chest + b: where the model sits on the mesh
//   turn         the same for the directions of the moves and for the contact, never tilted: the model gets the chest's motion upright,
//                so its answer comes back upright too, however far the shape had to lean to lie on this breast
//
// The model comes on a carrier, the skin of its own torso. A vertex takes the moves of the carrier's nearest place, for each of the
// shapes of a breast; far from it they fade out. Where the simulated skin ends its moves are not 0, it slides on the ribs: from there
// they run out over a length of one's choice (blend), at 0 in one cut. Up to there nothing depends on it. The baker makes the shape
// keys of these places (baker/src/bake.js), the runtime the contact (contact.js).

export const BLEND = { up: 0.04, down: 0.06, side: 0.06 }; // m: from the simulated skin's edge to where nothing moves any more
const smoothstep = x => ((x = Math.min(Math.max(x, 0), 1)), x * x * (3 - 2 * x));
export const apply3 = (A, b, x, y, z) => [0, 1, 2].map(i => A[i][0] * x + A[i][1] * y + A[i][2] * z + b[i]);
export const mul3 = (A, B) => A.map(r => [0, 1, 2].map(j => r[0] * B[0][j] + r[1] * B[1][j] + r[2] * B[2][j]));
export function inv3([[a, b, c], [d, e, f], [g, h, i]]) {
  const A = e * i - f * h, B = f * g - d * i, C = d * h - e * g, k = 1 / (a * A + b * B + c * C);
  return [[A * k, (c * h - b * i) * k, (b * f - c * e) * k], [B * k, (a * i - c * g) * k, (c * d - a * f) * k], [C * k, (b * g - a * h) * k, (a * e - b * d) * k]];
}

// up, front: where the middle between the breasts' foremost points sits (m, chest frame); scale and its three parts; tilt (deg)
export function placement(pkg, fit) {
  const t = (fit.tilt * Math.PI) / 180, c = Math.cos(t), s = Math.sin(t), k = [fit.scale * fit.height, fit.scale * fit.depth, fit.scale * fit.width];
  const A = inv3([[c * k[0], s * k[0], 0], [-s * k[1], c * k[1], 0], [0, 0, k[2]]]), [x, y] = pkg.man.apex;
  return { A, b: [x - A[0][0] * fit.up - A[0][1] * fit.front, y - A[1][0] * fit.up - A[1][1] * fit.front, 0] };
}

export function placed(p, { A, b }) { // places of the chest frame in the cup frame
  const q = new Float64Array(p.length);
  for (let i = 0; i < p.length; i += 3) q.set(apply3(A, b, p[i], p[i + 1], p[i + 2]), i);
  return q;
}

const long = r => Math.hypot(...r);
// A placement's turn: its sizes (or those of like, another one) without its tilt, the front points' middle in the same place
export function upright(pkg, { A, b }, like = A) {
  const at = [pkg.man.apex[0], pkg.man.apex[1], 0], c = apply3(inv3(A), [0, 0, 0], ...at.map((v, i) => v - b[i])), k = inv3(like).map(long);
  return { A: k.map((v, i) => [0, 1, 2].map(j => (i === j ? 1 / v : 0))), b: at.map((v, i) => v - c[i] / k[i]) };
}

function closestOnTriangle(p, a, b, c) { // barycentric coordinates of the closest place (Ericson, Real-Time Collision Detection 5.1.5)
  const s = (u, v) => [u[0] - v[0], u[1] - v[1], u[2] - v[2]], d = (u, v) => u[0] * v[0] + u[1] * v[1] + u[2] * v[2];
  const ab = s(b, a), ac = s(c, a), ap = s(p, a), d1 = d(ab, ap), d2 = d(ac, ap);
  if (d1 <= 0 && d2 <= 0) return [1, 0, 0];
  const bp = s(p, b), d3 = d(ab, bp), d4 = d(ac, bp);
  if (d3 >= 0 && d4 <= d3) return [0, 1, 0];
  const vc = d1 * d4 - d3 * d2;
  if (vc <= 0 && d1 >= 0 && d3 <= 0) return [1 - d1 / (d1 - d3), d1 / (d1 - d3), 0];
  const cp = s(p, c), d5 = d(ab, cp), d6 = d(ac, cp);
  if (d6 >= 0 && d5 <= d6) return [0, 0, 1];
  const vb = d5 * d2 - d1 * d6;
  if (vb <= 0 && d2 >= 0 && d6 <= 0) return [1 - d2 / (d2 - d6), 0, d2 / (d2 - d6)];
  const va = d3 * d6 - d5 * d4;
  if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) { const w = (d4 - d3) / (d4 - d3 + (d5 - d6)); return [0, 1 - w, w]; }
  const k = 1 / (va + vb + vc);
  return [1 - (vb + vc) * k, vb * k, vc * k];
}

export class Carrier {
  constructor(pkg) {
    const { a, man } = (this.pkg = pkg), { ref_X: X, ref_T: T } = a;
    (this.targets = man.modes), (this.moving = a.ref_mirror.length);
    this.tri = new Float32Array((T.length / 3) * 4); // center and radius of the carrier's triangles
    (this.lo = [Infinity, Infinity, Infinity]), (this.hi = [-Infinity, -Infinity, -Infinity]);
    for (let t = 0; t < T.length; t += 3) {
      const v = [0, 1, 2].map(k => this.node(T[t + k])), c = [0, 1, 2].map(i => (v[0][i] + v[1][i] + v[2][i]) / 3);
      this.tri.set([...c, Math.max(...v.map(q => Math.hypot(q[0] - c[0], q[1] - c[1], q[2] - c[2])))], (4 * t) / 3);
    }
    for (let i = 0; i < 3 * this.moving; i++) (this.lo[i % 3] = Math.min(this.lo[i % 3], X[i])), (this.hi[i % 3] = Math.max(this.hi[i % 3], X[i]));
  }

  node(i) { const X = this.pkg.a.ref_X; return [X[3 * i], X[3 * i + 1], X[3 * i + 2]]; }

  // The nearest place of the carrier: { ids, w (barycentric, times share), share (0..1: how much of its moves are left) }; null where
  // nothing moves. carried: < 1 for a vertex that goes with the chest only in part
  place(q, blend = BLEND, carried = 1) {
    const { pkg: { a: { ref_T: T, ref_out: away, ref_way: W }, man: { fade: [far, width] } }, tri, lo, hi, moving } = this, reach = far + width;
    if (q.some((v, c) => v < lo[c] - reach || v > hi[c] + reach)) return null;
    let best = reach, at = -1, bary;
    const test = t => {
      const x = tri[4 * t] - q[0], y = tri[4 * t + 1] - q[1], z = tri[4 * t + 2] - q[2], r = best + tri[4 * t + 3];
      if (x * x + y * y + z * z >= r * r) return;
      const v = [0, 1, 2].map(k => this.node(T[3 * t + k])), b = closestOnTriangle(q, ...v), d = Math.hypot(...[0, 1, 2].map(c => b[0] * v[0][c] + b[1] * v[1][c] + b[2] * v[2][c] - q[c]));
      if (d < best) (best = d), (at = t), (bary = b);
    };
    if (this.near !== undefined) test(this.near); // the last one: often close
    for (let t = 0; t < T.length / 3; t++) test(t);
    if (at < 0) return null;
    this.near = at;
    const on = 1 - smoothstep((best - far) / width), ids = [T[3 * at], T[3 * at + 1], T[3 * at + 2]];
    if (!ids.some((i, k) => i < moving && bary[k] > 0)) return null;
    const mean = f => ids.reduce((s, i, k) => s + bary[k] * f(i), 0), length = mean(i => W[3 * i] * blend.up + W[3 * i + 1] * blend.down + W[3 * i + 2] * blend.side), out = mean(i => away[i]);
    const share = on * carried * (out <= 0 ? 1 : out < length ? 1 - smoothstep(out / length) : 0);
    return share && { share, ids: ids.map(i => (i < moving ? i : 0)), w: ids.map((i, k) => (i < moving ? share * bary[k] : 0)) };
  }

  // Where the vertices of a mesh { p (chest frame), carried (0..1 per vertex: 0 where an arm or the neck carries) } lie: q (cup frame),
  // share (0..1: how far each goes with the breasts), L, R: [[vertex, place()]]; the right breast: the mirrored point's place, on the
  // left one's shapes. only: these vertices, on the left breast's shapes
  locate({ p, carried }, { A, b }, blend = BLEND, only = null) {
    const q = placed(p, { A, b }), share = new Float32Array(p.length / 3), out = { q, share, L: [], R: [] };
    for (const i of only ?? carried.keys()) if (carried[i] > 1e-4) for (const side of only ? ["L"] : ["L", "R"]) {
      const at = this.place([q[3 * i], q[3 * i + 1], side === "L" ? q[3 * i + 2] : -q[3 * i + 2]], blend, carried[i]);
      if (!at) continue;
      out[side].push([i, at]);
      if (side === "L") share[i] = at.share;
    }
    return out;
  }

  // ---- contact ----
  // Places X (inward normals D, side 1 left, -1 right) put on the mesh, along the normal to its outermost layer (smoothed over 12 mm):
  // S; the same in the turn's frame: y, and X as far under it as before; on: the triangle each lies on { m: mesh, ids, w }, or null
  layer(baked, meshes, X, D, side) {
    const N = X.length / 3, nX = D.map(v => -v), P = [], hits = [];
    const soup = [], ball = v => { const c = [0, 1, 2].map(i => (v[0][i] + v[1][i] + v[2][i]) / 3); return [c, Math.max(...v.map(e => Math.hypot(e[0] - c[0], e[1] - c[1], e[2] - c[2])))]; }; // triangles near the sheet, a sphere around each
    baked.meshes.forEach(({ q }, m) => { const T = meshes[m].triangles; for (let t = 0; t < T.length; t += 3) { const v = [0, 1, 2].map(k => q.subarray(3 * T[t + k], 3 * T[t + k] + 3)); if (v.some(e => Math.abs(e[2]) < 0.25 && Math.abs(e[0]) < 0.35)) soup.push([...v, ...ball(v), m, t]); } });
    for (let k = 0; k < N; k++) {
      const i = k, o = [X[3 * i], X[3 * i + 1], X[3 * i + 2]], d = [nX[3 * i], nX[3 * i + 1], nX[3 * i + 2]], h = [];
      for (const [a, b, c, m, r0, mesh, t] of soup) { // Moeller-Trumbore
        if ((m[0] - o[0] - 0.015 * d[0]) ** 2 + (m[1] - o[1] - 0.015 * d[1]) ** 2 + (m[2] - o[2] - 0.015 * d[2]) ** 2 > (r0 + 0.046) ** 2) continue;
        const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]], s = [o[0] - a[0], o[1] - a[1], o[2] - a[2]];
        const x = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]], det = e1[0] * x[0] + e1[1] * x[1] + e1[2] * x[2];
        if (Math.abs(det) < 1e-14) continue;
        const u = (s[0] * x[0] + s[1] * x[1] + s[2] * x[2]) / det;
        if (u < -1e-6 || u > 1 + 1e-6) continue;
        const y = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]], v = (y[0] * d[0] + y[1] * d[1] + y[2] * d[2]) / det, r = (y[0] * e2[0] + y[1] * e2[1] + y[2] * e2[2]) / det;
        if (v >= -1e-6 && u + v <= 1 + 1e-6 && r > -0.03 && r < 0.06 && (o[2] + r * d[2]) * side[k] > -0.002) h.push({ r, m: mesh, t, w: [1 - u - v, u, v] });
      }
      P.push(o), hits.push(h);
    }
    const near = P.map((p, i) => P.map((q, j) => (side[i] === side[j] ? Math.exp(-((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2) / (2 * 0.012 ** 2)) : 0)));
    const top = h => h.reduce((a, b) => (a && a.r >= b.r ? a : b), null), way = l => l.map(h => h?.r ?? NaN);
    let on = hits.map(top), off = way(on), move;
    for (let it = 0; it < 4; it++) { // a layer more than 6 mm outside its neighbours' (a strap, a collar) does not count
      move = near.map(g => { let s = 0, w = 0; g.forEach((v, i) => { if (Number.isFinite(off[i])) (s += v * off[i]), (w += v); }); return s / Math.max(w, 1e-9); });
      if (it === 3) break;
      on = hits.map((h, k) => {
        const l = [];
        near[k].forEach((v, i) => { if (Number.isFinite(off[i]) && v > 0.05) for (let c = Math.ceil(8 * v); c > 0; c--) l.push(off[i]); });
        l.sort((x, y) => x - y);
        const mid = l.length ? (l[(l.length - 1) >> 1] + l[l.length >> 1]) / 2 : 0, ok = h.filter(e => e.r < mid + 0.006);
        return top(ok);
      });
      off = way(on);
    }
    const S = Float64Array.from(P.flatMap((p, k) => p.map((v, c) => v + move[k] * nX[3 * k + c]))), y = turned(baked, S);
    return { S, y, X: y.map((v, i) => v - move[(i / 3) | 0] * nX[i]), move, on: on.map(h => h && { m: h.m, ids: [0, 1, 2].map(k => meshes[h.m].triangles[h.t + k]), w: h.w }), missed: off.filter(v => !Number.isFinite(v)).length };
  }
}

// [[vertex, place()]] -> what the page needs of them (feedback.js): idx; per one the nodes it is a mix of (4) and how much of each
export function links(where) {
  const n = where.length, ids = new Uint16Array(4 * n), w = new Float32Array(4 * n);
  where.forEach(([, p], e) => p.ids.forEach((v, k) => ((ids[4 * e + k] = v), (w[4 * e + k] = p.w[k]))));
  return { idx: Int32Array.from(where, e => e[0]), ids, w };
}

// Between the nodes the moves bend like the skin does. Mixed straight from a triangle's three corners, every bend would gather on the
// edges of the model's triangles (9 mm): a net on a mesh that is finer than that. So each corner also brings the slope of the moves there,
// from the nodes around it; half of what the slopes add is right for anything quadratic. At a node nothing changes.
//   -> (ids, w, at): of the vertex at in links() -> [[node, weight]]
export function curve({ ref_X: X, ref_T: T, ref_mirror: { length: moving } }) {
  const n = X.length / 3, ring = Array.from({ length: n }, () => new Set()), N = new Float64Array(3 * n), slopes = [], add = (m, i, v) => m.set(i, (m.get(i) ?? 0) + v);
  for (let t = 0; t < T.length; t += 3) {
    const v = [T[t], T[t + 1], T[t + 2]], [e, f] = [1, 2].map(k => [0, 1, 2].map(c => X[3 * v[k] + c] - X[3 * v[0] + c])), x = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
    v.forEach((i, k) => { ring[i].add(v[(k + 1) % 3]).add(v[(k + 2) % 3]), x.forEach((d, c) => (N[3 * i + c] += d)); });
  }
  const slope = i => { // [[node, its part in the slope at node i (x, y, z)]]: least squares in the plane of the skin there
    const z = [0, 1, 2].map(c => N[3 * i + c]), l = Math.hypot(...z) || 1, m = z.map(v => v / l), s = Math.abs(m[0]) < 0.7 ? 0 : 1, a = [0, 1, 2].map(c => (c === s) - m[s] * m[c]), h = Math.hypot(...a), u = a.map(v => v / h), w = [m[1] * u[2] - m[2] * u[1], m[2] * u[0] - m[0] * u[2], m[0] * u[1] - m[1] * u[0]];
    let A = 0, B = 0, C = 0;
    const near = [...ring[i]].map(j => { const d = [0, 1, 2].map(c => X[3 * j + c] - X[3 * i + c]), x = d[0] * u[0] + d[1] * u[1] + d[2] * u[2], y = d[0] * w[0] + d[1] * w[1] + d[2] * w[2], r = 1 / (x * x + y * y); return (A += r * x * x), (B += r * x * y), (C += r * y * y), [j, x, y, r]; }), det = A * C - B * B;
    if (near.length < 3 || det < 1e-3) return []; // a corner of the sheet
    const g = near.map(([j, x, y, r]) => { const p = (r * (C * x - B * y)) / det, q = (r * (A * y - B * x)) / det; return [j, u.map((v, c) => p * v + q * w[c])]; });
    return [...g, [i, [0, 1, 2].map(c => -g.reduce((s, e) => s + e[1][c], 0))]];
  };
  return (ids, w, at = 0) => {
    const v = [0, 1, 2, 3].filter(k => w[at + k]).map(k => [ids[at + k], w[at + k]]), own = [0, 1, 2].every(k => ids[at + k] < moving && (ids[at + k] || w[at + k])); // not a made node (nodes.js), and no corner that stands still
    if (!own || v.length < 2) return v;
    const all = v.reduce((s, e) => s + e[1], 0), p = [0, 1, 2].map(c => v.reduce((s, [i, b]) => s + b * X[3 * i + c], 0) / all), sum = new Map(v);
    for (const [i, b] of v) for (const [j, g] of (slopes[i] ??= slope(i))) add(sum, j, (b / 2) * g.reduce((s, x, c) => s + x * (p[c] - X[3 * i + c]), 0));
    return [...sum].filter(([j, b]) => j < moving && Math.abs(b) > 1e-5);
  };
}

// Places of the cup frame (the placement's) in the turn's frame: the same place of the chest
export function turned({ b, Ai, turn: { A, b: b1 } }, P) {
  const M = mul3(A, Ai), out = new Float64Array(P.length);
  for (let i = 0; i < P.length; i += 3) out.set(apply3(M, b1, P[i] - b[0], P[i + 1] - b[1], P[i + 2] - b[2]), i);
  return out;
}
