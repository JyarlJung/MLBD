// The baker: puts a trained model on a mesh. No training and no simulation, only geometry.
//
//   chest frame  meters from the chest bone along the character's up, front and left (its rest pose)
//   cup frame    the model's own frame: x up, y front, z left; the right breast is the left one with z mirrored
//   fit          cup = A chest + b
//
// Per vertex: how much it follows the breast (follow), where it sits in the model's tetrahedra (embed), and from both its
// displacement for each of the 49 basis vectors (1 mean + 24 quasi-static + 24 dynamic). Plus the contact points on the mesh.

export const FIT = { up: 0, front: 0, scale: 1, width: 1, height: 1, depth: 1, tilt: 0 };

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

// Points in a hash of cubes: the k nearest ones within reach
class Grid {
  constructor(P, cell) {
    Object.assign(this, { P, cell, map: new Map() });
    for (let i = 0; i < P.length / 3; i++) {
      const k = this.key(...[0, 1, 2].map(c => Math.floor(P[3 * i + c] / cell)));
      const l = this.map.get(k);
      l ? l.push(i) : this.map.set(k, [i]);
    }
  }
  key(x, y, z) { return ((x + 1024) * 2048 + y + 1024) * 2048 + z + 1024; }
  nearest(x, y, z, k, reach) { // -> [[index, squared distance], ...], nearest first
    const { P, cell } = this, c = [x, y, z].map(v => Math.floor(v / cell)), out = [];
    for (let r = 0; r * cell <= reach + cell; r++) {
      if (out.length === k && out[k - 1][1] <= ((r - 1) * cell) ** 2) break;
      for (let i = -r; i <= r; i++) for (let j = -r; j <= r; j++) for (let l = -r; l <= r; l += Math.max(Math.abs(i), Math.abs(j)) === r ? 1 : 2 * r || 1)
        for (const n of this.map.get(this.key(c[0] + i, c[1] + j, c[2] + l)) ?? []) {
          const d = (P[3 * n] - x) ** 2 + (P[3 * n + 1] - y) ** 2 + (P[3 * n + 2] - z) ** 2;
          if (out.length === k && d >= out[k - 1][1]) continue;
          let at = out.length;
          while (at && out[at - 1][1] > d) at--;
          out.splice(at, 0, [n, d]);
          if (out.length > k) out.pop();
        }
    }
    return out;
  }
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

export class Baker {
  constructor(pkg) {
    const { man, a } = (this.pkg = pkg), ns = (this.ns = a.sheet_X.length / 3);
    const half = Float32Array.from(a.outline, v => v * a.outline_scale[0]), n = half.length;
    this.outline = new Float32Array(2 * n);
    this.outline.set(half);
    for (let i = 0; i < n; i++) this.outline[n + i] = i % 3 === 2 ? -half[i] : half[i];
    this.outside = new Grid(this.outline, 0.008);
    this.normals = vertexNormals(a.nodes, a.surf, ns);
    this.sheetNormals = vertexNormals(a.sheet_X, a.surf, ns);
    this.sheet = new Grid(a.sheet_X, 0.006);
    const T = a.tets, C = new Float32Array((T.length / 4) * 3);
    for (let t = 0; t < T.length; t++) for (let c = 0; c < 3; c++) C[3 * (t >> 2) + c] += a.nodes[3 * T[t] + c] / 4;
    this.centers = new Grid(C, 0.006);
    this.tri = new Float32Array((a.surf.length / 3) * 4); // center and radius of the skin's triangles
    for (let t = 0; t < a.surf.length; t += 3) {
      const v = [0, 1, 2].map(k => this.node(a.surf[t + k])), c = [0, 1, 2].map(i => (v[0][i] + v[1][i] + v[2][i]) / 3);
      this.tri.set([...c, Math.max(...v.map(q => Math.hypot(q[0] - c[0], q[1] - c[1], q[2] - c[2])))], (4 * t) / 3);
    }
    this.targets = man.targets + man.modes;
  }

  node(i) { const X = this.pkg.a.nodes; return [X[3 * i], X[3 * i + 1], X[3 * i + 2]]; }

  sdf(name, q) { // a sampled distance; outside the samples: the nearest one
    const { a, man: { sdf: { lo, h, dims } } } = this.pkg, F = a[name], i = [], u = [];
    [q[0], q[1], Math.abs(q[2])].forEach((v, c) => { const x = Math.min(Math.max((v - lo[c]) / h, 0), dims[c] - 1.000001); (i[c] = Math.floor(x)), (u[c] = x - i[c]); });
    let s = 0;
    for (let k = 0; k < 8; k++) {
      const o = [k & 1, (k >> 1) & 1, k >> 2];
      s += o.reduce((w, e, c) => w * (e ? u[c] : 1 - u[c]), 1) * F[((i[0] + o[0]) * dims[1] + i[1] + o[1]) * dims[2] + i[2] + o[2]];
    }
    return s * a[`${name}_scale`][0];
  }

  // How much every vertex follows the breast: 1 where the breast's shape is nearer than the ribs', fading out along the surface.
  // p: chest frame, T: triangles, q: cup frame
  follow(p, T, q) {
    const { width, near } = this.pkg.man.follow, n = p.length / 3, ids = new Map(), weld = new Int32Array(n), f = [], cnt = [], first = [];
    for (let i = 0; i < n; i++) { // vertices split at seams are one
      const key = `${Math.round(p[3 * i] * 1e5)},${Math.round(p[3 * i + 1] * 1e5)},${Math.round(p[3 * i + 2] * 1e5)}`;
      let k = ids.get(key);
      if (k === undefined) ids.set(key, (k = f.length)), f.push(0), cnt.push(0), first.push(i);
      weld[i] = k;
      const x = [q[3 * i], q[3 * i + 1], q[3 * i + 2]], ribs = this.sdf("ribs", x), whole = this.sdf("tear", x);
      const d = whole > near + 0.004 ? whole : Math.sqrt(this.outside.nearest(...x, 1, 0.1)[0]?.[1] ?? 0.01); // far away the whole shape's distance does
      const t = whole < 0 && ribs >= 0 ? -d : d;
      (f[k] += t < near ? t - ribs : Math.abs(t - ribs) + 1e-3), cnt[k]++;
    }
    const m = f.length, next = Array.from({ length: m }, () => new Map()), dist = new Float64Array(m).fill(Infinity), queue = [];
    for (let i = 0; i < m; i++) f[i] /= cnt[i];
    const len = (a, b) => Math.hypot(...[0, 1, 2].map(c => p[3 * first[a] + c] - p[3 * first[b] + c]));
    for (let t = 0; t < T.length; t += 3) for (let e = 0; e < 3; e++) {
      const a = weld[T[t + e]], b = weld[T[t + ((e + 1) % 3)]];
      if (a !== b && !next[a].has(b)) { const l = len(a, b); next[a].set(b, l), next[b].set(a, l); }
    }
    for (let i = 0; i < m; i++) if (f[i] > 0) { // the boundary crosses these edges
      for (const [j, l] of next[i]) if (f[j] <= 0) dist[i] = Math.min(dist[i], (f[i] / (f[i] - f[j])) * l);
      if (dist[i] < width) queue.push(i);
    }
    while (queue.length) { // nearest first: only as far as the fade goes, so a plain list does
      let k = 0;
      for (let i = 1; i < queue.length; i++) if (dist[queue[i]] < dist[queue[k]]) k = i;
      const i = queue[k];
      (queue[k] = queue.at(-1)), queue.pop();
      for (const [j, l] of next[i]) if (f[j] > 0 && dist[i] + l < Math.min(dist[j], width)) { if (!queue.includes(j)) queue.push(j); dist[j] = dist[i] + l; }
    }
    return Float32Array.from(weld, k => (f[k] <= 0 ? 1 : 1 - smoothstep(dist[k] / width)));
  }

  // A cup point -> [[node, weight], ...]: inside a tetrahedron, or the nearest place of the skin
  embed(q) {
    if (Math.abs(q[2]) < 1e-6) { // on the midline both sides are as near: half of each
      const e = this.place([q[0], q[1], 1e-6]), { mirror } = this.pkg.a;
      return [...e.map(([n, w]) => [n, w / 2]), ...e.map(([n, w]) => [mirror[n], w / 2])];
    }
    return this.place(q);
  }

  place(q) {
    const { surf, nodes, tets } = this.pkg.a, { tri, normals: N } = this;
    let best = Infinity, at, bary;
    for (let t = 0; t < surf.length / 3; t++) {
      const far = Math.hypot(tri[4 * t] - q[0], tri[4 * t + 1] - q[1], tri[4 * t + 2] - q[2]) - tri[4 * t + 3];
      if (far >= best) continue;
      const v = [0, 1, 2].map(k => this.node(surf[3 * t + k])), b = closestOnTriangle(q, ...v), d = Math.hypot(...[0, 1, 2].map(c => b[0] * v[0][c] + b[1] * v[1][c] + b[2] * v[2][c] - q[c]));
      if (d < best) (best = d), (at = t), (bary = b);
    }
    const ids = [surf[3 * at], surf[3 * at + 1], surf[3 * at + 2]];
    let above = 0;
    for (let c = 0; c < 3; c++) above += (q[c] - ids.reduce((s, n, k) => s + bary[k] * nodes[3 * n + c], 0)) * ids.reduce((s, n, k) => s + bary[k] * N[3 * n + c], 0);
    if (above <= 0) for (const [t] of this.centers.nearest(...q, 24, 0.03)) {
      const n = [0, 1, 2, 3].map(k => tets[4 * t + k]), o = this.node(n[0]), e = [1, 2, 3].map(k => this.node(n[k]).map((v, c) => v - o[c]));
      const l = apply3(inv3([0, 1, 2].map(c => [e[0][c], e[1][c], e[2][c]])), [0, 0, 0], q[0] - o[0], q[1] - o[1], q[2] - o[2]), w = [1 - l[0] - l[1] - l[2], ...l];
      if (Math.min(...w) >= -1e-9) return n.map((v, k) => [v, w[k]]);
    }
    return ids.map((n, k) => [n, bary[k]]);
  }

  // meshes: [{ name, p (chest frame), triangles, carried (0..1 per vertex: 0 where an arm or the neck carries), back(v) (3x3, a
  // displacement in the chest frame -> the space the result should be in; null: the chest frame) }]
  bake(meshes, { A, b }) {
    const { a } = this.pkg, Ai = inv3(A), K = this.targets, nn = a.nodes.length / 3, out = [];
    const { basis: B, basis_scale: scale, mirror, reach } = a;
    for (const m of meshes) {
      const n = m.p.length / 3, q = new Float64Array(3 * n);
      for (let i = 0; i < n; i++) q.set(apply3(A, b, m.p[3 * i], m.p[3 * i + 1], m.p[3 * i + 2]), 3 * i);
      const share = this.follow(m.p, m.triangles, q).map((v, i) => v * m.carried[i]);
      const e = { name: m.name, vertices: n, share, q };
      const on = [...share.keys()].filter(i => share[i] > 1e-4), where = on.map(i => this.embed(q.subarray(3 * i, 3 * i + 3)));
      for (const side of ["L", "R"]) {
        const at = side === "L" ? k => k : k => mirror[k], keep = on.map((_, i) => i).filter(i => where[i].some(([k, w]) => w > 0 && reach[at(k)])), nk = keep.length;
        const idx = Int32Array.from(keep, i => on[i]), delta = new Float32Array(K * nk * 3), M = keep.map(i => (m.back ? mul3(m.back(on[i]), Ai) : Ai));
        for (let t = 0; t < K; t++) for (let v = 0; v < nk; v++) {
          const d = [0, 0, 0], k = scale[t] * share[idx[v]], o = 3 * (t * nk + v), W = M[v];
          for (const [node, w] of where[keep[v]]) { const s = 3 * (t * nn + at(node)); (d[0] += w * B[s]), (d[1] += w * B[s + 1]), (d[2] += w * B[s + 2]); }
          if (side === "R") d[2] = -d[2];
          for (let c = 0; c < 3; c++) delta[o + c] = k * (W[c][0] * d[0] + W[c][1] * d[1] + W[c][2] * d[2]);
        }
        e[side] = { idx, delta };
      }
      out.push(e);
    }
    return { meshes: out, A, b, Ai };
  }

  // ---- contact ----
  nearSheet(q) { // the 10 nearest sheet nodes, gaussian 4 mm, sum 1
    const d = this.sheet.nearest(...q, 11, 0.12), g = r => Math.exp(-(r - d[0][1]) / (2 * 0.004 ** 2)), cut = g(d.at(-1)[1]);
    const w = d.slice(0, 10).map(([, r]) => Math.max(g(r) - cut, 1e-12)), s = w.reduce((x, y) => x + y, 0);
    return d.slice(0, 10).map(([i], k) => [i, w[k] / s]);
  }

  // Per mesh the vertices that take the dent of a contact: sheet nodes and weights
  dents(baked) {
    return baked.meshes.map(({ share, q }) => {
      const idx = Int32Array.from([...share.keys()].filter(i => share[i] > 1e-3)), ids = new Int32Array(10 * idx.length), w = new Float32Array(10 * idx.length);
      idx.forEach((i, v) => this.nearSheet(q.subarray(3 * i, 3 * i + 3)).forEach(([n, x], k) => ((ids[10 * v + k] = n), (w[10 * v + k] = x * share[i]))));
      return { K: 10, idx, ids, w };
    });
  }

  // The model's contact points put on the mesh, along the sheet's normal to its outermost layer (smoothed over 12 mm): cup frame
  points(baked, meshes) {
    const { c_pts, sheet_X: X } = this.pkg.a, N = c_pts.length, nX = this.sheetNormals, P = [], hits = [];
    const soup = []; // triangles near the sheet
    baked.meshes.forEach(({ q }, m) => { const T = meshes[m].triangles; for (let t = 0; t < T.length; t += 3) { const v = [0, 1, 2].map(k => q.subarray(3 * T[t + k], 3 * T[t + k] + 3)); if (v.some(e => Math.abs(e[2]) < 0.25 && Math.abs(e[0]) < 0.35)) soup.push(v); } });
    for (let k = 0; k < N; k++) {
      const i = c_pts[k], o = [X[3 * i], X[3 * i + 1], X[3 * i + 2]], d = [nX[3 * i], nX[3 * i + 1], nX[3 * i + 2]], h = [];
      for (const [a, b, c] of soup) { // Moeller-Trumbore
        const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]], s = [o[0] - a[0], o[1] - a[1], o[2] - a[2]];
        const x = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]], det = e1[0] * x[0] + e1[1] * x[1] + e1[2] * x[2];
        if (Math.abs(det) < 1e-14) continue;
        const u = (s[0] * x[0] + s[1] * x[1] + s[2] * x[2]) / det;
        if (u < -1e-6 || u > 1 + 1e-6) continue;
        const y = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]], v = (y[0] * d[0] + y[1] * d[1] + y[2] * d[2]) / det, r = (y[0] * e2[0] + y[1] * e2[1] + y[2] * e2[2]) / det;
        if (v >= -1e-6 && u + v <= 1 + 1e-6 && r > -0.03 && r < 0.06 && (o[2] + r * d[2]) * Math.sign(o[2]) > -0.002) h.push(r);
      }
      P.push(o), hits.push(h);
    }
    const near = P.map(p => P.map(q => (p[2] * q[2] > 0 ? Math.exp(-((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 + (p[2] - q[2]) ** 2) / (2 * 0.012 ** 2)) : 0)));
    let off = hits.map(h => (h.length ? Math.max(...h) : NaN)), move;
    for (let it = 0; it < 4; it++) { // a layer more than 6 mm outside its neighbours' (a strap, a collar) does not count
      move = near.map(g => { let s = 0, w = 0; g.forEach((v, i) => { if (Number.isFinite(off[i])) (s += v * off[i]), (w += v); }); return s / Math.max(w, 1e-9); });
      if (it === 3) break;
      off = hits.map((h, k) => {
        const l = [];
        near[k].forEach((v, i) => { if (Number.isFinite(off[i]) && v > 0.05) for (let c = Math.ceil(8 * v); c > 0; c--) l.push(off[i]); });
        l.sort((x, y) => x - y);
        const mid = l.length ? (l[(l.length - 1) >> 1] + l[l.length >> 1]) / 2 : 0, ok = h.filter(r => r < mid + 0.006);
        return ok.length ? Math.max(...ok) : NaN;
      });
    }
    return { S: Float64Array.from(P.flatMap((p, k) => p.map((v, c) => v + move[k] * nX[3 * c_pts[k] + c]))), missed: off.filter(v => !Number.isFinite(v)).length };
  }
}

// The placement whose breasts and ribs lie best on the front of the torso (robust least squares, left-right symmetric)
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
    const f = asFit(x), { A, b } = placement(pkg, f), r = Q.map(p => { const q = apply3(A, b, p[0], p[1], p[2]); return Math.min(Math.max(Math.min(baker.sdf("tear", q), baker.sdf("ribs", q)) * f.scale, -0.03), 0.03) / 0.004; });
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
  return { fit, median: d[d.length >> 1], p90: d[Math.floor(d.length * 0.9)] };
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
