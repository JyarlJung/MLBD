// A model's and a character's arrays -> what the GPU reads. Nothing here depends on the page.
import { RUN, layouts, sizes } from "./shaders.js";

const states = run => sizes(run.a.q_off.length); // { NQ, HALF, .. } of the model
const R3 = [0, 1, 2], HP = 128; // the places per breast where the response table was measured

export function inverse(M, n) { // Gauss-Jordan with pivoting
  const A = Array.from({ length: n }, (_, i) => Float64Array.from({ length: 2 * n }, (_, j) => (j < n ? M[i * n + j] : j - n === i ? 1 : 0)));
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i][k]) > Math.abs(A[p][k])) p = i;
    [A[k], A[p]] = [A[p], A[k]];
    const d = A[k][k];
    for (let j = 0; j < 2 * n; j++) A[k][j] /= d;
    for (let i = 0; i < n; i++) if (i !== k && A[i][k]) { const f = A[i][k]; for (let j = 0; j < 2 * n; j++) A[i][j] -= f * A[k][j]; }
  }
  return Float64Array.from({ length: n * n }, (_, e) => A[(e / n) | 0][n + (e % n)]);
}
const mul = (A, B, n) => { const C = new Float64Array(n * n); for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) { const a = A[i * n + k]; if (a) for (let j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j]; } return C; };

// The step's matrices and the network in one buffer; what the bra changes in it comes from held(), contactStep(), scalars()
export class Step {
  constructor(net, run) { // the network, the model's arrays
    const pr = net.prior, F = a => Float64Array.from(a.flat(2)), { NQ } = states(run), L = (this.L = layouts(net, NQ)), { at } = L, C = (this.C = new Float32Array(L.size)), q = net.q_range, r = run.a.q_range;
    Object.assign(this, { net, run, NQ, A: F(pr.A), B: F(pr.B), S: F(pr.S) });
    for (const k of ["G", "Gc", "Gv", "Q0"]) C.set(F(pr[k]), at[k]);
    for (let k = 0; k < NQ; k++) (C[at.off + k] = -run.a.q_off[k]), (C[at.lo + k] = Math.max(q[0][k], r[k])), (C[at.hi + k] = Math.min(q[1][k], r[NQ + k]));
    for (const l of L.nets) net.mlp[`${l.k}.weight`].forEach((w, i) => C.set(w, l.W + l.w * i)), C.set(net.mlp[`${l.k}.bias`], l.b);
  }
  held(level) { // q0 + P (A q0 + B q-1 + S f - q0) as three matrices
    const { A, B, S, NQ, run: { a } } = this;
    if (level < 0) return Float32Array.from([...A, ...B, ...S]);
    const P = Float64Array.from(a.P.subarray(level * NQ * NQ, (level + 1) * NQ * NQ)), PA = mul(P, A, NQ);
    for (let i = 0; i < NQ; i++) for (let j = 0; j < NQ; j++) PA[i * NQ + j] += (i === j ? 1 : 0) - P[i * NQ + j];
    return Float32Array.from([...PA, ...mul(P, B, NQ), ...mul(P, S, NQ)]);
  }
  contactStep(level) { // what the step gives way, and its inverse (symmetric)
    const { NQ } = this, SP = level < 0 ? this.S : mul(Float64Array.from(this.run.a.P.subarray(level * NQ * NQ, (level + 1) * NQ * NQ)), this.S, NQ);
    return Float32Array.from([...SP, ...inverse(SP, NQ)]);
  }
  scalars({ level, lift, hold, press }) { return Float32Array.from(level < 0 ? [0, 0, 0, 0] : [this.run.a.bra_law[5] * lift, 1e3 * hold, 1e3 * press, 0]); } // N/m3
}

// The points the bra holds (HoldBra): the lining's points are among those hung on the chest, in the same order, so one kind is enough.
// -> { data (vec4s): 5 per point, then its rows of dx/dq for each breast that moves it, then per breast the transpose, w columns wide }
export function braPoints(run) {
  const { a } = run, { NQ, HALF } = states(run), n = a.hold_aw.length, J = a.hold_J, [pre, thick, , , toe] = a.bra_law, head = new Float32Array(20 * n), rows = [], next = [0, 0];
  if (thick < 0.5 || toe) console.warn("bra_law: a lining the shader does not have");
  let at = 5 * n, e = 0;
  for (let i = 0; i < n; i++) {
    const o = 20 * i, row = x => J.subarray((3 * i + x) * NQ, (3 * i + x + 1) * NQ), Y = a.hold_Y.subarray(6 * i, 6 * i + 6);
    const N = e < a.bra_pen.length && normalOf(R3.map(row), a.bra_Jn.subarray(NQ * e, NQ * e + NQ)); // null: no lining here
    if (N) head.set([...N, a.bra_pen[e] + pre], o), (head[o + 7] = a.bra_aw[e++]);
    head.set(Y.subarray(0, 3), o + 4), head.set(Y.subarray(3), o + 8), (head[o + 11] = a.hold_u0[i]), (head[o + 12] = a.hold_aw[i]), (head[o + 13] = a.hold_am[i]);
    for (const b of [0, 1]) {
      const h = Float32Array.from({ length: 3 * HALF }, (_, k) => J[(3 * i + ((k / HALF) | 0)) * NQ + b * HALF + (k % HALF)]), on = h.some(Boolean);
      (head[o + 16 + b] = on ? at : -1), (head[o + 18 + b] = on ? next[b]++ : -1);
      if (on) rows.push([b, head[o + 18 + b], h]), (at += (3 * HALF) / 4);
    }
  }
  if (e < a.bra_pen.length) throw new Error("lining points that are not hung on the chest");
  const w = 4 * RUN * Math.ceil((3 * Math.max(...next)) / (4 * RUN)), data = new Float32Array(4 * at + NQ * w);
  data.set(head);
  let o = 20 * n;
  for (const [b, c, h] of rows) { data.set(h, o), (o += h.length); for (let k = 0; k < 3 * HALF; k++) data[4 * at + (b * HALF + (k % HALF)) * w + 3 * c + ((k / HALF) | 0)] = h[k]; }
  return { data, n, w, runs: w / 4 / RUN, jt: at, toe: a.hold_law[0], grip: a.hold_law[1] };
}
function normalOf(J, t) { // n with n . J = t, null when there is none
  const NQ = t.length, d = (x, y) => { let s = 0; for (let k = 0; k < NQ; k++) s += x[k] * y[k]; return s; }, A = inverse(R3.flatMap(i => R3.map(j => d(J[i], J[j]))), 3), b = J.map(r => d(r, t)), n = R3.map(i => R3.reduce((s, j) => s + A[3 * i + j] * b[j], 0));
  let off = 0;
  for (let k = 0; k < NQ; k++) off += (n[0] * J[0][k] + n[1] * J[1][k] + n[2] * J[2][k] - t[k]) ** 2;
  return off < 1e-8 * d(t, t) ? n : null;
}

// The local shape keys of one breast at the carrier's vertices: rows x, y, z of K; null where they are next to nothing
const FAINT = 0.02;
function keyRows(keys, mir, K, side, nodes, w) {
  const { O, keys: K0 } = keys, r = new Float32Array(3 * K);
  nodes.forEach((v, e) => { if (w[e]) for (const c of R3) { const o = ((side ? mir[v] : v) * 3 + c) * K0, x = w[e] * (side && c === 2 ? -1 : 1); for (let j = 0; j < K; j++) r[c * K + j] += x * O[o + j]; } });
  return Math.hypot(...r) > FAINT * keys.largest ? r : null;
}
export function readKeys(man, data) { // O: columns of length 1, so the largest node's row says what counts
  const O = data.subarray(0, man.nodes * 3 * man.keys), I = data.subarray(man.nodes * 3 * man.keys);
  let largest = 0;
  for (let v = 0, n = 3 * man.keys; v < man.nodes; v++) { let s = 0; for (let j = v * n; j < v * n + n; j++) s += O[j] * O[j]; largest = Math.max(largest, s); }
  return { ...man, O, I, largest: Math.sqrt(largest) };
}

// The same from the arrays of a model's skin (weights/*.gpu.json)
export function skinKeys({ keys, nodes, points }, { O, I }) {
  const all = new Float32Array(O.length + I.length);
  return all.set(O), all.set(I, O.length), readKeys({ keys, nodes, points }, all);
}

// Where the contact is solved: every vertex of one skin layer. { count: per breast, then per entry y bone w (bind
// space), X (its place the room was measured at), away room area arm give, D (inward), J: dx/dq of its place, share: the 8 points of
// the response table (of its breast) that take its force for the dent }
function skinVertices({ man, a: s }) {
  const share = p => Array.from({ length: 8 }, (_, e) => [s.share[8 * p + e], s.share_w[8 * p + e]]);
  return { ...s, count: man.count, share };
}

// rest: an entry on the standing drawn surface (cup frame). The left breast's entries first; both blocks are filled up to np with
// empty ones (no area)
export function points(run, skin, keys, rest, K) {
  const { NQ, HALF } = states(run), e = skinVertices(skin), np = 4 * Math.ceil(Math.max(...e.count) / 4), N = 2 * np, from = [0, e.count[0]];
  const S = new ArrayBuffer(96 * N), F = new Float32Array(S), I = new Int32Array(S), inn = new Float32Array(2 * K * np), rows = [], P = new Float32Array(3 * N), arm = new Float32Array(N), inward = new Float32Array(3 * N), list = [];
  for (const s of [0, 1]) for (let i = 0; i < e.count[s]; i++) list.push({ s, p: from[s] + i, at: s * np + i });
  const D = p => e.D.subarray(3 * p, 3 * p + 3), J3 = (p, b) => Float32Array.from({ length: 3 * HALF }, (_, k) => e.J[(3 * p + ((k / HALF) | 0)) * NQ + b * HALF + (k % HALF)]), most = r => r.reduce((m, x) => Math.max(m, Math.abs(x)), 0);
  for (const r of list) (r.J = [0, 1].map(b => J3(r.p, b))), (r.f = r.J.map(j => { const d = D(r.p); return Float32Array.from({ length: HALF }, (_, k) => d[0] * j[k] + d[1] * j[HALF + k] + d[2] * j[2 * HALF + k]); })); // pushed along its inward normal only
  const large = list.reduce((m, r) => Math.max(m, most(r.J[r.s])), 0), top = list.reduce((m, r) => Math.max(m, most(r.f[r.s])), 0);
  for (const r of list) r.two = most(r.f[1 - r.s]) > 1e-3 * top;
  const both = 4 * Math.ceil(list.filter(r => r.two).length / 4), next = [both, both]; // the columns both breasts have come first
  let at = 0, shared = 0;
  const put = r => { rows.push(r), (at += r.length / 4); return at - r.length / 4; };
  for (const { s, p, at: i, J, f, two } of list) {
    const o = 24 * i, d = D(p), y = e.away.subarray(3 * p, 3 * p + 3), x = e.X.subarray(3 * p, 3 * p + 3), toward = -R3.reduce((t, c) => t + d[c] * y[c], 0), l = toward > 1e-6 ? 1 / toward : 0; // the depth the dish still takes: linear in the point's place
    F.set([...e.y.subarray(3 * p, 3 * p + 3), e.area[p], ...R3.map(c => y[c] * l), l ? l * (e.room[p] - R3.reduce((t, c) => t + y[c] * x[c], 0)) : 1], o);
    for (let k = 0; k < 4; k++) (I[o + 8 + k] = e.bone[4 * p + k]), (F[o + 12 + k] = e.w[4 * p + k]);
    const col = two ? shared++ : -1;
    for (const b of [0, 1]) {
      const on = two || b === s;
      (I[o + 16 + b] = two ? col : on ? next[b]++ : -1), (I[o + 18 + b] = on ? put(f[b]) : -1), (I[o + 20 + b] = b === s || most(J[b]) > 1e-3 * large ? put(J[b]) : -1);
    }
    (F[o + 22] = e.give[p]), (F[o + 23] = arm[i] = e.arm[p]), inward.set(d, 3 * i), P.set(rest.subarray(3 * p, 3 * p + 3), 3 * i);
    for (const [n, w] of e.share(p)) for (let k = 0; k < K; k++) for (const c of R3) inn[(s * K + k) * np + i % np] += w * d[c] * keys.I[(n * 3 + c) * keys.keys + k] * (s && c === 2 ? -1 : 1);
  }
  const inAt = put(inn), data = new Float32Array(4 * at);
  at = 0;
  for (const r of rows) data.set(r, at), (at += r.length);
  return { S, N, np, data, cols: 4 * Math.ceil(Math.max(...next) / 4), both, inAt, rest: P, arm, list, D: inward };
}

// The k of ids whose places in P are nearest to x: [id, distance^2], the nearest first
export function nearest(P, ids, x, k) {
  const l = Array.from({ length: k }, () => [-1, Infinity]);
  for (const p of ids) {
    const d = (P[3 * p] - x[0]) ** 2 + (P[3 * p + 1] - x[1]) ** 2 + (P[3 * p + 2] - x[2]) ** 2;
    if (d >= l[k - 1][1]) continue;
    let i = k - 1;
    for (; i && d < l[i - 1][1]; i--) l[i] = l[i - 1];
    l[i] = [p, d];
  }
  return l;
}

// Around a drawn vertex at x: the contact's entries [entry, share / area] of p (points()), none further than 14 mm off
export function around({ rest, N, list: L, S }) {
  const F = new Float32Array(S), none = Array(4).fill([N, 0]), ids = L.map(r => r.at);
  return x => {
    const l = nearest(rest, ids, x, 4);
    if (l[0][1] > 0.014 ** 2) return none;
    const g = l.map(e => Math.exp((l[0][1] - e[1]) / (2 * 0.004 ** 2))), s = g.reduce((s, t) => s + t, 0);
    return l.map(([p], k) => [p, g[k] / s / F[24 * p + 3]]);
  };
}

const SPREAD = 0.006; // m, as in the model's own
const smooth = x => ((x = Math.min(Math.max(x, 0), 1)), x * x * (3 - 2 * x));
// A drawn vertex at x (cup frame) against the contact's skin around it (Baker.layer() of it: S, move; sides: the entries of each breast):
// dir 3 (inwards), under | away 3, room | arm, take
export function way({ D, away, room, arm }, { S, move }, sides, x) {
  const l = nearest(S, sides[x[2] >= 0 ? 0 : 1], x, 6), g = l.map(e => Math.exp((l[0][1] - e[1]) / (2 * SPREAD ** 2))), s = g.reduce((s, v) => s + v, 0), n = [0, 0, 0], y = [0, 0, 0];
  let r = 0, under = 0, off = 0, arms = 0;
  l.forEach(([p], k) => {
    const w = g[k] / s;
    (r += w * room[p]), (arms += w * arm[p]), (off += w * move[p]);
    for (const c of R3) (n[c] += w * D[3 * p + c]), (y[c] += w * away[3 * p + c]), (under += w * D[3 * p + c] * (x[c] - S[3 * p + c])); // from the outermost layer inwards
  });
  const size = Math.hypot(...n), d = n.map(v => v / size), deep = Math.max(under, 0);
  return [...d, deep, ...y, r - (d[0] * y[0] + d[1] * y[1] + d[2] * y[2]) * (off - under), arms, 1 - smooth((Math.sqrt(l[0][1]) - 0.008 - deep) / 0.012)];
}

// How a drawn vertex at x is pushed out of a collider. r: way() -> the
// shader's 10 numbers, the room as points() has it
export function wayIn(r, x) {
  const to = -(r[0] * r[4] + r[1] * r[5] + r[2] * r[6]), s = to > 1e-6 ? 1 / to : 0;
  return [...r.slice(0, 4), r[4] * s, r[5] * s, r[6] * s, s * (r[7] - r[4] * x[0] - r[5] * x[1] - r[6] * x[2]), r[8], s ? r[9] : 0];
}

// The vertices the breasts move, the ring around them whose normals turn, and the ring those need. meshes: name -> { rest, normal (3 per
// vertex), index, joints, weights (4 per vertex), bones: number of each joint in one list for all, L, R: { idx, delta (HALF x idx x 3,
// bind space) }, dent: { K, idx, ids, w, B: cup frame -> bind space }, near(vertex): around(), pushed(vertex): wayIn() or null,
// twin (or none): per vertex the first one at its place: vertices split at a seam share one normal's turn }
export function vertices(run, keys, meshes, K) {
  const { HALF } = states(run), parts = [], rows = [], put = r => { const at = size; rows.push(r), (size += r.length / 4); return at; };
  let size = 0, n = 0;
  for (const [name, m] of meshes) {
    const { index } = m, nv = m.rest.length / 3, rec = new Int32Array(2 * nv).fill(-1), key = new Int32Array(2 * nv).fill(-1), moved = new Uint8Array(nv), ring = new Uint8Array(nv), set = new Int32Array(nv).fill(-1);
    ["L", "R"].forEach((side, s) => {
      const { idx: ids, delta: d } = m[side], count = ids.length;
      ids.forEach((v, i) => { moved[v] = 1; rec[2 * v + s] = put(Float32Array.from({ length: 3 * HALF }, (_, q) => d[3 * ((q % HALF) * count + i) + ((q / HALF) | 0)])); });
    });
    if (!moved.some(Boolean)) continue;
    const { K: KN, idx, ids, w, B: M } = m.dent;
    idx.forEach((v, i) => {
      if (!moved[v]) return;
      for (const s of [0, 1]) {
        const r = keyRows(keys, run.a.mirror, K, s, [...ids.subarray(KN * i, KN * i + KN)], w.subarray(KN * i, KN * i + KN));
        if (r) key[2 * v + s] = put(Float32Array.from(r, (_, q) => { const k = q % K, x = (q / K) | 0; return M[9 * i + 3 * x] * r[k] + M[9 * i + 3 * x + 1] * r[K + k] + M[9 * i + 3 * x + 2] * r[2 * K + k]; })); // bind space
      }
    });
    const F = [], rest = [];
    for (let t = 0; t < index.length; t += 3) if (moved[index[t]] || moved[index[t + 1]] || moved[index[t + 2]]) ring[index[t]] = ring[index[t + 1]] = ring[index[t + 2]] = 1;
    if (m.twin) { const on = new Set(m.twin.filter((_, v) => ring[v])); m.twin.forEach((w, v) => on.has(w) && (ring[v] = 1)); }
    for (let t = 0; t < index.length; t += 3) (ring[index[t]] || ring[index[t + 1]] || ring[index[t + 2]] ? F : rest).push(index[t], index[t + 1], index[t + 2]);
    const list = [];
    for (const v of F) if (set[v] < 0) (set[v] = n + list.length), list.push(v);
    parts.push({ name, list, base: n, tri: F.map(v => set[v]), others: Uint32Array.from(rest), rec, key, ring, moved: moved.reduce((s, x) => s + x, 0), m }), (n += list.length);
  }
  const V = new ArrayBuffer(144 * n), F = new Float32Array(V), I = new Int32Array(V), nrm = new Float32Array(8 * n), tri = Uint32Array.from(parts.flatMap(p => p.tri)), from = parts.flatMap(p => p.list.map(v => [p.name, v])), lists = Array.from({ length: n }, () => []), sum = new Float64Array(3 * n), pos = new Float32Array(3 * n), on = new Uint8Array(n);
  for (const { list, base, rec, key, ring, m } of parts) list.forEach((v, i) => {
    const o = 36 * (base + i), P = m.rest.subarray(3 * v, 3 * v + 3), all = m.weights.subarray(4 * v, 4 * v + 4).reduce((s, x) => s + x, 0);
    pos.set(P, 3 * (base + i)), F.set(P, o), (on[base + i] = ring[v]);
    m.near(v).forEach(([p, w], k) => ((I[o + 24 + k] = p), (F[o + 28 + k] = w)));
    for (let k = 0; k < 4; k++) (I[o + 4 + k] = m.bones[m.joints[4 * v + k]]), (F[o + 8 + k] = m.weights[4 * v + k] / all);
    I.set([rec[2 * v], rec[2 * v + 1], key[2 * v], key[2 * v + 1]], o + 12), (m.pushed(v) ?? []).forEach((x, k) => (F[o + (k < 8 ? 16 : 24) + k] = x)), nrm.set(m.normal.subarray(3 * v, 3 * v + 3), 8 * (base + i) + 4);
  });
  const root = Int32Array.from({ length: n }, (_, v) => v); // whose list a vertex's normal is summed over
  for (const { list, base, m: { twin } } of parts) if (twin) { const first = new Map(); list.forEach((v, i) => { if (!on[base + i]) return; if (!first.has(twin[v])) first.set(twin[v], base + i); root[base + i] = first.get(twin[v]); }); }
  for (let t = 0; t < tri.length; t += 3) {
    const [p, q, r] = R3.map(k => 3 * tri[t + k]), e = R3.map(c => pos[q + c] - pos[p + c]), f = R3.map(c => pos[r + c] - pos[p + c]), x = [e[1] * f[2] - e[2] * f[1], e[2] * f[0] - e[0] * f[2], e[0] * f[1] - e[1] * f[0]];
    for (const k of R3) { const v = root[tri[t + k]]; if (on[v]) { lists[v].push(tri[t + ((k + 1) % 3)], tri[t + ((k + 2) % 3)]); for (const c of R3) sum[3 * v + c] += x[c]; } }
  }
  const adj = [];
  let o = n + 1;
  for (let v = 0; v < n; v++) adj.push(o), (o += lists[root[v]].length);
  adj.push(o);
  for (let v = 0; v < n; v++) for (const w of lists[root[v]]) adj.push(w);
  for (let v = 0; v < n; v++) { const w = 3 * root[v], l = Math.hypot(sum[w], sum[w + 1], sum[w + 2]) || 1; for (const c of R3) nrm[8 * v + c] = sum[w + c] / l; }
  const data = new Float32Array(4 * Math.max(size, 1));
  let at = 0;
  for (const r of rows) data.set(r, at), (at += r.length);
  return { n, V, data, tri, adj: Uint32Array.from(adj), nrm, parts, from, rest: pos, ringed: on, moved: parts.reduce((s, p) => s + p.moved, 0), dented: parts.reduce((s, p) => s + p.key.filter((x, i) => i % 2 === 0 && (x >= 0 || p.key[i + 1] >= 0)).length, 0) };
}
