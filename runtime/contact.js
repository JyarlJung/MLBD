// What presses into the breasts. Solved at points of the model's own skin (weights/NAME.contact.json, .bin), which are some of the nodes
// (nodes.js); nothing here is measured again for a character, only where its skin is.
//   in the step     every collider pushes the points in it along their inward normal; the answer goes into the state, before the network
//   on the screen   the same forces dent the skin around them (local keys, from the FEM's response), then every drawn vertex goes out of
//                   the collider by what is left (feedback.js; pushes())
// The skin gives way only as far as the ribs let it (room), softly at first (TOE).
import { Matrix4, Vector3 } from "three";
import { mul3, turned } from "./carrier.js";
import { inverse, mul } from "./linear.js";
import { Near, STRIDE } from "./near.js";
import { Keys } from "./nodes.js";
import { forces, stabilise } from "./shape.js";
import { SimdMLP, matrix } from "./simd.js";

const C3 = [0, 1, 2], smoothstep = x => ((x = Math.min(Math.max(x, 0), 1)), x * x * (3 - 2 * x));
export const TOE = 800; // Pa: below, a collider's stiffness is still growing
const CG = 4; // steps of the solver (preconditioned)
const NONE = { n: 0 };

export async function readContact(weights) { // of a model: its arrays, or null: made without them
  const at = weights.replace(/\.safetensors$/, ".contact"), r = await fetch(`${at}.json`);
  if (!r.ok) return null;
  const [man, bin] = await Promise.all([r.json(), fetch(`${at}.bin`).then(r => r.arrayBuffer())]);
  return unpack(man, bin);
}
export function unpack(man, bin) {
  const type = { i32: Int32Array, i16: Int16Array, u16: Uint16Array, f32: Float32Array };
  return { man, a: Object.fromEntries(Object.entries(man.arrays).map(([k, [t, from, shape]]) => [k, new type[t](bin, from, shape.reduce((x, y) => x * y, 1))])) };
}
export const belongs = (skin, pkg) => !!skin && skin.man.q_off.every((v, i) => v === pkg.a.q_off[i]);

export class Contact {
  // skin: { man, a } of the model's contact file; on: { y, bone, w, bones: [{ bone, inverse }] } of bind(); layer: { y, X } of Carrier.layer()
  constructor(pkg, { man: { count, keys }, a: s }, nodes, on, layer) {
    const { man, a } = pkg, n = s.area.length, K = nodes.K, NQ = 2 * K, half = count[0], J = new Float32Array(3 * n * NQ), D = p => s.D.subarray(3 * p, 3 * p + 3);
    Object.assign(this, { n, half, K, NQ, nodes, on, node: s.node, arm: s.arm, give: s.give, area: s.area, off: Float64Array.from(a.q_off, v => -v), pressed: 0, balls_: NONE });
    // the points' moves with the state, and along D: per breast, and whether the other one moves it too
    const f = [0, 1].map(e => Array.from({ length: n }, (_, p) => { const r = nodes.row(s.node[p], e === 1), d = D(p); for (const c of C3) J.set(r.subarray(c * K, c * K + K), (3 * p + c) * NQ + e * K); return Float32Array.from({ length: K }, (_, k) => d[0] * r[k] + d[1] * r[K + k] + d[2] * r[2 * K + k]); }));
    const most = r => r.reduce((m, x) => Math.max(m, Math.abs(x)), 0), top = f[0].slice(0, half).reduce((m, r) => Math.max(m, most(r)), 0);
    (this.J = matrix(J, NQ)), (this.f = f), (this.two = Uint8Array.from({ length: n }, (_, p) => (most(f[p < half ? 1 : 0][p]) > 1e-3 * top ? 1 : 0)));
    // how far a point may still go: away . x + room, linear in its place
    (this.away = new Float32Array(3 * n)), (this.room = new Float32Array(n));
    for (let p = 0; p < n; p++) {
      const y = s.away.subarray(3 * p, 3 * p + 3), x = layer.X.subarray(3 * p, 3 * p + 3), d = D(p), toward = -(d[0] * y[0] + d[1] * y[1] + d[2] * y[2]), l = toward > 1e-6 ? 1 / toward : 0;
      for (const c of C3) this.away[3 * p + c] = l * y[c];
      this.room[p] = l ? l * (s.room[p] - (y[0] * x[0] + y[1] * x[1] + y[2] * x[2])) : 1;
    }
    // what the step gives way: with the usual bra's hold whatever is worn
    const prior = Float64Array.from(a["prior.S"]), S = mul(stabilise(pkg, forces(pkg, { ...man.bra.worn, shape: null }), prior), prior, NQ);
    (this.S = matrix(Float32Array.from(S), NQ)), (this.stiff = Float32Array.from(inverse(S, NQ))), (this.H = matrix(new Float32Array(NQ * NQ), NQ)), (this.HW = this.H.W(0)), (this.wide = this.HW.length / NQ); // its rows are filled up
    const cols = 16 * Math.ceil(n / 16);
    (this.own = new Gram(K + 1, cols)), (this.cross = [0, 1].map(() => new Gram(K, cols)));
    // the dent: forces of one breast's points -> amounts of its local keys (the right one's as the left one sees them) -> the nodes
    this.into = [0, 1].map(e => {
      const from = e * half, m = e ? n - half : half, W = new Float32Array(keys * m);
      for (let p = from; p < from + m; p++) for (let i = 0; i < 8; i++) for (const c of C3) { const v = s.share_w[8 * p + i] * s.D[3 * p + c] * (e && c === 2 ? -1 : 1), o = (3 * s.share[8 * p + i] + c) * keys; for (let k = 0; k < keys; k++) W[k * m + p - from] += v * s.I[o + k]; }
      return matrix(W, m);
    });
    this.O = new Keys(Float32Array.from(s.O, (v, i) => v * s.O_scale[i % keys]), keys, [...nodes.mirror.keys()], nodes.mirror);
    // the points as the bones carry them
    (this.near = new Near(on, layer.y, s.arm, half)), (this.P = new Float32Array(12 * on.bones.length)), (this.T = new Matrix4()), (this.toCup = null);
    (this.base = new Float64Array(3 * n)), (this.x = new Float64Array(3 * n)), (this.d = new Float32Array(3 * n)), (this.force = new Float64Array(n)), (this.slope = new Float64Array(n));
  }

  // The colliders of a frame: the first n of B (near.js), the first `arms` of them the character's arms. toCup: world -> cup frame now
  frame(toCup, B, n, arms = 0) { (this.toCup = toCup), (this.got = n ? null : NONE), (this.want = [B, n, arms]); }
  get balls() { // the near ones, once a frame; the points are only placed for them
    if (!this.got) (this.bones(), (this.got = this.near.pick(...this.want))), this.got.n && this.place();
    return this.got;
  }

  pose() { this.bones(), this.place(); }
  bones() { const { P, on } = this; rows(P, on.bones, this.toCup, this.T), this.near.pose(P); }
  place() { // base: the points at the bones' pose
    const { on: { y, bone, w }, P, base, n } = this;
    for (let p = 0; p < n; p++) for (let r = 0; r < 3; r++) { let s = 0; for (let k = 4 * p; k < 4 * p + 4; k++) if (w[k]) { const o = 12 * bone[k] + 4 * r; s += w[k] * (P[o] * y[3 * p] + P[o + 1] * y[3 * p + 1] + P[o + 2] * y[3 * p + 2] + P[o + 3]); } base[3 * p + r] = s; }
  }

  // The force on every point along D and its slope, the points moved by d -> how many are pressed
  forces({ n: nb, data: B }, d) {
    const { n, base, x, away, room, arm, give, area, force, slope } = this;
    let on = 0;
    force.fill(0), slope.fill(0);
    for (let i = 0; i < 3 * n; i++) x[i] = base[i] + d[i];
    for (let j = 0; j < nb; j++) {
      const o = STRIDE * j, c0 = B[o], c1 = B[o + 1], c2 = B[o + 2], r = B[o + 3], X0 = B[o + 4], X1 = B[o + 5], X2 = B[o + 6], Y0 = B[o + 7], Y1 = B[o + 8], Y2 = B[o + 9], h0 = B[o + 10], h1 = B[o + 11], h2 = B[o + 12], k = B[o + 14], isArm = B[o + 15] > 0;
      const Z0 = X1 * Y2 - X2 * Y1, Z1 = X2 * Y0 - X0 * Y2, Z2 = X0 * Y1 - X1 * Y0, far = (Math.hypot(h0, h1, h2) + r) ** 2, t = TOE / k;
      for (let p = 0, i = 0; p < n; p++, i += 3) {
        const a = x[i] - c0, b = x[i + 1] - c1, c = x[i + 2] - c2;
        if (a * a + b * b + c * c > far) continue;
        const u = Math.abs(a * X0 + b * X1 + c * X2) - h0, v = Math.abs(a * Y0 + b * Y1 + c * Y2) - h1, w = Math.abs(a * Z0 + b * Z1 + c * Z2) - h2;
        const u0 = Math.max(u, 0), v0 = Math.max(v, 0), w0 = Math.max(w, 0), dist = Math.sqrt(u0 * u0 + v0 * v0 + w0 * w0) + Math.min(Math.max(u, v, w), 0) - r;
        if (dist >= 0) continue;
        const dp = Math.min(-dist, Math.max(away[i] * x[i] + away[i + 1] * x[i + 1] + away[i + 2] * x[i + 2] + room[p], 0));
        if (dp <= 0) continue;
        const g = isArm ? arm[p] : 1, e = give[p] * g, q = (e * k) / (2 * t); // e: the skin's own give under it
        let pr, sl;
        if (dp >= t + q * t * t) (sl = k / (1 + e * k)), (pr = (dp - 0.5 * t) * sl);
        else { const y = (2 * dp) / (1 + Math.sqrt(1 + 4 * q * dp)), s = (k * y) / t; (pr = 0.5 * s * y), (sl = s / (1 + e * s)); }
        if (g * pr > force[p]) (force[p] = g * pr), (slope[p] = g * sl);
      }
    }
    for (let p = 0; p < n; p++) if (force[p] > 0) (force[p] *= area[p]), (slope[p] *= area[p]), on++;
    return on;
  }

  step(w) { // w: the linear step's state; adds what the colliders make of it: one Newton step
    const { balls, n, half, NQ, K, off, own, cross, force, slope, f, two, HW: H, wide: L } = this;
    if (!balls.n || !this.forces(balls, this.J.run(w.map((v, k) => v + off[k])))) return w;
    const col = [[], []], both = [], h = new Float64Array(NQ);
    for (let p = 0; p < n; p++) if (slope[p] > 1e-12) (two[p] ? both : col[p < half ? 0 : 1]).push(p);
    for (let r = 0; r < NQ; r++) H.set(this.stiff.subarray(r * NQ, r * NQ + NQ), r * L);
    const put = e => (p, c, A, st) => { const y = Math.sqrt(slope[p]), j = f[e][p]; for (let k = 0, o = c; k < K; k++, o += st) A[o] = y * j[k]; };
    for (const e of [0, 1]) { // a breast with itself, and the forces on it
      const l = [...both, ...col[e]], row = put(e);
      if (!l.length) continue;
      const G = own.fill(l, (p, c, A, st) => (row(p, c, A, st), (A[c + K * st] = force[p] / Math.sqrt(slope[p]))));
      for (let r = 0; r <= K; r++) { const m = Math.min(r + 1, K), y = own.times(own.A.subarray(G.st * r, G.st * (r + 1)), G, m); for (let k = 0; k < m; k++) if (r < K) (H[(e * K + r) * L + e * K + k] += y[k]), r !== k && (H[(e * K + k) * L + e * K + r] += y[k]); else h[e * K + k] = y[k]; }
    }
    if (both.length) { // across: only the points both breasts carry
      const [X, Y] = cross, gx = X.fill(both, put(0)), gy = Y.fill(both, put(1));
      for (let r = 0; r < K; r++) { const y = Y.times(X.A.subarray(gx.st * r, gx.st * (r + 1)), gy, K); for (let k = 0; k < K; k++) (H[r * L + K + k] += y[k]), (H[(K + k) * L + r] += y[k]); }
    }
    const x = new Float64Array(NQ), r = h, times = (M, v) => Float64Array.from(M.run(v)), dot = (a, b) => { let v = 0; for (let i = 0; i < NQ; i++) v += a[i] * b[i]; return v; };
    let z = times(this.S, r), p = z.slice(), rz = dot(r, z);
    for (let it = 0; ; it++) { const a = times(this.H, p), al = rz / Math.max(dot(p, a), 1e-30); for (let k = 0; k < NQ; k++) (x[k] += al * p[k]), (r[k] -= al * a[k]); if (it === CG - 1) break; z = times(this.S, r); const q = dot(r, z), be = q / Math.max(rz, 1e-30); rz = q; for (let k = 0; k < NQ; k++) p[k] = z[k] + be * p[k]; }
    for (let k = 0; k < NQ; k++) if (Number.isFinite(x[k])) w[k] += x[k];
    return w;
  }

  dent(U) { // U: the nodes' moves at the displayed state (nodes.js); adds the dent to them. pressed: N in all
    const { balls, n, half, node, d, force } = this;
    this.pressed = 0;
    if (!balls.n) return;
    for (let p = 0; p < n; p++) { const o = 3 * node[p]; (d[3 * p] = U[o]), (d[3 * p + 1] = U[o + 1]), (d[3 * p + 2] = U[o + 2]); }
    if (!this.forces(balls, d)) return;
    for (const e of [0, 1]) {
      const F = force.subarray(e ? half : 0, e ? n : half), sum = F.reduce((s, v) => s + v, 0);
      if (sum) this.O.add(U, this.into[e].run(F), e === 1);
      this.pressed += sum;
    }
  }
}

export function rows(P, bones, toCup, T) { // 12 numbers per bone: rest -> cup frame
  bones.forEach((b, i) => { const e = T.multiplyMatrices(toCup, b.bone.matrixWorld).multiply(b.inverse).elements; for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) P[12 * i + 4 * r + c] = e[4 * c + r]; });
}

class Gram { // rows x columns, filled anew for the pressed points: a row times all rows, with the network's kernel
  constructor(r, c) { (this.m = matrix(new Float32Array(r * c), c)), (this.A = this.m.W(0)), (this.r = r); }
  fill(list, put) { const c = Math.ceil(list.length / 16), st = 16 * c; this.A.fill(0, 0, st * this.r), list.forEach((p, k) => put(p, k, this.A, st)); return { c, st }; }
  times(x, { c }, rows) { return this.m.part(x, rows, c); }
}

// ---- a character's skin ----
// The places the contact is solved at, bound to the bones as the triangle each lies on: { y (where every bone is at rest), bone, w: 4
// each, bones: [{ bone, inverse }] }. layer: Carrier.layer(); parts: Character.mesh()es; baked: { A, b, Ai, meshes: [{ q }] }
export function bind(layer, parts, { b, Ai, meshes }, frame) {
  const N = layer.S.length / 3, bones = [], y = new Float32Array(3 * N), bone = new Int32Array(4 * N), weight = new Float32Array(4 * N);
  const number = (bone, inverse) => { let k = bones.findIndex(e => e.bone === bone && e.inverse.elements.every((v, i) => Math.abs(v - inverse.elements[i]) < 1e-4)); if (k < 0) (k = bones.length), bones.push({ bone, inverse }); return k; };
  for (let p = 0; p < N; p++) {
    const S = layer.S.subarray(3 * p, 3 * p + 3), on = layer.on[p] ?? nearestVertex(meshes, S), { skeleton, geometry: { attributes: { skinIndex: J, skinWeight: W } } } = parts[on.m].source, w = new Map();
    on.ids.forEach((v, k) => { let all = 0; for (let c = 0; c < 4; c++) all += W.getComponent(v, c); for (let c = 0; c < 4; c++) { const j = J.getComponent(v, c); w.set(j, (w.get(j) ?? 0) + (on.w[k] * W.getComponent(v, c)) / all); } });
    const top = [...w].sort((a, b) => b[1] - a[1]).slice(0, 4), sum = top.reduce((s, e) => s + e[1], 0), M = new Matrix4();
    M.elements.fill(0);
    for (const [j, x] of top) new Matrix4().multiplyMatrices(skeleton.bones[j].matrixWorld, skeleton.boneInverses[j]).elements.forEach((v, i) => (M.elements[i] += (x / sum) * v));
    const d = C3.map(i => S[i] - b[i]);
    new Vector3(...Ai.map(r => r[0] * d[0] + r[1] * d[1] + r[2] * d[2])).applyMatrix4(frame).applyMatrix4(M.invert()).toArray(y, 3 * p);
    top.forEach(([j, x], c) => ((bone[4 * p + c] = number(skeleton.bones[j], skeleton.boneInverses[j])), (weight[4 * p + c] = x / sum)));
  }
  return { y, bone, w: weight, bones };
}

function nearestVertex(meshes, S) {
  let best = Infinity, on;
  meshes.forEach(({ q: P }, m) => { for (let v = 0; v < P.length / 3; v++) { const d = (P[3 * v] - S[0]) ** 2 + (P[3 * v + 1] - S[1]) ** 2 + (P[3 * v + 2] - S[2]) ** 2; if (d < best) (best = d), (on = { m, ids: [v], w: [1] }); } });
  return on;
}

// Moves of the vertices idx, turned cup frame -> the space of part.back: 9 numbers each
export function space(part, idx, { turn }) { const M = new Float32Array(9 * idx.length); idx.forEach((v, i) => M.set(mul3(part.back(v), turn.Ai).flat(), 9 * i)); return M; }

const REACH = 0.014, WIDE = 0.004, SPREAD = 0.006; // m: points further away press nothing here; how their forces and their skin mix in between
// How the drawn vertices idx (q: every vertex's place in the cup frame) go out of a collider: per vertex by, part: the four points whose
// forces make the pressure there (4 each); row: dir 3 (inwards), under: m below the outermost layer | away 3, room (as above) | arm, take
export function pushes({ man: { count }, a: s }, layer, baked, q, idx) {
  const m = idx.length, n = s.area.length, by = new Uint16Array(4 * m), part = new Float32Array(4 * m), row = new Float32Array(10 * m), at = turned(baked, Float64Array.from({ length: 3 * m }, (_, i) => q[3 * idx[(i / 3) | 0] + (i % 3)]));
  const Y = Float32Array.from(layer.y), S = Float32Array.from(layer.S), a = new Nearest(4), b = new Nearest(6);
  for (let i = 0; i < m; i++) {
    const x = at.subarray(3 * i, 3 * i + 3), v = 3 * idx[i];
    a.find(Y, 0, n, x[0], x[1], x[2]);
    if (a.d[0] <= REACH ** 2) {
      let all = 0;
      for (let k = 0; k < 4; k++) all += Math.exp((a.d[0] - a.d[k]) / (2 * WIDE ** 2));
      for (let k = 0; k < 4; k++) (by[4 * i + k] = a.id[k]), (part[4 * i + k] = Math.exp((a.d[0] - a.d[k]) / (2 * WIDE ** 2)) / all / s.area[a.id[k]]);
    }
    const left = q[v + 2] >= 0;
    b.find(S, left ? 0 : count[0], left ? count[0] : n, q[v], q[v + 1], q[v + 2]);
    let all = 0, room = 0, arm = 0, off = 0, under = 0;
    const d = [0, 0, 0], y = [0, 0, 0];
    for (let k = 0; k < 6; k++) all += Math.exp((b.d[0] - b.d[k]) / (2 * SPREAD ** 2));
    for (let k = 0; k < 6; k++) {
      const p = b.id[k], w = Math.exp((b.d[0] - b.d[k]) / (2 * SPREAD ** 2)) / all;
      (room += w * s.room[p]), (arm += w * s.arm[p]), (off += w * layer.move[p]);
      for (const c of C3) (d[c] += w * s.D[3 * p + c]), (y[c] += w * s.away[3 * p + c]), (under += w * s.D[3 * p + c] * (q[v + c] - S[3 * p + c]));
    }
    const l = Math.hypot(...d), deep = Math.max(under, 0);
    for (const c of C3) d[c] /= l;
    const toward = -(d[0] * y[0] + d[1] * y[1] + d[2] * y[2]), t = toward > 1e-6 ? 1 / toward : 0; // the layer it lies on is off that much more than the vertex is under it
    row.set([...d, deep, t * y[0], t * y[1], t * y[2], t * (room + toward * (off - under) - (y[0] * x[0] + y[1] * x[1] + y[2] * x[2])), arm, t ? 1 - smoothstep((Math.sqrt(b.d[0]) - 0.008 - deep) / 0.012) : 0], 10 * i);
  }
  return { by, part, row };
}
class Nearest { // the k places of P next to one, the nearest first: id, d (distance^2)
  constructor(k) { (this.k = k), (this.id = new Int32Array(k)), (this.d = new Float64Array(k)); }
  find(P, from, to, x, y, z) {
    const { k, id, d } = this;
    d.fill(Infinity);
    for (let p = from, o = 3 * from; p < to; p++, o += 3) {
      const a = P[o] - x, b = P[o + 1] - y, c = P[o + 2] - z, e = a * a + b * b + c * c;
      if (e >= d[k - 1]) continue;
      let i = k - 1;
      for (; i && e < d[i - 1]; i--) (d[i] = d[i - 1]), (id[i] = id[i - 1]);
      (d[i] = e), (id[i] = p);
    }
  }
}
