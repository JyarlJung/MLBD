// The breasts' shape on the model's own skin, the carrier's nodes: one table, the basis, for everything. The contact's points are some of
// these nodes (contact.js), a vertex of a mesh is a mix of them (mix(), feedback.js). m in the turn's frame (carrier.js).
import { curve } from "./carrier.js";
import { matrix } from "./simd.js";

export class Keys { // the moves of some nodes per unit of K numbers of the left breast; the right one's are the same, mirrored
  constructor(W, K, on, mirror) { // W: x, y, z of K each per node of on
    (this.M = matrix(W, K)), (this.left = Int32Array.from(on, v => 3 * v)), (this.right = Int32Array.from(on, v => 3 * mirror[v]));
  }
  add(U, x, right = false) {
    const y = this.M.run(x), to = right ? this.right : this.left, side = right ? -1 : 1;
    for (let e = 0, i = 0; e < to.length; e++, i += 3) { const o = to[e]; (U[o] += y[i]), (U[o + 1] += y[i + 1]), (U[o + 2] += side * y[i + 2]); }
  }
}

export class Nodes {
  constructor({ a, man }, made = null) { // made: what a character's ornaments and hanging cloth go by, new Made()
    const N = (this.N = a.ref_mirror.length), K = (this.K = man.modes), T = new Float32Array(3 * N * K);
    for (let k = 0; k < K; k++) for (let i = 0; i < 3 * N; i++) T[i * K + k] = a.basis_scale[k] * a.basis[k * 3 * N + i];
    const n = 3 * K, on = [...a.ref_mirror.keys()].filter(v => T.subarray(v * n, v * n + n).some(x => x)), W = new Float32Array(on.length * n); // the ones the left breast moves
    on.forEach((v, i) => W.set(T.subarray(v * n, v * n + n), i * n));
    Object.assign(this, { T, mirror: a.ref_mirror, basis: new Keys(W, K, on, a.ref_mirror), made, steady: null });
    this.U = new Float32Array(3 * (N + (made?.count ?? 0)));
    this.mix = curve(a); // of a vertex as its file has it -> [[node, weight]]
  }

  row(v, right) { // d (move of node v) / d (the numbers of one breast): x, y, z of K each
    const { K, T, mirror } = this, at = 3 * K * (right ? mirror[v] : v), r = Float32Array.from({ length: 3 * K }, (_, i) => T[at + i]);
    if (right) for (let k = 2 * K; k < 3 * K; k++) r[k] = -r[k];
    return r;
  }

  moves(state, U = this.U) { // every node's move at a state (off the mesh's own), without a dent
    const { K, basis } = this;
    return U.fill(0), basis.add(U, state.subarray(0, K)), basis.add(U, state.subarray(K), true), U;
  }

  // U for the page: the moves, less where it is painted so (steady: Steady, or null), then what presses into them (contact: Contact, or null),
  // then the made nodes
  shape(state, contact = null) {
    const { made, steady } = this, U = this.moves(state);
    steady?.apply(U), made?.before(U), contact?.dent(U), made?.after(U);
    return U;
  }
}

// Nodes that are made of the others every frame, so that a vertex on them is a mix like any other:
//   rigid  four per small piece (an ornament): the shift and the turns of the rigid body nearest to its vertices' moves; a dent only
//          shifts it, by its middle's. A vertex at r from the middle (chest frame) takes them 1, r.x, r.y, r.z times
//   hang   one per vertex of cloth that hangs between the vertices that touch the body: W times their moves
export class Made {
  // rigid: { from (per piece, into the vertices), ids, w (3 per vertex: its own place), r (3 per vertex), Hi (9 per piece), mid, midW (3
  // per piece: the middle's place) } or null; hang: [{ ids, w (3 per touching vertex), W }]; turn: { A, Ai }; N: the first number
  constructor(N, { rigid = null, hang = [], turn }) {
    const pieces = rigid ? rigid.from.length - 1 : 0;
    Object.assign(this, { N, rigid, pieces, A: turn.A, Ai: turn.Ai, was: new Float64Array(3 * pieces) });
    let at = N + 4 * pieces;
    this.hang = hang.map(({ ids, w, W }) => { const m = ids.length / 3, e = { ids, w, m, at, W: matrix(Float32Array.from(W), m), x: [0, 1, 2].map(() => new Float32Array(m)) }; at += W.length / m; return e; });
    this.count = at - N;
  }

  before(U) { // of the moves without the dent
    const { N, rigid: p, pieces, A, Ai, was } = this;
    for (let i = 0; i < pieces; i++) {
      const n = p.from[i + 1] - p.from[i], t = [0, 0, 0], l = [0, 0, 0];
      for (let v = p.from[i]; v < p.from[i + 1]; v++) {
        const m = mix(U, p.ids, p.w, 3 * v), [a, b, c] = Ai.map(r => r[0] * m[0] + r[1] * m[1] + r[2] * m[2]), x = p.r[3 * v], y = p.r[3 * v + 1], z = p.r[3 * v + 2];
        (t[0] += a / n), (t[1] += b / n), (t[2] += c / n), (l[0] += y * c - z * b), (l[1] += z * a - x * c), (l[2] += x * b - y * a);
      }
      const [x, y, z] = [0, 3, 6].map(o => p.Hi[9 * i + o] * l[0] + p.Hi[9 * i + o + 1] * l[1] + p.Hi[9 * i + o + 2] * l[2]);
      [t, [0, z, -y], [-z, 0, x], [y, -x, 0]].forEach((d, k) => A.forEach((r, c) => (U[3 * (N + 4 * i + k) + c] = r[0] * d[0] + r[1] * d[1] + r[2] * d[2]))); // w x each axis
      was.set(mix(U, p.mid, p.midW, 3 * i), 3 * i);
    }
  }

  after(U) {
    const { N, rigid: p, pieces, was } = this;
    for (let i = 0; i < pieces; i++) mix(U, p.mid, p.midW, 3 * i).forEach((v, c) => (U[3 * (N + 4 * i) + c] += v - was[3 * i + c]));
    for (const { ids, w, m, at, W, x } of this.hang) {
      for (let b = 0; b < m; b++) { const d = mix(U, ids, w, 3 * b); (x[0][b] = d[0]), (x[1][b] = d[1]), (x[2][b] = d[2]); }
      x.forEach((v, c) => { const y = W.run(v); for (let f = 0; f < y.length; f++) U[3 * (at + f) + c] = y[f]; });
    }
  }
}
const mix = (U, ids, w, o) => { const a = 3 * ids[o], b = 3 * ids[o + 1], c = 3 * ids[o + 2], p = w[o], q = w[o + 1], r = w[o + 2]; return [p * U[a] + q * U[b] + r * U[c], p * U[a + 1] + q * U[b + 1] + r * U[c + 1], p * U[a + 2] + q * U[b + 2] + r * U[c + 2]]; };
