// What is painted on the mesh moves less: a look, for the skin that a cup holds. The state, the bra's force and the contact's step know
// nothing of it. Per node of the model's skin (nodes.js):
//   move = standing + w (move - standing),   w = 1 - (1 - scale) S,   S: 1 where it is painted, eased to 0 over FADE past its edge
// standing: in the bra worn now, so a chest that is still keeps its shape. Without a bra nothing holds the skin: it moves as it is.
// It comes before the contact's dent and the ornaments (Nodes.shape()), so all of them go by the shape that shows.

export const SCALE = 0.7;
const FADE = 0.07, FLAT = 0.004; // m; m past a painted node that still count as painted: a coarse mesh has no vertex on every node
const smoothstep = x => ((x = Math.min(Math.max(x, 0), 1)), x * x * (3 - 2 * x));

export class Steady {
  // parts: per mesh idx, ids, w, share, paint (file.js nodesOf()); set: { scale, off }, read every frame
  constructor(breast, parts, set) {
    const { nodes: { mirror, basis }, pkg } = breast, cup = usual(pkg);
    this.parts = parts.map(({ idx, ids, w, share, paint }) => ({ ids: idx, on: ids, w, range: Float32Array.from(idx, v => smoothstep(share[v])), usual: Float32Array.from(idx, (_, e) => [0, 1, 2].reduce((s, k) => s + w[4 * e + k] * cup[ids[4 * e + k]], 0)), paint })); // usual: how far the cup the model was captured in covers it
    Object.assign(this, { breast, set, at: [...new Set([...basis.left, ...basis.right])].map(o => o / 3) }), (this.S = new Float32Array(this.at.length));
    this.paint(parts.map(p => p.paint));
  }

  paint(list) { // another one, per mesh: a number per vertex of the file, 0: nothing, else 1 + 65534 x the share
    this.any = false;
    this.parts.forEach((p, i) => { const v = Float32Array.from(p.ids, o => Math.max(list[i][o] - 1, 0) / 65534); (p.paint = v), (p.fade = v.map((x, e) => x * p.range[e])), (this.any ||= v.some(x => x)); }); // fade: for a view of it
    this.stale = true;
  }

  cover() { // S, from what is painted now
    const { breast: { nodes: { mirror }, pkg: { a: { ref_X: X } } }, parts, at, S } = this, n = mirror.length, sum = new Float32Array(n), of = new Float32Array(n), P = [], far = (FADE + FLAT) ** 2;
    for (const { on, w, paint } of parts) paint.forEach((v, e) => { for (let k = 4 * e; k < 4 * e + 3; k++) (sum[on[k]] += w[k]), (of[on[k]] += w[k] * v); });
    sum.forEach((s, v) => s > 0 && of[v] > 1e-3 * s && P.push(X[3 * v], X[3 * v + 1], X[3 * v + 2], of[v] / s));
    at.forEach((v, e) => {
      let most = 0;
      for (let i = 0; i < P.length; i += 4) { const d = (P[i] - X[3 * v]) ** 2 + (P[i + 1] - X[3 * v + 1]) ** 2 + (P[i + 2] - X[3 * v + 2]) ** 2; if (d < far && P[i + 3] > most) most = Math.max(most, P[i + 3] * smoothstep(1 - (Math.sqrt(d) - FLAT) / FADE)); }
      S[e] = most;
    });
    this.stale = false;
  }

  apply(U) {
    const { breast: b, set, at, S } = this, k = 1 - set.scale, e = b.old ? b.ease : 1;
    if (!this.any || !k || set.off) return;
    if (this.stale) this.cover();
    for (const [w] of [[b.worn], [b.old]]) if (w?.bra) w.still ??= b.nodes.moves(b.standing(w), new Float32Array(U.length));
    const [R, share, R0, share0] = [b.worn.still ?? U, b.worn.bra ? e : 0, b.old?.still ?? U, b.old?.bra ? 1 - e : 0]; // while one bra lets go and the next takes hold
    for (let i = 0; i < at.length; i++) if (S[i]) for (let o = 3 * at[i], c = o; c < o + 3; c++) U[c] += k * S[i] * (share * (R[c] - U[c]) + share0 * (R0[c] - U[c]));
  }
}

function usual({ a: { ref_X: X, ref_T: T, ref_mirror: mirror, cup_node: at }, cup: { hold } }) { // per node, 0..1: how far the cup the model was captured in covers it. The file has the area it takes there
  const area = new Float32Array(X.length / 3), to = new Float32Array(mirror.length);
  for (let t = 0; t < T.length; t += 3) {
    const [p, q, r] = [3 * T[t], 3 * T[t + 1], 3 * T[t + 2]], [a, b, c, d, e, f] = [q, r].flatMap(v => [0, 1, 2].map(k => X[v + k] - X[p + k]));
    for (let k = 0; k < 3; k++) area[T[t + k]] += Math.hypot(b * f - c * e, c * d - a * f, a * e - b * d) / 6;
  }
  at.forEach((v, i) => { const c = Math.min(hold[i] / area[v], 1); (to[v] = Math.max(to[v], c)), (to[mirror[v]] = Math.max(to[mirror[v]], c)); });
  return to;
}
