// The model's skin on a character: the places where the GPU solves the contact, moved with the state here too, for what comes up
// to the breasts (a hand, a plate). Places and moves in the turn's frame (bake.js upright)
export class Skin {
  // s: the arrays of weights/*.gpu.json; count: its entries per breast; layer: Baker.layer() of them
  constructor({ J, room, away }, count, { y, X }) {
    Object.assign(this, { J, away, X, count, room0: room, N: room.length, nq: J.length / room.length / 3, base: Float64Array.from(y), S: Float64Array.from(y), room: Float64Array.from(room) });
  }

  place(q) { // S: the places at the state q, room: how far they may still go toward the ribs
    const { N, nq, J, S, base, room, room0, X, away } = this;
    for (let i = 0, o = 0; i < 3 * N; i++) { let s = base[i]; for (let k = 0; k < nq; k++, o++) s += J[o] * q[k]; S[i] = s; }
    for (let p = 0, i = 0; p < N; p++, i += 3) room[p] = Math.max(room0[p] + away[i] * (S[i] - X[i]) + away[i + 1] * (S[i + 1] - X[i + 1]) + away[i + 2] * (S[i + 2] - X[i + 2]), 0);
  }

  tip(side) { // the standing breast's foremost place; 0: left, 1: right
    const { base: B, count } = this;
    let at = side * count[0];
    for (let p = at; p < side * count[0] + count[side]; p++) if (B[3 * p + 1] > B[3 * at + 1]) at = p;
    return B.subarray(3 * at, 3 * at + 3);
  }

  // The rib cage under a ball at q (radius r) that came in against D, a fixed direction out of the body: how far its centre is above
  // its lowest place, the skin (at the last place()) pushed down by its whole room, and sink m into the ball. null: no skin there
  bed(q, r, D, sink) {
    const { N, S, room, away } = this, w2 = Math.max(r, 0.015) ** 2, at = q[0] * D[0] + q[1] * D[1] + q[2] * D[2];
    let W = 0, skin = 0, deep = 0;
    for (let p = 0, i = 0; p < N; p++, i += 3) {
      const out = away[i] * D[0] + away[i + 1] * D[1] + away[i + 2] * D[2];
      if (out < 0.3) continue; // the skin facing the ball
      const x = S[i] - q[0], y = S[i + 1] - q[1], z = S[i + 2] - q[2], z0 = x * D[0] + y * D[1] + z * D[2], l2 = x * x + y * y + z * z - z0 * z0;
      if (l2 > w2) continue;
      const w = (1 - l2 / w2) ** 2 + 1e-6;
      (W += w), (skin += w * (z0 + at)), (deep += w * room[p] / out);
    }
    return W ? at - r - (skin - deep) / W + sink : null;
  }
}
