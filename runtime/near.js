// Which colliders the contact gets: one sphere around each breast, and the exact distance from it to the collider's own shape, a rounded
// box: a long capsule passing by does not count as near for its length. The arms have spheres of their own around the points that take
// their pressure (not the thin layer beside the breast).
//   a collider, STRIDE numbers, cup frame: middle 3, rounding r | axis X 3, Y 3 (Z = X x Y) | half sizes 3 without r | -, stiffness k (Pa
//   per m of depth), 1 for an arm
export const STRIDE = 16, MAX = 32; // colliders at most: the nearest ones
export const SWING = 0.075; // m the points may leave their standing sphere (47 mm without a bra, landing)
const TAKES = 0.02; // the part of the arms' pressure below which a point takes none

export class Near {
  // y, bone, w: the contact's points on the bones (contact.js bind), rest: where they stand, arm: what they take of the arms, half: how
  // many of them are the left breast's
  constructor({ y, bone, w }, rest, arm, half) {
    const n = arm.length, P = Float32Array.from(rest), side = s => Array.from({ length: s ? n - half : half }, (_, i) => i + s * half);
    const around = ids => {
      const at = v => P.subarray(3 * v, 3 * v + 3), c = [0, 0, 0], far = () => ids.reduce((b, v) => { const p = at(v), d = Math.hypot(p[0] - c[0], p[1] - c[1], p[2] - c[2]); return d > b[1] ? [v, d] : b; }, [-1, -1]);
      for (let i = 0; i < 1000; i++) { const p = at(far()[0]); for (let k = 0; k < 3; k++) c[k] += (p[k] - c[k]) / (i + 1); } // the smallest one around them (Badoiu, Clarkson)
      const edge = new Set(); // the outermost points all around: enough to follow the bones
      for (let i = 0; i < 128; i++) { const y = 1 - (2 * i + 1) / 128, r = Math.sqrt(1 - y * y), a = i * 2.39996323, d = [r * Math.cos(a), y, r * Math.sin(a)]; edge.add(ids.reduce((b, v) => { const p = at(v), x = p[0] * d[0] + p[1] * d[1] + p[2] * d[2]; return x > b[1] ? [v, x] : b; }, [-1, -Infinity])[0]); }
      const stand = far()[1];
      return { c, r: stand, stand, edge: [...edge].map(v => ({ p: y.slice(3 * v, 3 * v + 3), j: bone.slice(4 * v, 4 * v + 4), w: w.slice(4 * v, 4 * v + 4) })) };
    };
    (this.all = [0, 1].map(s => around(side(s)))), (this.arm = [0, 1].map(s => side(s).filter(p => arm[p] >= TAKES)).filter(ids => ids.length).map(around));
  }

  pose(M) { // the bones' matrices, 12 numbers each: the clavicles carry skin along
    for (const s of [...this.all, ...this.arm]) {
      s.r = s.stand;
      for (const { p, j, w } of s.edge) {
        let d = 0;
        for (let r = 0; r < 3; r++) { let x = 0; for (let k = 0; k < 4; k++) if (w[k]) { const o = 12 * j[k] + 4 * r; x += w[k] * (M[o] * p[0] + M[o + 1] * p[1] + M[o + 2] * p[2] + M[o + 3]); } d += (x - s.c[r]) ** 2; }
        s.r = Math.max(s.r, Math.sqrt(d));
      }
    }
  }

  gap(B, o, arm) { // m between the collider at o of B and the nearer breast's sphere, below 0: near
    const X = [B[o + 4], B[o + 5], B[o + 6]], Y = [B[o + 7], B[o + 8], B[o + 9]], Z = [X[1] * Y[2] - X[2] * Y[1], X[2] * Y[0] - X[0] * Y[2], X[0] * Y[1] - X[1] * Y[0]];
    let least = Infinity;
    for (const { c, r } of arm ? this.arm : this.all) {
      const d = [c[0] - B[o], c[1] - B[o + 1], c[2] - B[o + 2]], out = [X, Y, Z].map((a, k) => Math.max(Math.abs(a[0] * d[0] + a[1] * d[1] + a[2] * d[2]) - B[o + 10 + k], 0));
      least = Math.min(least, Math.hypot(...out) - B[o + 3] - r - SWING);
    }
    return least;
  }

  pick(B, count, arms) { // the first `arms` are the arms -> { n, data }: the near ones, the MAX nearest in their own order; dropped: near ones left out
    let ids = [];
    for (let j = 0; j < count; j++) { const g = this.gap(B, STRIDE * j, j < arms); if (g < 0) ids.push([j, g]); }
    this.dropped = Math.max(ids.length - MAX, 0);
    if (this.dropped) ids = ids.sort((a, b) => a[1] - b[1]).slice(0, MAX).sort((a, b) => a[0] - b[0]);
    const data = new Float32Array(STRIDE * ids.length);
    ids.forEach(([j], i) => (data.set(B.subarray(STRIDE * j, STRIDE * (j + 1)), STRIDE * i), (data[STRIDE * i + 15] = j < arms ? 1 : 0)));
    return { n: ids.length, data };
  }
}
