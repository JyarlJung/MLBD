// Normals of a mesh whose vertices move in a part of it: the turn of the recomputed vertex normal, applied to the authored one.
export const place = (P, i) => `${Math.round(P[3 * i] * 1e5)},${Math.round(P[3 * i + 1] * 1e5)},${Math.round(P[3 * i + 2] * 1e5)}`;

export class Normals {
  constructor(geometry, moved) { // moved: vertex indices
    const T = geometry.index.array, pos = (this.pos = geometry.attributes.position), n = pos.count, hit = new Uint8Array(n), ring = new Uint8Array(n);
    this.nrm = geometry.attributes.normal;
    for (const i of moved) hit[i] = 1;
    for (let t = 0; t < T.length; t += 3) if (hit[T[t]] || hit[T[t + 1]] || hit[T[t + 2]]) ring[T[t]] = ring[T[t + 1]] = ring[T[t + 2]] = 1;
    const ids = new Map(), group = new Int32Array(n); // vertices split at seams share one sum
    for (let i = 0; i < n; i++) { const k = place(pos.array, i); if (!ids.has(k)) ids.set(k, ids.size); group[i] = ids.get(k); }
    const near = new Uint8Array(ids.size), F = [];
    for (let i = 0; i < n; i++) if (ring[i]) near[group[i]] = 1;
    for (let t = 0; t < T.length; t += 3) if (near[group[T[t]]] || near[group[T[t + 1]]] || near[group[T[t + 2]]]) F.push(T[t], T[t + 1], T[t + 2]);
    (this.F = Int32Array.from(F)), (this.group = group), (this.acc = new Float64Array(3 * ids.size));
    this.W = Int32Array.from([...ring.keys()].filter(i => ring[i]));
    this.sums();
    this.rest = new Float32Array(3 * this.W.length), this.own = new Float32Array(3 * this.W.length);
    this.W.forEach((i, k) => {
      const g = 3 * group[i], a = this.acc, l = Math.hypot(a[g], a[g + 1], a[g + 2]) || 1;
      for (let c = 0; c < 3; c++) (this.rest[3 * k + c] = a[g + c] / l), (this.own[3 * k + c] = this.nrm.array[3 * i + c]);
    });
  }

  sums() { // area weighted
    const { F, group, acc, pos: { array: p } } = this;
    acc.fill(0);
    for (let f = 0; f < F.length; f += 3) {
      const a = 3 * F[f], b = 3 * F[f + 1], c = 3 * F[f + 2], ux = p[b] - p[a], uy = p[b + 1] - p[a + 1], uz = p[b + 2] - p[a + 2], vx = p[c] - p[a], vy = p[c + 1] - p[a + 1], vz = p[c + 2] - p[a + 2];
      const x = uy * vz - uz * vy, y = uz * vx - ux * vz, z = ux * vy - uy * vx;
      for (let k = 0; k < 3; k++) { const g = 3 * group[F[f + k]]; (acc[g] += x), (acc[g + 1] += y), (acc[g + 2] += z); }
    }
  }

  update() {
    const { W, rest: a, own: v, nrm, acc, group } = this, out = nrm.array;
    this.sums();
    for (let k = 0, e = 0; k < W.length; k++, e += 3) { // Rodrigues: the turn a -> b on v
      const g = 3 * group[W[k]], l = Math.hypot(acc[g], acc[g + 1], acc[g + 2]) || 1, b0 = acc[g] / l, b1 = acc[g + 1] / l, b2 = acc[g + 2] / l;
      const cx = a[e + 1] * b2 - a[e + 2] * b1, cy = a[e + 2] * b0 - a[e] * b2, cz = a[e] * b1 - a[e + 1] * b0, d = a[e] * b0 + a[e + 1] * b1 + a[e + 2] * b2;
      const f = (cx * v[e] + cy * v[e + 1] + cz * v[e + 2]) / (1 + Math.max(d, -0.999)), i = 3 * W[k];
      out[i] = v[e] * d + cy * v[e + 2] - cz * v[e + 1] + cx * f;
      out[i + 1] = v[e + 1] * d + cz * v[e] - cx * v[e + 2] + cy * f;
      out[i + 2] = v[e + 2] * d + cx * v[e + 1] - cy * v[e] + cz * f;
    }
    nrm.needsUpdate = true;
  }
}
