// The character's own arms as colliders: a capsule along each upper arm, forearm and hand, as thick as its mesh is there.
import { Vector3 } from "three";

const THICK = [0.1, 0.18], USUAL = 0.14; // of a limb's length: the radii taken from the mesh (a wide sleeve is not the arm), and without one
const HAND = [0.4, 0.83]; // without fingers the hand is this much of the forearm's length; its radius, of the forearm's
const MIDDLE = [0.2, 0.8]; // the part of a limb that is measured
const OUTER = 0.9; // this share of its skin lies within the radius: a limb is not round, and what touches first is where it is thick

export class Arms {
  constructor(body, meshes) { // the Humanoid and the Character's meshes, standing at rest
    this.list = ["L", "R"].flatMap(s => {
      const [upper, lower, hand] = ["upperArm", "lowerArm", "hand"].map(k => body.nodes.get(`${k}_${s}`)), tip = [3, 2, 1].map(i => body.nodes.get(`middle${i}_${s}`)).find(Boolean);
      if (!upper || !lower || !hand) return [];
      const r = [[upper, lower], [lower, hand]].map(([a, b]) => thickness(a, b, meshes));
      return [{ a: upper, b: lower, r: r[0] }, { a: lower, b: hand, r: r[1] }, { a: hand, b: tip, from: lower, r: HAND[1] * r[1] }];
    });
  }

  collide(breast, toCup, stiff) { // Breast.own of a frame. stiff: Pa per m of depth
    const at = o => new Vector3().setFromMatrixPosition(o.matrixWorld), p = new Vector3(), q = new Vector3();
    for (const { a, b, from, r } of this.list) {
      p.copy(at(a)), b ? q.copy(at(b)) : q.copy(p).addScaledVector(p.clone().sub(at(from)), HAND[0]);
      p.applyMatrix4(toCup), q.applyMatrix4(toCup);
      const X = q.clone().sub(p), l = X.length(), Y = new Vector3();
      if (l < 1e-6) continue;
      Y.setComponent(Math.abs(X.divideScalar(l).x) < 0.6 ? 0 : 1, 1), Y.addScaledVector(X, -X.dot(Y)).normalize();
      breast.add(p.add(q).multiplyScalar(0.5).toArray(), r * breast.scale, [l / 2, 0, 0], X.toArray(), Y.toArray(), stiff);
    }
  }
}

function thickness(a, b, meshes) { // m: how far the skin that goes with the limb is from the line a -> b
  const own = new Set(), A = new Vector3().setFromMatrixPosition(a.matrixWorld), d = new Vector3().setFromMatrixPosition(b.matrixWorld).sub(A), l = d.length(), v = new Vector3(), far = [];
  (function take(o) { if (o !== b) own.add(o), o.children.forEach(take); })(a);
  d.divideScalar(l);
  for (const m of meshes) {
    const { position, skinIndex: J, skinWeight: W } = m.geometry.attributes, on = m.skeleton.bones.map(o => own.has(o));
    if (!on.includes(true)) continue;
    for (let i = 0; i < position.count; i++) {
      let w = 0;
      for (let k = 0; k < 4; k++) if (on[J.getComponent(i, k)]) w += W.getComponent(i, k);
      if (w < 0.5) continue;
      m.applyBoneTransform(i, v.fromBufferAttribute(position, i)).applyMatrix4(m.matrixWorld).sub(A);
      const t = v.dot(d);
      if (t > MIDDLE[0] * l && t < MIDDLE[1] * l) far.push(v.addScaledVector(d, -t).length());
    }
  }
  const [least, most] = THICK.map(x => x * l);
  return far.length ? Math.min(Math.max(far.sort((x, y) => x - y)[Math.floor(OUTER * far.length)], least), most) : USUAL * l;
}
