// A hand on the pointer: it stays just off the breasts under the pointer, and presses in and closes while the button is held.
// Everything here is in the chest frame, on the shape at rest, so the dent the hand makes does not move the hand.
import { BufferAttribute, BufferGeometry, CapsuleGeometry, DoubleSide, Group, Matrix4, Mesh, MeshBasicMaterial, MeshStandardMaterial, Raycaster, SphereGeometry, Vector3 } from "three";

export const GLASS = new MeshStandardMaterial({ color: 0x6aa9ff, transparent: true, opacity: 0.35, roughness: 0.4, depthWrite: false }); // the hand and the host's plate
const GAP = 0.012; // m off the skin
const SINK = 0.4, TAIL = 0.04; // of the palm's thickness: how deep the skin may stand in it before the ribs stop it; m: half of the palm's tail
const FOLLOW = 3.5, PRESS = 2; // Hz of the critically damped springs
const UP = new Vector3(1, 0, 0);

// The hand, in units of the size r. Axes: N out of the skin, U along the fingers, S = U x N (the thumb's side).
const HAND = {
  palm: { half: [0.8, 0.9], rad: 0.5 }, // half sizes along S, U (without the rounding); the rounding = half the thickness
  curl: [[0.15, 0.6], [0.25, 1.2]], // per segment, the bend toward the palm's side [open, closed] (rad off the palm's plane)
  fingers: [ // base: [s, u] on the palm; yaw: [open, closed] rad from U toward S; len: the two segments; rad
    { base: [-0.85, 1.0], yaw: [-0.25, -0.05], len: [1.1, 1.0], rad: 0.4 },
    { base: [-0.3, 1.0], yaw: [-0.08, -0.02], len: [1.3, 1.2], rad: 0.4 },
    { base: [0.3, 1.0], yaw: [0.08, 0.02], len: [1.4, 1.3], rad: 0.4 },
    { base: [0.85, 1.0], yaw: [0.25, 0.05], len: [1.2, 1.15], rad: 0.4 },
    { base: [0.9, -0.4], yaw: [1.2, 0.6], len: [1.1, 0.9], rad: 0.5 }, // the thumb
  ],
};

export class Touch {
  // parts: [{ position, normal (arrays at rest), index, share (0..1 per vertex: how far it follows the breast) }]
  constructor(parts, settings) {
    this.s = settings; // { sizeMm, depthMm, stiff (Pa per m of depth) }
    this.parts = parts.map(p => {
      const g = new BufferGeometry().setAttribute("position", new BufferAttribute(p.position, 3)).setAttribute("normal", new BufferAttribute(p.normal, 3)).setIndex(new BufferAttribute(p.index, 1)), on = new Set(p.index);
      return { ...p, on: [...on].filter(i => p.share[i] > 0.5), used: [...on], mesh: new Mesh(g, new MeshBasicMaterial({ side: DoubleSide })) };
    });
    // the pieces at r = 1, in the order pose() gives them: the palm, then two segments per finger
    const { palm } = HAND, [a, b] = palm.half;
    this.mesh = new Group().add(new Mesh(plate(a, b, palm.rad), GLASS));
    for (const f of HAND.fingers) for (const l of f.len) this.mesh.add(new Mesh(new CapsuleGeometry(f.rad, l, 8, 16), GLASS));
    for (const k of this.mesh.children) k.renderOrder = 1e4; // over the character's see-through parts, whatever the shader
    this.mesh.visible = false;
    (this.caster = new Raycaster()), (this.inverse = new Matrix4());
    let tip = -Infinity;
    for (const p of this.parts) for (const i of p.on) if (p.position[3 * i + 2] > 0 && p.position[3 * i + 1] > tip) (tip = p.position[3 * i + 1]), this.take(p, i); // the left one's front
    this.stop();
  }

  get r() { return this.s.sizeMm / 1000; }

  take(p, i) { (this.at ??= new Vector3()).fromArray(p.position, 3 * i), (this.out ??= new Vector3()).fromArray(p.normal, 3 * i).normalize(); }

  stop() { // lifted, at rest where it was last sent
    if (!this.at) return;
    Object.assign(this, { held: false, x: this.goal(), v: new Vector3(), n: this.out.clone(), press: 0, dpress: 0 }), (this.mesh.visible = false);
    this.u = this.tangent(UP.clone());
  }

  tangent(u) { // laid into the plane across n; z instead where n is along it
    u.addScaledVector(this.n, -u.dot(this.n));
    return u.lengthSq() < 1e-6 ? this.tangent(u.set(0, 0, 1)) : u.normalize();
  }

  aim(ray, toWorld) { // the place under the pointer; off the breasts, the nearest one on them
    const { ray: r } = this.caster;
    r.copy(ray).applyMatrix4(this.inverse.copy(toWorld).invert());
    const hit = this.parts.flatMap(p => this.caster.intersectObject(p.mesh, false).map(h => ({ ...h, p }))).sort((a, b) => a.distance - b.distance)[0];
    if (hit && [hit.face.a, hit.face.b, hit.face.c].every(i => hit.p.share[i] > 0.5)) { // the hand's middle under the pointer: back along the ray until it is off the skin
      const x = hit.point.clone();
      let skin = this.nearest(x);
      for (let k = 0; k < 16 && this.r + GAP - skin.d > 1e-4; k++) x.addScaledVector(r.direction, skin.d - this.r - GAP), (skin = this.nearest(x));
      this.out.copy(skin.n);
      return void this.at.copy(x).addScaledVector(this.out, -this.r - GAP);
    }
    let best = Infinity;
    const w = new Vector3();
    for (const p of this.parts) for (const i of p.on) {
      w.fromArray(p.position, 3 * i);
      const d = hit ? w.distanceToSquared(hit.point) : r.distanceSqToPoint(w);
      if (d < best) (best = d), this.take(p, i);
    }
  }

  goal() { return this.clear(this.at.clone().addScaledVector(this.out, this.r + GAP)); }

  clear(x) { // moved out until it is off the skin everywhere
    for (let k = 0; k < 6; k++) {
      const { d, n } = this.nearest(x), lack = this.r + 0.8 * GAP - d;
      if (lack < 1e-4) break;
      x.addScaledVector(n, lack);
    }
    return x;
  }

  nearest(x) { // the skin vertex next to x: its distance and normal
    const { pos, ball, from } = (this.near ??= this.blocks()), X = x.x, Y = x.y, Z = x.z, far = i => (pos[3 * i] - X) ** 2 + (pos[3 * i + 1] - Y) ** 2 + (pos[3 * i + 2] - Z) ** 2;
    let e = this.last ?? 0, best = far(e), d1 = Math.sqrt(best); // near the last answer most of the time
    for (let b = 0, o = 0; b < from.length - 1; b++, o += 4) {
      if ((ball[o] - X) ** 2 + (ball[o + 1] - Y) ** 2 + (ball[o + 2] - Z) ** 2 >= (d1 + ball[o + 3]) ** 2) continue;
      for (let i = from[b]; i < from[b + 1]; i++) { const d = far(i); if (d < best) (best = d), (e = i), (d1 = Math.sqrt(d)); }
    }
    return (this.last = e), { d: d1, n: new Vector3().fromArray(this.near.nrm, 3 * e).normalize() };
  }

  blocks(cell = 0.02) { // the skin's vertices by cells of 2 cm, each with a ball around it, so that most are passed over at once
    const cells = new Map();
    for (const p of this.parts) for (const i of p.used) { const a = p.position, k = [0, 1, 2].map(c => Math.floor(a[3 * i + c] / cell)).join(); if (!cells.has(k)) cells.set(k, []); cells.get(k).push([p, i]); }
    const all = [...cells.values()], pos = new Float32Array(3 * all.flat().length), nrm = new Float32Array(pos.length), ball = new Float32Array(4 * all.length), from = [0];
    all.forEach((list, b) => {
      const at = from[b], c = [0, 0, 0]; let r = 0;
      list.forEach(([p, i], k) => { for (let j = 0; j < 3; j++) (pos[3 * (at + k) + j] = p.position[3 * i + j]), (nrm[3 * (at + k) + j] = p.normal[3 * i + j]), (c[j] += p.position[3 * i + j] / list.length); });
      for (let k = 0; k < list.length; k++) r = Math.max(r, Math.hypot(...c.map((v, j) => pos[3 * (at + k) + j] - v)));
      ball.set([...c, r + 1e-6], 4 * b), from.push(at + list.length);
    });
    return { pos, nrm, ball, from };
  }

  move(dt) {
    if (!this.at) return;
    const to = this.goal(), n = 4, h = dt / n, w = 2 * Math.PI * FOLLOW, u = 2 * Math.PI * PRESS;
    for (let k = 0; k < n; k++) {
      this.v.addScaledVector(to.clone().sub(this.x), h * w * w).multiplyScalar(1 / (1 + 2 * w * h)), this.x.addScaledVector(this.v, h);
      (this.dpress = (this.dpress + h * u * u * ((this.held ? 1 : 0) - this.press)) / (1 + 2 * u * h)), (this.press += h * this.dpress);
    }
    this.clear(this.x), this.n.lerp(this.out, 1 - Math.exp(-w * dt)).normalize();
    this.tangent(this.u.lerp(UP, 1 - Math.exp(-dt))); // carried along the skin, drifting back to up
  }

  // The pieces with the palm's middle at c, closed by t (0 open .. 1 closed): [{ c, r, half, u, v }], rounded boxes with the
  // half sizes along u, v, u x v. The palm first, then two capsules per finger (u along the segment).
  pose(c, t) {
    const { r, n: N, u: U } = this, S = new Vector3().crossVectors(U, N), mix = a => a[0] + (a[1] - a[0]) * t;
    const { palm } = HAND, out = [{ c: c.clone(), r: palm.rad * r, half: [palm.half[0] * r, palm.half[1] * r, 0], u: S, v: U.clone() }];
    for (const f of HAND.fingers) {
      const yaw = mix(f.yaw), fwd = U.clone().multiplyScalar(Math.cos(yaw)).addScaledVector(S, Math.sin(yaw)), side = new Vector3().crossVectors(fwd, N);
      const at = c.clone().addScaledVector(S, f.base[0] * r).addScaledVector(U, f.base[1] * r);
      f.len.forEach((l, j) => {
        const a = mix(HAND.curl[j]), d = fwd.clone().multiplyScalar(Math.cos(a)).addScaledVector(N, -Math.sin(a));
        out.push({ c: at.clone().addScaledVector(d, (l * r) / 2), r: f.rad * r, half: [(l * r) / 2, 0, 0], u: d, v: side });
        at.addScaledVector(d, l * r); // where the next segment starts
      });
    }
    return out;
  }

  collide(breast) { // the colliders of this frame, and the hand where it is
    if (!this.at) return;
    const { r } = this, { fit, scale, skin } = breast, t = this.press, R = HAND.palm.rad * r;
    // the palm's face where the ball's was: its middle that much further in
    const c = this.x.clone().addScaledVector(this.n, R - r - t * (GAP + this.s.depthMm / 1000));
    let lack = 0; // the open hand off the skin where it curves: the ends of every piece
    const w = new Vector3();
    for (const p of this.pose(c, t)) for (const [axis, h] of [[p.u, p.half[0]], [p.v, p.half[1]]]) if (h > 0) for (const e of [-1, 1])
      lack = Math.max(lack, p.r + 0.8 * GAP - this.nearest(w.copy(p.c).addScaledVector(axis, e * h)).d);
    c.addScaledVector(this.n, (1 - t) * lack);
    const D = this.n.clone().transformDirection(fit), q = c.clone().applyMatrix4(fit);
    skin.place(breast.shown); // as it was last drawn
    const floor = t > 0.01 ? skin.bed(q.toArray(), R * scale, D.toArray(), SINK * R * scale) : null;
    if (floor < 0) c.copy(q.addScaledVector(D, -floor)).applyMatrix4(this.inverse.copy(fit).invert()); // the ribs stop it
    const pieces = this.pose(c, t);
    pieces.forEach((p, i) => {
      const o = p.c.clone().applyMatrix4(fit), X = p.u.clone().transformDirection(fit), Y = p.v.clone().transformDirection(fit), h = p.half.map(v => v * scale);
      Y.addScaledVector(X, -X.dot(Y)).normalize(); // the fit may shear
      if (!i) (h[2] = TAIL), o.addScaledVector(D, TAIL); // the palm with a tail out of the body: the skin cannot be behind it (third axis taken as X x Y)
      breast.add(o.toArray(), p.r * scale, h, X.toArray(), Y.toArray(), this.s.stiff);
    });
    this.show(pieces);
  }

  show(pieces) { // the meshes onto the pieces
    const m = new Matrix4(), z = new Vector3();
    pieces.forEach((p, i) => {
      const k = this.mesh.children[i], [x, y] = i ? [p.v, p.u] : [p.u, p.v]; // a capsule's length is along its y
      k.position.copy(p.c), k.quaternion.setFromRotationMatrix(m.makeBasis(x, y, z.crossVectors(x, y))), k.scale.setScalar(this.r);
    });
    this.mesh.visible = true;
  }

  dispose() {
    this.mesh.removeFromParent();
    for (const k of this.mesh.children) k.geometry.dispose();
    for (const p of this.parts) p.mesh.geometry.dispose(), p.mesh.material.dispose();
  }
}

function plate(a, b, rad) { // a sphere pulled apart by a along x and b along y: the rounded plate, with the sphere's normals
  const g = new SphereGeometry(rad, 32, 16), p = g.attributes.position, pull = (v, h) => v + (v > 1e-9 ? h : v < -1e-9 ? -h : 0);
  for (let i = 0; i < p.count; i++) p.setXY(i, pull(p.getX(i), a), pull(p.getY(i), b));
  return g;
}
