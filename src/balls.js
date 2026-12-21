// Balls thrown at the breasts: free spheres with a mass that the breast pushes back. Their way back is part of the contact solve
// (contact.js "give"), so ball and breast settle one step together. World space, moved by the dynamics steps only.
// Newmark:  x1 = x + h v + h^2 / 4 (a + a1) + h^2 / 2 g,  v1 = v + h / 2 (a + a1) + h g,  a1 = push / m
// The rib cage stops them where the points' room ends (contact.js bed). They meet the breasts only, nothing else of the body.
import { Group, Matrix3, Matrix4, Mesh, MeshStandardMaterial, SphereGeometry, Vector3 } from "three";
import { STRIDE } from "./contact.js";

export const ballSettings = () => ({ speed: 2.5, massG: 60, sizeMm: 35, stiffness: 5e5, guard: true });
const MAX_BALLS = 12, LIFE = 6, FADE = 0.4; // s of dynamics time
const G = 9.81, WALL = 0.2; // restitution of the rib cage
const DEEP = 0.8; // radii: how far into the skin (where it was) a ball gets within a step, whatever its speed
export const CORE = 0.4, TAIL = 0.04; // radii a ball sinks in at most, however soft; m: half of its tail

export class Balls {
  constructor(s) {
    (this.s = s), (this.list = []), (this.group = new Group());
    (this.L = new Matrix3()), (this.Li = new Matrix3()), (this.inv = new Matrix4()), (this._v = new Vector3());
  }

  // at: the aimed point (world), from: unit vector from the camera to it. Starts up to 0.5 m before it, with the arc that meets it
  shoot(at, from, reach) {
    const { speed, massG, sizeMm, stiffness } = this.s, r = sizeMm / 1000, d = Math.min(0.5, reach - 0.05), T = d / speed;
    const x = at.clone().addScaledVector(from, -d), v = from.clone().multiplyScalar(speed);
    v.y += (G * T) / 2;
    const mesh = new Mesh(new SphereGeometry(r, 32, 16), GLASS);
    mesh.renderOrder = 2;
    mesh.position.copy(x);
    this.group.add(mesh);
    if (this.list.length >= MAX_BALLS) this.drop(0);
    this.list.push({ x, x0: x.clone(), v, a: new Vector3(), m: massG / 1000, r, k: stiffness, age: 0, mesh, f: 0, peak: 0 });
  }

  drop(i) { const [b] = this.list.splice(i, 1); b.mesh.removeFromParent(), b.mesh.geometry.dispose(); }
  clear() { while (this.list.length) this.drop(0); }

  // One dynamics step, around the contact's: before = where each would be without this step's push, after = with it.
  // add(p, r, k, give, D): a collider in the cup frame, D = out of the body; toCup, scale: world -> cup
  before(h, contact, toCup, scale, add) {
    const { L, Li, inv, _v: w } = this;
    L.setFromMatrix4(toCup), Li.copy(L).invert(), inv.copy(toCup).invert();
    contact.skin();
    for (const b of this.list) {
      b.x0.copy(b.x);
      b.x.addScaledVector(b.v, h).addScaledVector(b.a, (h * h) / 4);
      b.x.y -= (G * h * h) / 2;
      const p0 = w.copy(b.x0).applyMatrix4(toCup).toArray(), p1 = w.copy(b.x).applyMatrix4(toCup).toArray(), r = b.r * scale;
      const t = b.D ? 1 : contact.meets(p0, p1, (1 - DEEP) * r); // a fast ball waits there for the rest of the step
      b.p = p0.map((v, c) => v + t * (p1[c] - v)), (b.rc = r), (b.hit = false);
      if (t < 1) b.D = contact.outward(b.p); // kept until it is off the skin
      this.stop(b, contact);
      const D = b.D ?? contact.outward(b.p);
      (b.give = ((h * h) / (4 * b.m)) * scale * scale);
      b.o = add(b.p, r, b.k, b.give, D) * STRIDE;
    }
  }

  stop(b, contact) { // not below the bed the skin has there
    const bed = b.D && contact.bed(b.p, b.rc, b.D, CORE * b.rc);
    if (bed?.floor < 0 && this.s.guard) (b.p = b.p.map((v, c) => v - bed.floor * b.D[c])), (b.hit = true);
    return bed;
  }

  after(h, contact) {
    const { L, Li, inv, _v: w } = this;
    for (let i = this.list.length - 1; i >= 0; i--) {
      const b = this.list[i], push = contact.push(b.o), q = b.p.map((v, c) => v + b.give * push[c]);
      const a1 = w.fromArray(push).applyMatrix3(LT(L)).divideScalar(b.m).clone(); // N in the cup frame -> world
      b.f = Math.hypot(...push), (b.peak = Math.max(b.peak, b.f));
      b.v.addScaledVector(b.a, h / 2).addScaledVector(a1, h / 2);
      b.v.y -= G * h;
      b.a.copy(a1);
      b.p = q;
      const bed = this.stop(b, contact);
      if (b.hit) { // the rib cage: it turns around there
        const n = w.fromArray(b.D).applyMatrix3(Li).normalize().clone(), vn = b.v.dot(n);
        if (vn < 0) b.v.addScaledVector(n, -(1 + WALL) * vn);
      }
      if (b.D && !b.f && !(bed?.free < 0)) b.D = null;
      b.x.fromArray(b.p).applyMatrix4(inv);
      if ((b.age += h) > LIFE) this.drop(i);
    }
  }

  // Between the last two steps (alpha); add as above, held where it is drawn
  show(alpha, toCup, scale, add) {
    for (const b of this.list) {
      const p = b.mesh.position.lerpVectors(b.x0, b.x, alpha);
      b.mesh.scale.setScalar(Math.min(1, Math.max(0.01, (LIFE - b.age) / FADE)));
      add(this._v.copy(p).applyMatrix4(toCup).toArray(), b.r * scale, b.k, 0, b.D ?? UP);
    }
  }
}

const _t = new Matrix3(), LT = L => _t.copy(L).transpose(); // a force goes over with the transpose (same work)
const UP = [0, 1, 0];
export const GLASS = new MeshStandardMaterial({ color: 0x6aa9ff, transparent: true, opacity: 0.35, roughness: 0.4, depthWrite: false }); // the balls and the host's plate
