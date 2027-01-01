// Painting where the skin moves less (runtime/steady.js), on the vertices that go with the breasts. The numbers are those of the file
// (runtime/file.js): 0 nothing painted, else 1 + 65534 x the share. They count as it is drawn, so nothing is baked again.
import { BufferGeometry, Float32BufferAttribute, LineBasicMaterial, LineLoop, Vector3 } from "three";

const STEPS = 30, RING = 48; // strokes to take back; corners
const number = v => (v > 0.005 ? 1 + Math.round(65534 * Math.min(v, 1)) : 0);
const smoothstep = x => ((x = Math.min(Math.max(x, 0), 1)), x * x * (3 - 2 * x));

export class Brush {
  // steady: the character's; parts: per mesh of it { q (cup frame), paint, normal (chest frame) }; at: { A, b }: chest frame -> cup frame
  constructor(steady, parts, { A, b }) {
    const [x, y, z] = A, det = x[0] * (y[1] * z[2] - y[2] * z[1]) - x[1] * (y[0] * z[2] - y[2] * z[0]) + x[2] * (y[0] * z[1] - y[1] * z[0]);
    Object.assign(this, { steady, parts, A, b, past: [], size: Math.cbrt(Math.abs(det)) });
    this.ring = new LineLoop(new BufferGeometry().setAttribute("position", new Float32BufferAttribute(new Float32Array(3 * RING), 3)), new LineBasicMaterial({ color: 0x111418, depthTest: false }));
    (this.ring.renderOrder = 1e4), (this.ring.frustumCulled = this.ring.visible = false);
  }

  aim(p, n, radius) { // the ring there, chest frame; m
    const N = new Vector3(...n), X = new Vector3(1, 0, 0).cross(N), at = this.ring.geometry.attributes.position, c = new Vector3(...p).addScaledVector(N, 0.001), v = new Vector3();
    if (X.lengthSq() < 0.01) X.set(0, 0, 1).cross(N);
    const Y = N.clone().cross(X.normalize());
    for (let i = 0; i < RING; i++) { const t = (2 * Math.PI * i) / RING; v.copy(c).addScaledVector(X, radius * Math.cos(t)).addScaledVector(Y, radius * Math.sin(t)).toArray(at.array, 3 * i); }
    (at.needsUpdate = true), (this.ring.visible = true);
  }

  begin() { this.past.push(this.parts.map(p => p.paint.slice())), this.past.length > STEPS && this.past.shift(); }

  // mode: "more" or "less"; strength 0..1 in the middle of the brush, less towards its edge; both: the other breast alike
  dab(p, n, { mode, radius, strength, both }) {
    const { A, b } = this, r = radius * this.size, x = A.map((a, i) => a[0] * p[0] + a[1] * p[1] + a[2] * p[2] + b[i]), spots = both ? [[x, n], [[x[0], x[1], -x[2]], [n[0], n[1], -n[2]]]] : [[x, n]];
    this.steady.parts.forEach(({ ids }, i) => {
      const { q, normal: N, paint } = this.parts[i];
      ids.forEach(o => {
        let k = 0;
        for (const [c, m] of spots) { const d = Math.hypot(q[3 * o] - c[0], q[3 * o + 1] - c[1], q[3 * o + 2] - c[2]) / r; if (d < 1 && N[3 * o] * m[0] + N[3 * o + 1] * m[1] + N[3 * o + 2] * m[2] > 0) k = Math.max(k, strength * smoothstep(1.5 * (1 - d))); }
        if (!k) return;
        const now = Math.max(paint[o] - 1, 0) / 65534;
        paint[o] = number(now + k * ((mode === "more" ? 1 : 0) - now));
      });
    });
    this.write();
  }

  undo() { const was = this.past.pop(); if (was) this.parts.forEach((p, i) => p.paint.set(was[i])), this.write(); }
  clear() { this.begin(), this.parts.forEach(p => p.paint.fill(0)), this.write(); }
  cup() { this.begin(), this.steady.parts.forEach(({ ids, usual }, i) => ids.forEach((o, e) => (this.parts[i].paint[o] = number(usual[e])))), this.write(); } // what the cup the model was captured in covers
  write() { this.steady.paint(this.parts.map(p => p.paint)); }
  dispose() { this.ring.removeFromParent(), this.ring.geometry.dispose(), this.ring.material.dispose(); }
}
