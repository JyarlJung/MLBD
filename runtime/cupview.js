// What the cups of a bra of any shape cover (shape.js), as a tint on the character: no mesh of the file has that shape. A second
// mesh on the same positions and bones, so it goes with the skin; a vertex takes the cover of the model's nodes around it.
import { BufferAttribute, BufferGeometry, Color, MeshBasicMaterial, SkinnedMesh } from "three";
import { cover } from "./shape.js";

const NEAR = 0.012, TINT = new Color(0x2f7de1), PAINT = new Color(0xe0701f); // m: further from every point there is no cup

export class CupView {
  constructor(parts, pkg) { // per mesh: source (a SkinnedMesh), triangles, q: its places in the cup frame (NaN: none)
    const P = pkg.cup.X, cells = new Map(), key = (x, y, z) => `${Math.floor(x / NEAR)} ${Math.floor(y / NEAR)} ${Math.floor(z / NEAR)}`;
    for (let p = 0; p < P.length / 3; p++) { const k = key(P[3 * p], P[3 * p + 1], P[3 * p + 2]); cells.has(k) ? cells.get(k).push(p) : cells.set(k, [p]); }
    this.pkg = pkg, this.material = new MeshBasicMaterial({ vertexColors: true, transparent: true, depthWrite: false, toneMapped: false, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2 });
    this.list = parts.map(({ source: src, triangles: T, q: X }) => {
      const count = X.length / 3, near = [], on = new Uint8Array(count);
      for (let v = 0; v < count; v++) {
        const x = X.subarray(3 * v, 3 * v + 3), l = [];
        for (const a of [-1, 0, 1]) for (const b of [-1, 0, 1]) for (const c of [-1, 0, 1]) for (const p of cells.get(key(x[0] + a * NEAR, x[1] + b * NEAR, x[2] + c * NEAR)) ?? []) {
          const d = (P[3 * p] - x[0]) ** 2 + (P[3 * p + 1] - x[1]) ** 2 + (P[3 * p + 2] - x[2]) ** 2;
          if (d < NEAR ** 2) l.push([p, 1 / (d + 1e-8)]);
        }
        l.sort((a, b) => b[1] - a[1]).splice(4);
        if (l.length) near.push([v, l]), (on[v] = 1);
      }
      const g = src.geometry, geo = new BufferGeometry(), F = [], color = new BufferAttribute(new Float32Array(4 * count), 4);
      for (let t = 0; t < T.length; t += 3) if (on[T[t]] && on[T[t + 1]] && on[T[t + 2]]) F.push(T[t], T[t + 1], T[t + 2]);
      for (const k of ["position", "skinIndex", "skinWeight"]) geo.setAttribute(k, g.attributes[k]);
      for (let v = 0; v < count; v++) color.setXYZW(v, TINT.r, TINT.g, TINT.b, 0);
      geo.setAttribute("color", color), geo.setIndex(F);
      const mesh = new SkinnedMesh(geo, this.material);
      mesh.bind(src.skeleton, src.bindMatrix), Object.assign(mesh, { frustumCulled: false, renderOrder: 1e4 - 1, visible: false }), src.parent.add(mesh);
      mesh.position.copy(src.position), mesh.quaternion.copy(src.quaternion), mesh.scale.copy(src.scale);
      return { mesh, near, color };
    });
  }

  // How much of the press shows instead, as it is painted (cuppress.js parts: ids, fade, new ones after every change)
  show(parts) {
    parts.forEach(({ ids, fade }, i) => {
      const { mesh, color } = this.list[i];
      if (((mesh.visible = true), this.list[i].of === fade)) return;
      for (let v = 0; v < color.count; v++) color.setXYZW(v, PAINT.r, PAINT.g, PAINT.b, 0);
      ids.forEach((v, e) => color.setW(v, 0.75 * fade[e])), (color.needsUpdate = true), (this.list[i].of = fade);
    });
    this.of = null;
  }

  update(worn, on) { // worn: the bra the step has on now (Breast.worn)
    const cup = worn?.cup;
    for (const { mesh } of this.list) mesh.visible = !!on && !!cup;
    if (!on || !cup || this.of === cup) return;
    this.of = cup;
    const c = cover(this.pkg, cup.shape);
    for (const e of this.list) {
      const { near, color } = e;
      if (e.of) { e.of = null; for (let v = 0; v < color.count; v++) color.setXYZW(v, TINT.r, TINT.g, TINT.b, 0); }
      for (const [v, l] of near) { let s = 0, t = 0; for (const [p, w] of l) (s += w * c[p]), (t += w); color.setW(v, (0.5 * s) / t); }
      color.needsUpdate = true;
    }
  }

  dispose() { this.material.dispose(); for (const { mesh } of this.list) { mesh.removeFromParent(); for (const k of ["position", "skinIndex", "skinWeight"]) mesh.geometry.deleteAttribute(k); mesh.geometry.dispose(); } } // those three are the character's own: not to be freed here
}
