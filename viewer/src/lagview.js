// To look at the delay layer: the chest's axes at the front of each breast (gray), the same axes in the lagged frame (coloured: up red,
// front green, side blue) and the way between them (yellow). A child of the chest's group.
import { BufferAttribute, BufferGeometry, LineBasicMaterial, LineSegments, Matrix4, Vector3 } from "three";

const LONG = 0.05, GRAY = [0.55, 0.55, 0.55], AXES = [[1, 0.2, 0.2], [0.2, 0.9, 0.2], [0.3, 0.5, 1]], WAY = [1, 0.8, 0.1]; // m

export class LagView {
  constructor() {
    const g = new BufferGeometry(), n = 2 * 2 * 7, colors = [0, 1].flatMap(() => [...AXES.flatMap(c => [GRAY, GRAY, c, c]), WAY, WAY]).flat();
    g.setAttribute("position", new BufferAttribute(new Float32Array(3 * n), 3)), g.setAttribute("color", new BufferAttribute(new Float32Array(colors), 3));
    (this.lines = new LineSegments(g, new LineBasicMaterial({ vertexColors: true, depthTest: false, transparent: true }))), (this.lines.renderOrder = 1e4), (this.lines.frustumCulled = false), (this.lines.visible = false);
  }

  on(parts) { // the parts of a hand (touch.js): the front of each breast at rest
    this.tips = [1, -1].map(side => { let best = -Infinity, at = null; for (const { on, position: p } of parts) for (const i of on) if (side * p[3 * i + 2] > 0 && p[3 * i + 1] > best) (best = p[3 * i + 1]), (at = 3 * i); return at === null ? null : new Vector3().fromArray(parts.find(q => q.position[at + 1] === best).position, at); }).filter(Boolean);
  }

  update({ lag, alpha }, times) { // times: the offset drawn that much larger
    lag.alpha = alpha;
    const o = lag.offset(times), { position: at } = this.lines.geometry.attributes, v = new Vector3();
    this.lines.geometry.setDrawRange(0, o ? 14 * this.tips.length : 0);
    if (!o) return;
    const O = new Matrix4().set(...o.R[0], o.t[0], ...o.R[1], o.t[1], ...o.R[2], o.t[2], 0, 0, 0, 1);
    this.tips.forEach((p, s) => {
      let k = 14 * s;
      const put = q => at.setXYZ(k++, q.x, q.y, q.z), moved = q => v.copy(q).applyMatrix4(O);
      for (let c = 0; c < 3; c++) { const e = p.clone().setComponent(c, p.getComponent(c) + LONG); put(p), put(e), put(moved(p)), put(moved(e)); }
      put(p), put(moved(p));
    });
    at.needsUpdate = true;
  }
}
