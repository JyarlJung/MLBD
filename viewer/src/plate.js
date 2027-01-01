// A plate in front of both breasts: depth 0 = it just touches. It moves with the chest.
import { BoxGeometry, Mesh, Vector3 } from "three";
import { GLASS } from "../../runtime/touch.js";

const SIZE = [0.13, 0.012, 0.24]; // m: height, thickness, width. In a run the skin stands up to 9 mm in it for a moment at the first depth: thinner, it shows through
const DEEPEST = 30, FIRST = 10; // mm on the usual size: deeper, the skin comes through; what it starts with

export class Plate {
  constructor() { (this.mesh = new Mesh(new BoxGeometry(...SIZE), GLASS)), (this.mesh.renderOrder = 1e4), (this.mesh.visible = false), this.size(1); }

  size(touch) { (this.deepest = Math.round(DEEPEST * touch)), (this.depthMm = Math.round(FIRST * touch)); } // touch: of the model, how deep it can be pressed against the usual one

  stop() { (this.at = null), (this.mesh.visible = false); }

  move(dt) { if (this.at) this.at.depth += (this.depthMm / 1000 - this.at.depth) * (1 - Math.exp(-20 * dt)); } // follows softly

  collide(breast, { A, b, Ai }, stiff) { // the turn: the contact's frame -> the chest's
    if (!this.at) {
      const l = breast.skin.tip(0), r = breast.skin.tip(1);
      this.at = { up: (l[0] + r[0]) / 2, front: Math.max(l[1], r[1]), depth: -0.02 };
    }
    const { up, front, depth } = this.at, face = front - depth * breast.scale, r = 0.003, deep = 0.03; // the collider is thicker than the plate, away from the body, so nothing gets behind it
    breast.add([up, face + r + deep, 0], r, [SIZE[0] / 2 - r, SIZE[2] / 2 - r, deep], [1, 0, 0], [0, 0, 1], stiff);
    const v = [up, face + SIZE[1] / 2, 0].map((x, i) => x - b[i]);
    this.mesh.position.set(...Ai.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2])), this.mesh.scale.setScalar(1 / breast.scale), (this.mesh.visible = true);
  }

  // mm of depth per pixel of pointer movement, so that the plate follows the pointer
  perPixel(chest, camera, width, height) {
    const at = this.mesh.getWorldPosition(new Vector3()), push = new Vector3().setFromMatrixColumn(chest.matrixWorld, 1).negate(), away = at.clone().sub(camera.position);
    const px = v => { const p = v.project(camera); return [(p.x * width) / 2, (-p.y * height) / 2]; }, a = px(at.clone()), b = px(at.clone().addScaledVector(push, 0.01)), s = [100 * (b[0] - a[0]), 100 * (b[1] - a[1])];
    const metre = height / (2 * Math.tan((camera.fov * Math.PI) / 360) * away.length()), along = Math.abs(push.dot(away.normalize()));
    s[1] += (s[1] > 0.02 * metre ? 0.6 : -0.6) * metre * along; // seen from the front the push goes into the screen: up pushes
    const l = s[0] ** 2 + s[1] ** 2;
    return [(1000 * s[0]) / l, (1000 * s[1]) / l];
  }
}
