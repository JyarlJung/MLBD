// The torso straight from the front or from its left side, without perspective, over a grid in cm, so that lines drawn on a
// picture of the view can be read back. Both are in the chest frame: up, front, left (m) from the chest bone.
import { BufferAttribute, BufferGeometry, CanvasTexture, Group, LineBasicMaterial, LineSegments, OrthographicCamera, Sprite, SpriteMaterial, Vector3 } from "three";

export const VIEWS = { front: { across: 2, out: 1, sign: 1, lo: -25, hi: 25 }, side: { across: 1, out: 2, sign: -1, lo: -15, hi: 30 } }; // across: the axis along the screen (sign: to the right), out: towards the eye; cm
const UP = [-15, 30], MARGIN = 0.025;

export class Flat {
  constructor() {
    this.camera = new OrthographicCamera(-1, 1, 1, -1, 0.01, 10);
    this.grids = Object.fromEntries(Object.entries(VIEWS).map(([k, v]) => [k, grid(v)]));
    this.group = new Group().add(...Object.values(this.grids)); // a child of the chest frame
    this.kind = null;
  }

  // Looks at the middle of the grid; body: the chest's world matrix. The torso's moves are followed (follow)
  look(kind, body, target) {
    this.kind = kind;
    for (const k in this.grids) this.grids[k].visible = k === kind;
    if (!kind) return;
    const v = VIEWS[kind], at = [0.005 * (UP[0] + UP[1]), 0, 0];
    at[v.across] = 0.005 * (v.lo + v.hi);
    this.last = new Vector3().setFromMatrixPosition(body);
    target.fromArray(at).applyMatrix4(body);
    this.camera.position.copy(target).addScaledVector(new Vector3().setFromMatrixColumn(body, v.out), 2);
    this.camera.up.setFromMatrixColumn(body, 0), this.camera.lookAt(target), (this.camera.zoom = 1), (this.aspect = 0);
  }

  fit(aspect) { // the whole grid on the screen
    if (aspect === this.aspect) return;
    const v = VIEWS[this.kind], c = this.camera, h = Math.max((UP[1] - UP[0]) / 200 + MARGIN, ((v.hi - v.lo) / 200 + MARGIN) / aspect);
    (this.aspect = aspect), (c.top = h), (c.bottom = -h), (c.right = h * aspect), (c.left = -h * aspect), c.updateProjectionMatrix();
  }

  follow(body, target) { // the torso stays where it is on the screen
    const p = new Vector3().setFromMatrixPosition(body), d = p.clone().sub(this.last);
    this.camera.position.add(d), target.add(d), (this.last = p);
  }

  pixelsPerMetre(height) { const c = this.camera; return (height * c.zoom) / (c.top - c.bottom); }
}

function grid({ across, lo, hi }) {
  const group = new Group(), thin = [], thick = [], zero = [], p = (u, a) => { const v = [u / 100, 0, 0]; v[across] = a / 100; return v; };
  const kind = c => (c === 0 ? zero : c % 5 ? thin : thick);
  for (let a = lo; a <= hi; a++) kind(a).push(...p(UP[0], a), ...p(UP[1], a));
  for (let u = UP[0]; u <= UP[1]; u++) kind(u).push(...p(u, lo), ...p(u, hi));
  for (const [at, color, opacity] of [[thin, 0x6b7f95, 0.2], [thick, 0x3b6ea8, 0.5], [zero, 0xd9822b, 0.9]]) {
    const l = new LineSegments(new BufferGeometry().setAttribute("position", new BufferAttribute(new Float32Array(at), 3)), new LineBasicMaterial({ color, opacity, transparent: true, depthTest: false }));
    (l.renderOrder = 10), (l.frustumCulled = false), group.add(l);
  }
  const put = (text, u, a) => { const s = label(text); s.position.fromArray(p(u, a)), group.add(s); };
  for (let a = lo; a <= hi; a += 5) put(a, UP[0] - 1.2, a), put(a, UP[1] + 1.2, a);
  for (let u = UP[0]; u <= UP[1]; u += 5) put(u, u, lo - 1.4), put(u, u, hi + 1.4);
  group.visible = false;
  return group;
}

function label(text) {
  const c = document.createElement("canvas"), g = c.getContext("2d");
  (c.width = 96), (c.height = 48), (g.font = "600 34px system-ui"), (g.textAlign = "center"), (g.textBaseline = "middle"), (g.fillStyle = "#3b6ea8"), g.fillText(text, 48, 25);
  const s = new Sprite(new SpriteMaterial({ map: new CanvasTexture(c), transparent: true, depthTest: false }));
  s.scale.set(0.024, 0.012, 1), (s.renderOrder = 11);
  return s;
}
