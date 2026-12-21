// The bones of a character over its mesh: a tapered link from every bone to its children, and the names.
import { BufferGeometry, Color, Float32BufferAttribute, Group, InstancedMesh, Matrix4, MeshLambertMaterial, Quaternion, SphereGeometry, Vector3 } from "three";

const link = new BufferGeometry(); // along +y, 1 long
{
  const R = 0.075, ring = [[R, 0.12, R], [R, 0.12, -R], [-R, 0.12, -R], [-R, 0.12, R]], P = [];
  ring.forEach((a, i) => { const b = ring[(i + 1) % 4]; P.push(...a, ...b, 0, 1, 0, ...b, ...a, 0, 0, 0); });
  link.setAttribute("position", new Float32BufferAttribute(P, 3)), link.computeVertexNormals();
}
const ball = new SphereGeometry(1, 12, 8), Y = new Vector3(0, 1, 0);

export class Skeleton extends Group {
  constructor(meshes, frame, labels) { // meshes: the shown ones; labels: an element over the canvas
    super();
    const set = new Set(), carries = new Set(), all = new Set(meshes.flatMap(m => m.skeleton.bones)), inv = frame.clone().invert();
    for (const m of meshes) { // the bones that carry a vertex, and the ones above them
      const { skinIndex: J, skinWeight: W } = m.geometry.attributes, hit = new Set();
      for (let i = 0; i < J.count; i++) for (let k = 0; k < 4; k++) if (W.getComponent(i, k) > 0) hit.add(J.getComponent(i, k));
      for (const j of hit) carries.add(m.skeleton.bones[j]);
      for (const j of hit) for (let b = m.skeleton.bones[j]; b; b = b.parent) if (all.has(b)) set.add(b);
    }
    const up = b => { let p = b.parent; while (p && !set.has(p)) p = p.parent; return p; };
    const depth = b => { let d = 0; for (let p = up(b); p; p = up(p)) d++; return d; };
    const joints = (this.joints = [...set].map(bone => ({ bone, depth: depth(bone), at: new Vector3().setFromMatrixPosition(bone.matrixWorld).applyMatrix4(inv), children: [] })).sort((a, b) => a.depth - b.depth));
    const of = new Map(joints.map(j => [j.bone, j])), links = [];
    for (const j of joints) (j.parent = of.get(up(j.bone))), j.parent?.children.push(j);
    for (const j of joints) { // where a bone branches, all its links are equal
      const to = j.children.map(c => c.at.clone().sub(j.at)), before = j.parent ? j.at.clone().sub(j.parent.at) : new Vector3(1, 0, 0), ahead = before.lengthSq() ? before.normalize() : new Vector3(1, 0, 0);
      const width = carries.has(j.bone) ? (to.length > 1 ? 0.6 : 1) : 0.35;
      to.forEach(v => links.push({ j, v, width }));
      if (!to.length && j.parent) links.push({ j, v: ahead.clone().multiplyScalar(Math.max(j.at.distanceTo(j.parent.at) * 0.35, 0.01)), width }); // the last of a chain
      j.middle = to.reduce((m, v) => m.addScaledVector(v, 0.4 / to.length), j.at.clone());
    }
    const long = links.filter(l => l.width === 1).map(l => l.v.length()).sort((a, b) => a - b), half = long.reduce((s, l) => s + l, 0) / 2;
    let sum = 0;
    const usual = long.find(l => (sum += l) >= half) ?? 0.1; // one thickness for all, less for the short ones; fingers hardly count
    const mat = new MeshLambertMaterial({ transparent: true, opacity: 0.92, depthTest: false, depthWrite: false }), M = new Matrix4();
    (this.links = new InstancedMesh(link, mat, links.length)), (this.balls = new InstancedMesh(ball, mat, joints.length)), (this.owner = links.map(l => l.j));
    links.forEach(({ j, v, width }, i) => {
      const l = v.length(), w = Math.min(l, usual) * width;
      this.links.setMatrixAt(i, M.compose(j.at, new Quaternion().setFromUnitVectors(Y, l > 1e-6 ? v.clone().divideScalar(l) : Y), new Vector3(w, l, w)));
      j.size = Math.max(j.size ?? 0, w);
    });
    joints.forEach((j, i) => this.balls.setMatrixAt(i, M.compose(j.at, new Quaternion(), new Vector3().setScalar(Math.min(Math.max(0.05 * (j.size ?? 0), 0.0015), 0.008)))));
    for (const m of [this.links, this.balls]) (m.renderOrder = 5), (m.frustumCulled = false), this.add(m);
    this.names = joints.map(j => Object.assign(document.createElement("span"), { textContent: j.bone.name }));
    labels.replaceChildren(...this.names);
    this.mark({});
  }

  mark(colors) { // {css color: bone}: the chosen ones
    const own = new Map(Object.entries(colors).filter(e => e[1]).map(([c, b]) => [b, c])), base = new Color(0x3b5566), c = new Color(), of = j => (own.has(j.bone) ? c.set(own.get(j.bone)) : base);
    this.owner.forEach((j, i) => this.links.setColorAt(i, of(j))), this.joints.forEach((j, i) => this.balls.setColorAt(i, of(j)));
    (this.links.instanceColor.needsUpdate = true), (this.balls.instanceColor.needsUpdate = true);
    this.names.forEach((n, i) => { const o = own.get(this.joints[i].bone); (n.style.borderColor = o ?? ""), n.classList.toggle("own", !!o); });
    this.order = this.joints.map((_, i) => i).sort((a, b) => own.has(this.joints[b].bone) - own.has(this.joints[a].bone));
    this.only = own.size > 0;
  }

  write(camera, width, height) { // the names next to their bones, without covering each other
    const taken = [], v = new Vector3(), a = new Vector3();
    for (const i of this.order) {
      const n = this.names[i], j = this.joints[i];
      n.size ??= [n.offsetWidth, n.offsetHeight];
      v.copy(j.middle).applyMatrix4(this.matrixWorld).project(camera);
      a.copy(j.at).applyMatrix4(this.matrixWorld).project(camera);
      const [w, h] = n.size, flat = Math.abs(v.x - a.x) * width > Math.abs(v.y - a.y) * height; // above a bone that lies across the view, else beside it
      const x = ((v.x + 1) / 2) * width + (flat ? -w / 2 : 14), y = ((1 - v.y) / 2) * height - (flat ? h + 12 : h / 2);
      const free = v.z < 1 && x > 0 && x + w < width && y > 0 && y + h < height && !(this.only && !n.classList.contains("own")) && taken.every(b => x > b[0] + b[2] || x + w < b[0] || y > b[1] + b[3] || y + h < b[1]);
      n.style.visibility = free ? "visible" : "hidden";
      if (free) (n.style.transform = `translate(${x.toFixed(1)}px, ${y.toFixed(1)}px)`), taken.push([x, y, w, h]);
    }
  }

  dispose() { this.removeFromParent(), this.links.dispose(), this.balls.dispose(), this.links.material.dispose(), this.names.forEach(n => n.remove()); }
}
