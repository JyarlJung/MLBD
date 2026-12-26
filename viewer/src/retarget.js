// A clip of any humanoid rig on a character. Every bone makes the turn its source bone makes from its rest, seen from the body's own
// left, up and front:  W = G W_source K.  Arms, legs and fingers first line up with the source's rest, because rigs rest in different
// poses (T, A). The torso, neck, head, shoulders and feet only take the change: there the directions of the bones differ from rig to
// rig while the body stands the same. Only the hips move; by the ratio of the legs' lengths. A foot whose toes would go through the
// floor deeper than the source's is turned up at the ankle: feet and heels differ in height.
import { AnimationMixer, Matrix4, Quaternion, Vector3 } from "three";

const LIMBS = ["L", "R"].flatMap(s => [
  ["upperArm", "lowerArm", "hand"].map(k => `${k}_${s}`), ["upperLeg", "lowerLeg", "foot"].map(k => `${k}_${s}`),
  ...["thumb", "index", "middle", "ring", "little"].map(f => [1, 2, 3].map(i => `${f}${i}_${s}`)),
]);
const deep = o => { let n = 0; while ((o = o.parent)) n++; return n; };

export class Retarget {
  constructor({ clip, rig }, body) { // a clip of clips.js, the character's Humanoid
    const from = rig.body, G = (this.G = body.body.clone().multiply(from.body.clone().invert())), one = new Quaternion(), A = new Map();
    Object.assign(this, { from, body, length: clip.duration, mixer: new AnimationMixer(from.root) });
    this.action = this.mixer.clipAction(clip), this.action.play();
    const line = (h, a, b) => (h.at(a) && h.at(b) ? h.at(b).clone().sub(h.at(a)).applyQuaternion(h.body.clone().invert()).normalize() : null);
    for (const [a, b, c] of LIMBS) { // the character's rest -> the source's, in the body's axes
      const finger = /\d/.test(a), start = (finger && A.get(`hand_${a.at(-1)}`)) || one;
      let q = start;
      for (const [k, next] of [[a, b], [b, c]]) {
        const own = line(body, k, next), aim = line(from, k, next);
        if (own && aim) q = new Quaternion().setFromUnitVectors(own.applyQuaternion(q), aim).multiply(q);
        A.set(k, q);
      }
      if (!c.startsWith("foot")) A.set(c, q);
    }
    const pairs = [];
    for (const [k, node] of body.nodes) !body.torso.includes(node) && from.nodes.has(k) && pairs.push([node, from.nodes.get(k), A.get(k) ?? one]);
    const [n, m] = [body.torso.length, from.torso.length]; // the uppermost on the uppermost, the ones between by their place
    body.torso.forEach((node, i) => pairs.push([node, from.torso[n === 1 ? m - 1 : Math.round((i * (m - 1)) / (n - 1))], one]));
    const links = new Map();
    this.links = pairs.sort((x, y) => deep(x[0]) - deep(y[0])).map(([node, source, a]) => {
      const K = from.rest.get(source).q.clone().invert().multiply(from.body).multiply(a).multiply(body.body.clone().invert()).multiply(body.rest.get(node).q);
      let p = node.parent;
      while (p && !links.has(p)) p = p.parent;
      const up = links.get(p) ?? null, own = node.parent.getWorldQuaternion(new Quaternion()), l = { node, source, K, w: new Quaternion(), up };
      l.between = up ? body.rest.get(up.node).q.clone().invert().multiply(own) : own; // what stands still between the two
      return links.set(node, l), l;
    });
    this.feet = ["L", "R"].map(s => [`foot_${s}`, `toes_${s}`]).filter(ks => ks.every(k => body.at(k) && from.at(k))).map(([a, b]) => {
      const d = body.at(b).clone().sub(body.at(a));
      return { foot: links.get(body.nodes.get(a)), toes: links.get(body.nodes.get(b)), source: from.nodes.get(b), low: from.at(b).y, floor: body.at(b).y, flat: Math.asin(d.y / d.length()) };
    });
    const legs = h => h.length("upperLeg_L", "lowerLeg_L", "foot_L"), torso = h => h.at("hips").distanceTo(h.at("neck") ?? h.at("head") ?? h.rest.get(h.torso.at(-1)).p);
    this.scale = legs(body) && legs(from) ? legs(body) / legs(from) : torso(body) / torso(from);
    this.toParent = body.hips.parent.matrixWorld.clone().invert();
    this.first = this.path(0), this.travel = this.path(this.length).sub(this.first);
    for (const v of [this.first, this.travel]) v.y = 0;
    this.jumps = this.jump();
  }

  sample(t) { (this.action.time = Math.min(Math.max(t, 0), this.length - 1e-5)), this.mixer.update(0), this.from.root.updateWorldMatrix(true, true); }
  path(t) { return this.sample(t), this.from.hips.getWorldPosition(new Vector3()).sub(this.from.at("hips")).applyQuaternion(this.G).multiplyScalar(this.scale); }

  jump() { // is the end too far from the start to run on into it?
    const [a, b] = [0, this.length].map(t => (this.pose(t), this.links.map(({ w }) => w.clone()).concat(this.hipsAt.clone())));
    return a.pop().distanceTo(b.pop()) > 0.03 || a.some((q, i) => q.angleTo(b[i]) > 0.25);
  }

  pose(t) {
    const p = (this.hipsAt = this.path(t).sub(this.first).addScaledVector(this.travel, -t / this.length)), q = new Quaternion(); // on the spot: of the way only the sway
    for (const l of this.links) {
      l.w.copy(this.G).multiply(l.source.getWorldQuaternion(q)).multiply(l.K);
      q.copy(l.up?.w ?? l.between);
      if (l.up) q.multiply(l.between);
      l.node.quaternion.copy(q.invert().multiply(l.w));
    }
    this.body.hips.position.copy(p).add(this.body.at("hips")).applyMatrix4(this.toParent);
    this.feet.forEach(f => this.sole(f));
  }

  sole({ foot, toes, source, low, floor, flat }) {
    foot.node.updateWorldMatrix(true, true);
    const ankle = foot.node.getWorldPosition(new Vector3()), d = toes.node.getWorldPosition(new Vector3()).sub(ankle), long = d.length();
    const least = floor + this.scale * Math.min(source.getWorldPosition(new Vector3()).y - low, 0) - ankle.y; // the toes' height over the ankle
    const now = Math.asin(d.y / long), up = Math.min(Math.asin(Math.min(Math.max(least / long, -1), 1)), flat) - now; // at most until the foot is as flat as at rest
    if (up <= 0) return;
    foot.w.premultiply(new Quaternion().setFromAxisAngle(d.cross(new Vector3(0, 1, 0)).normalize(), up));
    const set = l => l.node.quaternion.copy(l.up.w.clone().multiply(l.between).invert().multiply(l.w));
    set(foot), set(toes); // the toes keep their turn
  }

  dispose() { this.mixer.stopAllAction(), this.mixer.uncacheRoot(this.mixer.getRoot()), this.from.stand(), this.body.stand(); }
}
