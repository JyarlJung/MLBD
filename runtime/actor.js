// A baked character in a scene: its file (file.js) and the model -> a three.js object whose breasts move by themselves. The page moves
// the bones however it likes, then calls update() and draws. The materials are not touched.
import { Group, Matrix4 } from "three";
import { Breast, braSettings } from "./breast.js";
import { Carrier, inv3, links, placed } from "./carrier.js";
import { readCharacter } from "./character.js";
import { Contact, belongs, bind, pushes, space } from "./contact.js";
import { Feedback, skinned, twins } from "./feedback.js";
import { FORMAT, nodesOf, painted, takeNodes } from "./file.js";
import { Skin } from "./skin.js";
import { SCALE, Steady } from "./steady.js";

// -> { character, about (null: not baked), moved }
export async function openCharacter(file) {
  const { buffer, about, moved } = takeNodes(file);
  return { character: await readCharacter(buffer), about, moved };
}

const problem = (kind, about) => Object.assign(new Error(kind), { kind, about });

export class Actor {
  // renderer: the page's; skin: readContact() of the model, or null: nothing can press the breasts; steady: { scale } of the
  // motion where the file is painted (steady.js). Throws a problem of kind "format" (baked by an older baker) or "model" (by another model than pkg)
  static create({ character, about, moved }, pkg, renderer, { skin = null, bra = braSettings(), steady = { scale: SCALE } } = {}) {
    if (about?.format !== FORMAT) throw problem("format", about);
    if (!about.check.every((v, i) => v === pkg.a.q_off[i])) throw problem("model", about);
    const c = new Actor(), own = b => b.userData.name ?? b.name, bones = Object.fromEntries(Object.entries(about.bones).map(([k, n]) => [k, character.bones.find(b => own(b) === n)]));
    if (Object.values(bones).some(b => !b)) throw problem("bones", about);
    const frame = character.frame(bones), rest = b => b.matrixWorld.clone().invert().multiply(frame), { A, b } = about, turn = { ...about.turn, Ai: inv3(about.turn.A) };
    Object.assign(c, { root: character.root, character, about, bones, frame, turn, rest: Object.fromEntries(Object.entries(bones).map(([k, b]) => [k, rest(b)])), chest: new Group(), enabled: true });
    c.chest.matrixAutoUpdate = false; // the chest frame in the world: for what goes with the chest
    // per mesh that moves: Character.mesh(), q: its vertices in the cup frame, nodesOf(): idx, ids, w, share (0..1 per vertex: how far it goes with the breasts)
    const carrier = new Carrier(pkg);
    c.parts = character.meshes.flatMap(m => {
      const { mesh, primitive } = character.number(m), old = moved.get(`${mesh} ${primitive ?? 0}`), p = character.mesh(m, frame);
      let on = nodesOf(m.geometry, p.triangles);
      if (!on && old) { const { share, L } = carrier.locate(p, about, about.blend, old); on = { share, ...links(L) }; }
      if (!on?.idx.length) return [];
      if (!m.geometry.attributes.normal) m.geometry.computeVertexNormals();
      m.frustumCulled = false;
      return [{ ...p, q: placed(p.p, about), ...on }];
    });
    const baked = { A, b, Ai: inv3(A), turn, meshes: c.parts }, breast = (c.breast = new Breast(pkg, { turn }, bra));
    let layer = null;
    if (belongs(skin, pkg)) {
      const { a: s, man: { count } } = skin, X = Float32Array.from({ length: 3 * s.node.length }, (_, i) => pkg.a.ref_X[3 * s.node[(i / 3) | 0] + (i % 3)]);
      layer = carrier.layer(baked, c.parts, X, s.D, Array.from(s.node, (_, i) => (i < count[0] ? 1 : -1))), (c.missed = layer.missed > 0.1 * s.node.length); // most of the contact's places are not on the meshes
      (breast.contact = new Contact(pkg, skin, breast.nodes, bind(layer, c.parts, baked, frame), layer)), (breast.skin = new Skin(breast.contact, skin, layer));
    }
    const { bones: list, parts } = skinned(c.parts.map(p => p.source));
    parts.forEach((p, i) => { const m = c.parts[i], { triangles, idx, ids, w } = m; Object.assign(p, { triangles, idx, ids, w, twin: twins(p.rest), M: (m.M = space(m, idx, baked)), out: layer && pushes(skin, layer, baked, m.q, idx) }); });
    c.page = breast.page = new Feedback(renderer, breast.nodes, breast.contact, parts, list);
    if (c.parts.every(p => p.paint)) c.steady = breast.nodes.steady = new Steady(breast, c.parts, steady); // a file older than the nodes has no place for it
    c.follow();
    return c;
  }

  get contact() { return !!this.breast.contact; } // without it the breasts move but nothing presses them
  get vertices() { return this.parts.reduce((s, { idx }) => s + idx.length, 0); }

  follow() { // the bones as they are now -> the breasts' pose
    const { chest, bones, rest } = this, T = new Matrix4(), rows = m => { const e = m.elements, l = [0, 1, 2].map(c => Math.hypot(e[4 * c], e[4 * c + 1], e[4 * c + 2])); return [0, 1, 2].map(r => [0, 1, 2].map(c => e[4 * c + r] / l[c])); };
    this.root.updateWorldMatrix(true, true);
    chest.matrix.multiplyMatrices(bones.chest.matrixWorld, rest.chest);
    if (chest.parent) chest.matrix.premultiply(T.copy(chest.parent.matrixWorld).invert());
    chest.updateMatrixWorld(true);
    const m = chest.matrixWorld, back = m.clone().invert(), turns = ["left", "right"].map(k => rows(T.multiplyMatrices(bones[k].matrixWorld, rest[k]).premultiply(back)));
    return { R: rows(m), p: m.elements.slice(12, 15), turns, toCup: back.premultiply(this.breast.fit) };
  }

  update(dt) { const pose = this.follow(); if (this.enabled) this.breast.update(dt, pose); }

  painted(file) { return painted(file, this.parts.map(({ source, idx, paint }) => ({ ...this.character.number(source), idx, paint }))); } // the file it is from, with what is painted now (parts[].paint)

  enable(on) { (this.enabled = on), this.breast.reset(), on || this.page.write(null); } // off: the meshes as they are in the file

  dispose() {
    this.page.dispose(), this.chest.removeFromParent(), this.root.removeFromParent();
    this.root.traverse(o => { if (o.isMesh) o.geometry.dispose(), [o.material].flat().forEach(m => (Object.values(m).forEach(t => t?.isTexture && t.dispose()), m.dispose())); });
  }
}
