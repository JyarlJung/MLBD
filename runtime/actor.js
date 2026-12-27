// A baked character in a scene: its file (file.js) and the model -> a three.js object whose breasts move by themselves. The page moves
// the bones however it likes, then awaits update() and draws. The materials are not touched.
import { BufferAttribute, Group, Matrix4 } from "three";
import { Breast, braSettings } from "./breast.js";
import { Carrier, inv3 } from "./carrier.js";
import { readCharacter } from "./character.js";
import { FORMAT, takeShapeKeys } from "./file.js";
import { GpuHost, belongs } from "./gpu.js";
import { Normals } from "./normals.js";

// -> { character, about (null: not baked), keys }
export async function openCharacter(file) {
  const { buffer, about, keys } = takeShapeKeys(file);
  return { character: await readCharacter(buffer), about, keys };
}

const problem = (kind, about) => Object.assign(new Error(kind), { kind, about });

export class Actor {
  // skin: readSkin() of the model, or null: no contact. Throws a problem of kind "format" (baked by an older baker) or "model" (by
  // another model than pkg)
  static async create({ character, about, keys }, pkg, skin = null, bra = braSettings()) {
    if (about?.format !== FORMAT) throw problem("format", about);
    if (!about.check.every((v, i) => v === pkg.a.q_off[i])) throw problem("model", about);
    const c = new Actor(), own = b => b.userData.name ?? b.name, bones = Object.fromEntries(Object.entries(about.bones).map(([k, n]) => [k, character.bones.find(b => own(b) === n)]));
    if (Object.values(bones).some(b => !b)) throw problem("bones", about);
    const frame = character.frame(bones), rest = b => b.matrixWorld.clone().invert().multiply(frame), done = new Map();
    const plain = a => done.get(a) ?? (done.set(a, new BufferAttribute(Float32Array.from({ length: 3 * a.count }, (_, i) => a.getComponent((i / 3) | 0, i % 3)), 3)), done.get(a)); // primitives may share one
    Object.assign(c, { root: character.root, character, about, bones, frame, turn: { ...about.turn, Ai: inv3(about.turn.A) }, rest: Object.fromEntries(Object.entries(bones).map(([k, b]) => [k, rest(b)])), chest: new Group(), enabled: true });
    c.chest.matrixAutoUpdate = false; // the chest frame in the world: for what goes with the chest
    c.parts = [], c.moved = [];
    for (const m of character.meshes) {
      const { mesh, primitive } = character.number(m), k = keys.get(`${mesh} ${primitive ?? 0}`), g = m.geometry;
      if (!k || !(k.L.idx.length + k.R.idx.length)) continue;
      if (!g.attributes.normal) g.computeVertexNormals();
      for (const n of ["position", "normal"]) g.setAttribute(n, plain(g.attributes[n]));
      m.frustumCulled = false;
      c.parts.push(character.mesh(m, frame)), c.moved.push(k);
    }
    const parts = c.parts.map(({ source: { geometry: { attributes: { position, normal } } } }, i) => ({ position, normal, ...c.moved[i] }));
    const { turn, about: { A } } = c;
    c.breast = new Breast(pkg, parts, { turn }, bra);
    c.still = parts.map(p => p.normal.array.slice());
    c.normals = c.parts.map((p, i) => new Normals(Object.assign(p.source.geometry, { index: p.source.geometry.index ?? new BufferAttribute(p.triangles, 1) }), new Set([...parts[i].L.idx, ...parts[i].R.idx])));
    const carrier = new Carrier(pkg), only = c.moved.map(k => [...new Set([...k.L.idx, ...k.R.idx])]);
    const baked = { A, b: about.b, Ai: inv3(A), turn, meshes: c.parts.map((p, i) => { const { q, share, L } = carrier.locate(p, about, about.blend, only[i]); return { q, share, where: L, ...c.moved[i] }; }) };
    c.share = baked.meshes.map(m => m.share); // 0..1 per vertex: how far it goes with the breasts
    if (belongs(skin, pkg)) c.host = await GpuHost.create(c.breast, skin, carrier, c.parts, baked, frame).catch(e => (console.error(e), (c.fault = e), null)); // fault: why there is no contact
    c.breast.useGpu(c.host ?? null);
    c.follow();
    return c;
  }

  get contact() { return !!this.breast.gpu; } // without the GPU the breasts move but nothing presses them
  get vertices() { return this.moved.reduce((s, { L, R }) => s + new Set([...L.idx, ...R.idx]).size, 0); }

  follow() { // the bones as they are now -> the breasts' pose
    const { chest, bones, rest } = this, T = new Matrix4(), rows = m => { const e = m.elements, l = [0, 1, 2].map(c => Math.hypot(e[4 * c], e[4 * c + 1], e[4 * c + 2])); return [0, 1, 2].map(r => [0, 1, 2].map(c => e[4 * c + r] / l[c])); };
    this.root.updateWorldMatrix(true, true);
    chest.matrix.multiplyMatrices(bones.chest.matrixWorld, rest.chest);
    if (chest.parent) chest.matrix.premultiply(T.copy(chest.parent.matrixWorld).invert());
    chest.updateMatrixWorld(true);
    const m = chest.matrixWorld, back = m.clone().invert(), turns = ["left", "right"].map(k => rows(T.multiplyMatrices(bones[k].matrixWorld, rest[k]).premultiply(back)));
    this.host?.stand(m);
    return { R: rows(m), p: m.elements.slice(12, 15), turns };
  }

  async update(dt) {
    const pose = this.follow();
    if (!this.enabled) return;
    await this.breast.update(dt, pose);
    if (!this.breast.gpu) this.normals.forEach(n => n.update());
  }

  enable(on) { // off: the meshes as they are in the file
    this.enabled = on, this.breast.reset();
    if (!on) this.still.forEach((n, i) => { const { position, normal, rest } = this.breast.parts[i]; position.array.set(rest), normal.array.set(n), (position.needsUpdate = normal.needsUpdate = true); });
  }

  dispose() {
    this.host?.dispose(), this.chest.removeFromParent(), this.root.removeFromParent();
    this.root.traverse(o => { if (o.isMesh) o.geometry.dispose(), [o.material].flat().forEach(m => (Object.values(m).forEach(t => t?.isTexture && t.dispose()), m.dispose())); });
  }
}
