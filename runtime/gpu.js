// The model's step and drawing on the GPU (WebGPU) for a page that draws with WebGL: the contact is solved on every vertex of the
// model's skin. gpu/ does not know the page or the character; this joins them. A frame:
//   Breast.update() -> record() one slot of numbers per fixed step -> frame(): state up, all stages, state + vertices back -> geometry
// The state goes up and comes back every frame, so breast.q, breast.qm are always the truth. The page waits before it draws.
import { Matrix4 } from "three";
import { around, skinKeys, wayIn } from "./gpu/model.js";
import { GpuBreast, openDevice } from "./gpu/breast.js";
import { AT, SLOT } from "./gpu/shaders.js";
import { bind, dentSpace, pushes } from "./contact.js";
import { motion } from "./motion.js";
import { place } from "./normals.js";
import { Skin } from "./skin.js";

const REST = 90; // steps to come to rest, at most (as Breast.rest)
let device = null; // one for the page

// weights/NAME.gpu.json, .bin: the contact's skin of a model. null: no such file or no WebGPU
export async function readSkin(weights) {
  if (!navigator.gpu) return null;
  const at = weights.replace(/\.safetensors$/, ".gpu"), r = await fetch(`${at}.json`);
  if (!r.ok) return null;
  const [man, bin, gpu] = await Promise.all([r.json(), fetch(`${at}.bin`).then(r => r.arrayBuffer()), (device ??= openDevice())]).catch(e => { device = null; throw e; });
  gpu.dev.lost.then(() => (device = null));
  const type = { i32: Int32Array, f32: Float32Array }, a = Object.fromEntries(Object.entries(man.arrays).map(([k, [t, from, shape]]) => [k, new type[t](bin, from, shape.reduce((x, y) => x * y, 1))]));
  return { gpu, man, a };
}
export const belongs = (skin, pkg) => !!skin && skin.man.q_off.every((v, i) => v === pkg.a.q_off[i]);

export class GpuHost {
  // breast: a Breast with its meshes at rest, in the same order as parts: Character.mesh()es; baked: { A, b, Ai, turn, meshes: [{ q,
  // where, L, R }] } of them, as the baker has it; carrier, frame: what it was made with
  static async create(breast, skin, carrier, parts, baked, frame) {
    const h = new GpuHost(), { pkg: { a, man } } = breast, { gpu, a: s, man: { count } } = skin;
    const layer = carrier.layer(baked, parts, s.X, s.D, Array.from(s.area, (_, i) => (i < count[0] ? 1 : -1))), dents = carrier.dents(baked), at = bind(layer, parts, baked, frame);
    const own = { ...s, X: layer.X, y: Float32Array.from(at.y), bone: Int32Array.from(at.bone), w: Float32Array.from(at.w) };
    const list = [], ids = new Map(), numbers = parts.map(({ source: { skeleton, bindMatrix } }) => skeleton.bones.map((o, i) => { // every bone once per mesh it skins with its own inverse
      const inv = new Matrix4().multiplyMatrices(skeleton.boneInverses[i], bindMatrix), k = o.uuid + inv.elements.map(v => v.toFixed(6)).join();
      if (!ids.has(k)) ids.set(k, list.length), list.push({ o, inv });
      return ids.get(k);
    }));
    const of = p => {
      const near = around(p), none = Array(4).fill([p.N, 0]);
      return new Map(parts.map((part, i) => {
        const { L, R, rest, normal } = breast.parts[i], { skinIndex, skinWeight } = part.source.geometry.attributes, push = pushes(own, count, layer, baked, baked.meshes[i]), at = new Map(push.ids.map((v, k) => [v, k]));
        const four = (T, x) => { const out = new T(4 * x.count); for (let v = 0; v < x.count; v++) for (let c = 0; c < 4; c++) out[4 * v + c] = x.getComponent(v, c); return out; }, X = k => push.X.slice(3 * k, 3 * k + 3);
        return [i, { rest, normal: normal.array.slice(), index: part.triangles, joints: four(Uint16Array, skinIndex), weights: four(Float32Array, skinWeight), bones: numbers[i], twin: twins(rest), L, R,
          dent: { ...dents[i], B: Float32Array.from(dentSpace(part, dents[i].idx, baked)) },
          near: v => (at.has(v) ? near(X(at.get(v))) : none), pushed: v => (at.has(v) ? wayIn(push.row.slice(12 * at.get(v), 12 * at.get(v) + 12), X(at.get(v))) : null) }];
      }));
    };
    const net = { prior: Object.fromEntries(Object.entries(breast.prior).map(([k, v]) => [k, [...v]])), q_range: [0, 1].map(k => a.q_range.subarray(k * man.n_q, (k + 1) * man.n_q)), mlp: {} };
    for (const k of ["0", "2", "4"]) { const W = a[`dyn.${k}.weight`], w = breast.pkg.shape(`dyn.${k}.weight`)[1]; (net.mlp[`${k}.weight`] = Array.from({ length: W.length / w }, (_, i) => W.subarray(i * w, (i + 1) * w))), (net.mlp[`${k}.bias`] = a[`dyn.${k}.bias`]); }
    const standing = new Float32Array(12 * at.bones.length).map((_, i) => ([0, 5, 10].includes(i % 12) ? 1 : 0)); // near.js: posed every frame
    h.gpu = await GpuBreast.create(gpu, { net, run: { a: { ...a, mirror: s.mirror }, man: { normal: man.bra.normal } }, keys: skinKeys(skin.man, s), skin: { man: { count }, a: own }, rest: layer.y, meshes: of, bones: { points: at.bones.length, vertices: list.length, standing } });
    Object.assign(h, { b: breast, skin: new Skin(s, count, layer), missed: layer.missed, slots: [], places: [null, null], hold: 0, ms: 0 });
    Object.assign(h, { points: at.bones, bones: list, P: new Float32Array(12 * at.bones.length), W: new Float32Array(12 * list.length), toCup: new Matrix4(), T: new Matrix4() });
    h.parts = h.gpu.m.parts.map(p => ({ base: p.base, list: p.list, pos: breast.parts[p.name].position, nrm: breast.parts[p.name].normal }));
    return h;
  }

  stand(chest) { this.toCup.copy(chest).invert().premultiply(this.b.fit); } // the chest frame in the world, before Breast.update()

  fresh() { // after a reset the steps recorded before it are void
    if (this.of !== this.b.hist) (this.of = this.b.hist), (this.slots = []), (this.hold = 0);
  }

  record(cur) { // what a step needs, instead of the step (Breast.advance)
    const { b } = this, { h, hist, pkg: { man } } = b;
    this.fresh();
    if (hist.length === 2) {
      const [Fm, F0] = hist, m = motion(cur, F0, Fm, h, { g0: man.g0 });
      const s = new Float32Array(SLOT), e = b.fade(), at = this.place(b.worn, b.old);
      s.set([...m.D, ...m.c, ...m.dg]), s.set([...m.kin, ...cur.f, ...F0.f, ...Fm.f], AT.net), s.set(cur.pull, AT.turn), s.set(F0.pull, AT.before);
      (s[AT.worn + at] = e), (s[AT.worn + 1 - at] = 1 - e), this.slots.push(s);
    }
    hist.push(cur);
    if (hist.length > 2) hist.shift();
  }

  settle() { this.hold = REST; } // the last slot again and again

  place(worn, old) { // which of the GPU's two places holds the worn bra; it goes to the one the old bra does not need
    let at = this.places.indexOf(worn);
    if (at < 0) (at = old && this.places[0] === old ? 1 : 0), (this.places[at] = worn), this.gpu.wear(at, worn);
    return at;
  }

  // The recorded steps and the vertices of the displayed state. Resolves when the answer is in the geometry
  async frame() {
    this.fresh();
    const { b, gpu, P, W, T } = this, { q, qm } = b, slots = this.slots.flatMap((s, i) => Array(i ? 1 : 1 + this.hold).fill(s)), t0 = performance.now();
    (this.slots = []), (this.hold = 0);
    const rows = (F, i, { elements: e }) => { for (let r = 0; r < 3; r++) for (let c = 0; c < 4; c++) F[12 * i + 4 * r + c] = e[4 * c + r]; };
    this.points.forEach((p, i) => rows(P, i, T.multiplyMatrices(this.toCup, p.bone.matrixWorld).multiply(p.inverse)));
    this.bones.forEach((p, i) => rows(W, i, T.multiplyMatrices(p.o.matrixWorld, p.inv)));
    gpu.setBones(P, W, this.toCup.elements);
    const out = await gpu.frame({ q, qm, slots, alpha: b.alpha, draw: true, tap: b.watched }, b.B, b.n, 0).catch(e => { if (!this.gone) throw e; }); // disposed meanwhile: its buffers are gone
    if (!out || this.gone || b.gpu !== this || b.q !== q) return; // or reset, or put aside
    if (out.tap && slots.length) { const { w, h1, h2, dq } = out.tap; b.seen = { x: Float32Array.from([...out.qm, ...(slots.length > 1 ? q : qm), ...w, ...slots.at(-1).subarray(AT.net, AT.net + 105)]), y: [h1, h2, dq] }; }
    q.set(out.q), qm.set(out.qm);
    this.ms += 0.05 * (performance.now() - t0 - this.ms);
    this.pressed = out.f.reduce((s, f) => s + Math.max(f, 0), 0); // N
    for (const { base, list, pos, nrm } of this.parts) {
      const x = pos.array, y = nrm.array;
      for (let i = 0, e = 4 * base; i < list.length; i++, e += 4) { const o = 3 * list[i]; for (let c = 0; c < 3; c++) (x[o + c] = out.x[e + c]), (y[o + c] = out.n[e + c]); }
      (pos.needsUpdate = true), (nrm.needsUpdate = true);
    }
  }

  dispose() { (this.gone = true), this.gpu.destroy(); }
}

function twins(P) { // per vertex the first one at its place (normals.js)
  const first = new Map();
  return Int32Array.from({ length: P.length / 3 }, (_, i) => { const k = place(P, i); if (!first.has(k)) first.set(k, i); return first.get(k); });
}
