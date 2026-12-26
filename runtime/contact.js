// What a contact needs to know of a character, made of the places its vertices have on the model (carrier.js).
import { Matrix4, Vector3 } from "three";
import { mul3, turned } from "./carrier.js";
import { way } from "./gpu/model.js";

// The places the contact is solved at, bound to the bones as the triangle each lies on: { y (where every bone is at rest), bone, w: 4
// each, bones: [{ bone, inverse }] }. layer: Carrier.layer(); parts: Character.mesh()es; baked: { A, b, Ai, meshes: [{ q }] }
export function bind(layer, parts, { b, Ai, meshes }, frame) {
  const N = layer.S.length / 3, bones = [], y = [], bone = [], weight = [];
  const number = (bone, inverse) => { let k = bones.findIndex(e => e.bone === bone && e.inverse.elements.every((v, i) => Math.abs(v - inverse.elements[i]) < 1e-4)); if (k < 0) (k = bones.length), bones.push({ bone, inverse }); return k; };
  for (let p = 0; p < N; p++) {
    const S = layer.S.subarray(3 * p, 3 * p + 3), on = layer.on[p] ?? nearestVertex(meshes, S), { skeleton, geometry: { attributes: { skinIndex: J, skinWeight: W } } } = parts[on.m].source, w = new Map();
    on.ids.forEach((v, k) => { let all = 0; for (let c = 0; c < 4; c++) all += W.getComponent(v, c); for (let c = 0; c < 4; c++) { const j = J.getComponent(v, c); w.set(j, (w.get(j) ?? 0) + (on.w[k] * W.getComponent(v, c)) / all); } });
    const top = [...w].sort((a, b) => b[1] - a[1]).slice(0, 4), sum = top.reduce((s, e) => s + e[1], 0), M = new Matrix4();
    M.elements.fill(0);
    for (const [j, x] of top) new Matrix4().multiplyMatrices(skeleton.bones[j].matrixWorld, skeleton.boneInverses[j]).elements.forEach((v, i) => (M.elements[i] += (x / sum) * v));
    const d = [0, 1, 2].map(i => S[i] - b[i]), v = new Vector3(...Ai.map(r => r[0] * d[0] + r[1] * d[1] + r[2] * d[2])).applyMatrix4(frame).applyMatrix4(M.invert());
    y.push(v.x, v.y, v.z);
    for (let c = 0; c < 4; c++) bone.push(top[c] ? number(skeleton.bones[top[c][0]], skeleton.boneInverses[top[c][0]]) : 0), weight.push(top[c] ? top[c][1] / sum : 0);
  }
  return { y, bone, w: weight, bones };
}

function nearestVertex(meshes, S) {
  let best = Infinity, on;
  meshes.forEach(({ q: P }, m) => { for (let v = 0; v < P.length / 3; v++) { const d = (P[3 * v] - S[0]) ** 2 + (P[3 * v + 1] - S[1]) ** 2 + (P[3 * v + 2] - S[2]) ** 2; if (d < best) (best = d), (on = { m, ids: [v], w: [1] }); } });
  return on;
}

// A dent of the vertices idx, turned cup frame -> the space of part.back
export const dentSpace = (part, idx, { turn }) => Array.from(idx).flatMap(v => mul3(part.back(v), turn.Ai).flat());

// How the drawn vertices of a mesh are pushed out of a collider: { ids, X: their places, row: way(), 10 numbers and 2 spare each }
export function pushes(skin, count, layer, baked, { q, L, R }) {
  const sides = [0, 1].map(k => Array.from({ length: count[k] }, (_, i) => i + k * count[0])), ids = [...new Set([...L.idx, ...R.idx])].sort((a, b) => a - b), at = turned(baked, q);
  return { ids, X: ids.flatMap(v => [...at.subarray(3 * v, 3 * v + 3)]), row: ids.flatMap(v => [...way(skin, layer, sides, q.subarray(3 * v, 3 * v + 3)), 0, 0]) };
}
