// A skinned glTF / VRM: rest pose, bones, meshes in the chest frame.
import { Matrix3, Matrix4, Vector3 } from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";

const LIMB = /upper_?arm|lower_?arm|fore_?arm|elbow|wrist|hand|finger|index|middle|ring|pinky|little|thumb|neck|head|hair/i;
const LIMB_FROM = 0.2, LIMB_TO = 1; // share of such bones in a vertex: up to the first it goes with the breast in full, from the second not at all. The fold in front of the armpit has 0.2 to 0.3; a short way between the two creases the skin beside it
const smoothstep = x => ((x = Math.min(Math.max(x, 0), 1)), x * x * (3 - 2 * x));
const SHOULDER = "(clavicle|shoulder|collar)"; // first match wins
const side = (s, word) => [new RegExp(`${SHOULDER}\\w*?([_\\-. ]${s}|${word})$`, "i"), new RegExp(`(^|[_\\-. ])(${s}|${word})[_\\-. ]?${SHOULDER}`, "i"), new RegExp(`${word}${SHOULDER}`, "i")];
const GUESS = { chest: [/upper_?chest/i, /spine_?0?3/i, /spine_?0?2/i, /chest$/i, /spine/i], left: side("l", "left"), right: side("r", "right") };

export async function readCharacter(buffer) {
  const { scene, parser } = await new GLTFLoader().parseAsync(buffer, ""), character = new Character(scene);
  (character.file = buffer), (character.parser = parser), (character.number = m => { const { meshes, primitives } = parser.associations.get(m); return { mesh: meshes, primitive: primitives }; }); // its place in the file
  return character;
}

export class Character {
  constructor(scene) {
    this.root = scene;
    scene.updateMatrixWorld(true);
    this.meshes = [];
    const bones = new Set();
    scene.traverse(o => { if (o.isSkinnedMesh) this.meshes.push(o), o.skeleton.bones.forEach(b => bones.add(b)); });
    if (!this.meshes.length) throw new Error("no skinned mesh");
    this.bones = [...bones];
    const guess = k => { for (const r of GUESS[k]) { const b = this.bones.find(b => r.test(b.name)); if (b) return b; } return null; };
    this.guess = { chest: guess("chest"), left: guess("left"), right: guess("right") };
    const parent = this.guess.left?.parent; // the bone the clavicles hang from, whatever it is called
    if (parent && bones.has(parent) && parent === this.guess.right?.parent) this.guess.chest = parent;
  }

  // The chest frame (columns: up, front, left): up = the world's, left = from the right clavicle to the left one
  frame({ chest, left, right }) {
    const at = b => new Vector3().setFromMatrixPosition(b.matrixWorld), up = new Vector3(0, 1, 0), l = at(left).sub(at(right));
    l.y = 0;
    if (l.length() < 1e-4 || chest === left || chest === right) throw new Error("three different bones are needed");
    l.normalize();
    for (const v of [new Vector3(1, 0, 0), new Vector3(0, 0, 1)]) if (Math.abs(l.dot(v)) > 0.98) l.copy(v).multiplyScalar(Math.sign(l.dot(v))); // almost along an axis: along it
    return new Matrix4().makeBasis(up, new Vector3().crossVectors(l, up), l).setPosition(at(chest).addScaledVector(l, at(left).add(at(right)).multiplyScalar(0.5).sub(at(chest)).dot(l))); // on the plane between the clavicles
  }

  // A mesh for the baker and the screen: rest positions in the chest frame
  mesh(m, frame) {
    const inv = frame.clone().invert(), g = m.geometry, n = g.attributes.position.count, v = new Vector3(), p = new Float64Array(3 * n), carried = new Float32Array(n);
    const joint = g.attributes.skinIndex, weight = g.attributes.skinWeight, { bones, boneInverses } = m.skeleton, limb = bones.map(b => LIMB.test(b.name));
    const T = new Matrix4(), M = new Matrix4(), F = new Matrix3().setFromMatrix4(frame), skin = bones.map((b, j) => new Matrix4().multiplyMatrices(b.matrixWorld, boneInverses[j]));
    const toWorld = i => { // the vertex's own matrix: mesh space -> rest pose
      M.elements.fill(0);
      let all = 0;
      for (let k = 0; k < 4; k++) { const w = weight.getComponent(i, k); if (w) (all += w), skin[joint.getComponent(i, k)].elements.forEach((x, e) => (M.elements[e] += w * x)); }
      return M.multiplyScalar(1 / (all || 1)).multiply(m.bindMatrix);
    };
    for (let i = 0; i < n; i++) {
      v.fromBufferAttribute(g.attributes.position, i).applyMatrix4(toWorld(i)).applyMatrix4(inv).toArray(p, 3 * i);
      let w = 0, all = 0;
      for (let k = 0; k < 4; k++) { const x = weight.getComponent(i, k); (all += x), limb[joint.getComponent(i, k)] && (w += x); }
      carried[i] = 1 - smoothstep((w / (all || 1) - LIMB_FROM) / (LIMB_TO - LIMB_FROM));
    }
    const back = i => { // chest frame -> mesh space, for a displacement of vertex i
      const e = new Matrix3().setFromMatrix4(toWorld(i)).invert().multiply(F).elements;
      return [0, 1, 2].map(r => [e[r], e[3 + r], e[6 + r]]);
    };
    const triangles = g.index ? Uint32Array.from(g.index.array) : Uint32Array.from({ length: n }, (_, i) => i);
    return { name: m.name, source: m, p, triangles, carried, back };
  }
}
