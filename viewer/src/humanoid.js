// Which node of a character or a clip is which part of a human body, and how it stands at rest.
// Names: a VRM file says it itself, any other rig is read by its bones' names (VRoid, Mixamo, Biped, Unreal, Unity, Rigify).
// Parts: hips, torso (from the hips up, any number), neck, head, and with _L / _R: shoulder, upperArm, lowerArm, hand, upperLeg,
// lowerLeg, foot, toes, thumb1..3, index1..3, middle1..3, ring1..3, little1..3.
import { Matrix4, Quaternion, Vector3 } from "three";

export const MAIN = ["hips", "neck", "head", ...["L", "R"].flatMap(s => ["shoulder", "upperArm", "lowerArm", "hand", "upperLeg", "lowerLeg", "foot"].map(k => `${k}_${s}`))]; // the ones the page lets one correct
const NAMES = {
  hips: "hips|hip|pelvis", neck: "neck1?|neck0?1", head: "head",
  shoulder: "clavicle|shoulder|collar|collarbone", upperArm: "upperarm|uparm|arm", lowerArm: "lowerarm|forearm|lowarm", hand: "hand|wrist",
  upperLeg: "thigh|upperleg|upleg", lowerLeg: "calf|shin|lowerleg|leg|lowleg", foot: "foot|ankle", toes: "toe0?|toes|toebase|ball",
};
const PARTS = Object.entries(NAMES).map(([k, r]) => [k, new RegExp(`^(${r})$`)]), FINGERS = ["thumb", "index", "middle", "ring", "little"];
const LINKS = { metacarpal: 1, proximal: 1, intermediate: 2, distal: 3 };
const SKIP = /^(mixamorig\d*|bip\d*|j|c|def|valvebiped|cc|base)$/, SIDES = { l: "L", left: "L", r: "R", right: "R" };

export function part(name) { // "Bip01 L Finger01", "mixamorig:LeftUpLeg", "index_01_l" ... -> "thumb2_L", "upperLeg_L", "index1_L", or null
  const words = name.replace(/([a-z\d])([A-Z])/g, "$1 $2").replace(/([A-Z])([A-Z][a-z])/g, "$1 $2").toLowerCase().split(/[^a-z\d]+/).filter(w => w && !SKIP.test(w));
  const side = words.map(w => SIDES[w]).find(Boolean), word = words.filter(w => !SIDES[w]).join("");
  const biped = /^finger(\d)(\d?)$/.exec(word), finger = /^(?:hand)?(thumb|index|middle|ring|little|pinky)(?:finger)?(?:0?([1-3])|(metacarpal|proximal|intermediate|distal))$/.exec(word);
  if (biped) return side && +biped[1] < 5 && +biped[2] < 3 ? `${FINGERS[biped[1]]}${+biped[2] + 1}_${side}` : null;
  if (finger) { const [, f, n, link] = finger; return side ? `${f === "pinky" ? "little" : f}${n ?? (f === "thumb" && link === "proximal" ? 2 : LINKS[link])}_${side}` : null; }
  const k = PARTS.find(([, r]) => r.test(word))?.[0];
  return !k ? null : ["hips", "neck", "head"].includes(k) ? (side ? null : k) : side ? `${k}_${side}` : null;
}

const TORSO = /^(spine|chest|upperChest)$/;
const vrmPart = (n, old) => { // a VRM bone's name -> ours; VRM 0.x calls the thumb's links proximal, intermediate, distal
  const [, side, rest] = /^(left|right)?(.*)$/.exec(n), own = rest[0].toLowerCase() + rest.slice(1), f = /^(thumb|index|middle|ring|little)(Metacarpal|Proximal|Intermediate|Distal)$/.exec(own);
  const link = f && (f[1] === "thumb" && f[2] === "Proximal" && !old ? 2 : LINKS[f[2].toLowerCase()]);
  return (f ? `${f[1]}${link}` : own) + (side ? `_${side[0].toUpperCase()}` : "");
};

// parser: GLTFLoader's of the file
export async function readHumanoid(root, parser) {
  const { VRMC_vrm: vrm, VRMC_vrm_animation: vrma, VRM: old } = parser?.json.extensions ?? {}, nodes = new Map();
  const list = old?.humanoid?.humanBones?.map(b => [b.bone, b.node]) ?? Object.entries((vrm ?? vrma)?.humanoid?.humanBones ?? {}).map(([n, b]) => [n, b.node]);
  if (list.length) for (const [n, i] of list) nodes.set(vrmPart(n, !!old), await parser.getDependency("node", i));
  else root.traverse(o => { const k = !o.isMesh && part(o.userData.name ?? o.name); if (k && !nodes.has(k)) nodes.set(k, o); });
  return new Humanoid(root, nodes);
}

export class Humanoid {
  constructor(root, nodes) {
    this.root = root, this.nodes = nodes, this.hips = nodes.get("hips");
    root.updateWorldMatrix(true, true);
    const top = nodes.get("neck") ?? nodes.get("head"), up = [];
    for (let o = (nodes.get("shoulder_L") ?? nodes.get("upperArm_L") ?? top)?.parent; o && o !== this.hips; o = o === root ? null : o.parent) up.unshift(o);
    const named = ["spine", "chest", "upperChest"].map(k => nodes.get(k)).filter(Boolean), taken = new Set([...nodes].filter(([k]) => !TORSO.test(k)).map(([, o]) => o));
    this.torso = named.length ? named : up.filter(o => !taken.has(o) && (up[0]?.parent === this.hips || /spine|chest|torso|waist/i.test(o.name))); // some rigs hang the shoulders from the neck
    this.rest = new Map(); // node -> { p, q } in the world, standing at rest
    for (const o of [...nodes.values(), ...this.torso]) this.rest.set(o, { p: o.getWorldPosition(new Vector3()), q: o.getWorldQuaternion(new Quaternion()) });
    this.local = new Map([...this.rest.keys()].map(o => [o, [o.position.clone(), o.quaternion.clone()]]));
    this.body = this.standing();
  }

  get complete() { return !!(this.hips && this.torso.length && this.body); }
  at(k) { return this.rest.get(this.nodes.get(k))?.p; }

  standing() { // the rotation (left, up, front) -> world
    const pair = ["upperLeg", "upperArm", "shoulder"].find(k => this.at(`${k}_L`) && this.at(`${k}_R`)), head = this.at("neck") ?? this.at("head") ?? this.rest.get(this.torso.at(-1))?.p;
    if (!pair || !head || !this.hips) return null;
    const snap = (v, limit) => { const a = v.toArray(), i = a.reduce((b, x, k) => (Math.abs(x) > Math.abs(a[b]) ? k : b), 0); return Math.abs(a[i]) > limit ? v.fromArray([0, 0, 0].map((_, k) => (k === i ? Math.sign(a[i]) : 0))) : v; };
    const up = snap(head.clone().sub(this.at("hips")).normalize(), 0.9), l = this.at(`${pair}_L`).clone().sub(this.at(`${pair}_R`)), left = snap(l.addScaledVector(up, -l.dot(up)).normalize(), 0.98);
    return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(left, up, new Vector3().crossVectors(left, up)));
  }

  length(...parts) { let sum = 0; for (let i = 1; i < parts.length; i++) { const a = this.at(parts[i - 1]), b = this.at(parts[i]); if (!a || !b) return 0; sum += a.distanceTo(b); } return sum; }

  // The same rig with another node (or none) as part k
  with(k, node) {
    this.stand();
    const nodes = new Map(this.nodes);
    return node ? nodes.set(k, node) : nodes.delete(k), new Humanoid(this.root, nodes);
  }

  stand() { for (const [o, [p, q]] of this.local) o.position.copy(p), o.quaternion.copy(q); }
}
