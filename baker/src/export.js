// A baked character -> its own file with the nodes and the shape keys in it (runtime/file.js). The page saves it, build/bake_torso.mjs makes the viewer's torso.
import { links } from "../../runtime/carrier.js";
import { FORMAT, addNodes } from "../../runtime/file.js";

export function exported(char, parts, baked, pkg, bones, keep = true) { // -> Blob; parts: character.js mesh(), baked: Baker.bake() of them, bones: { chest, left, right }; keep: with the shape keys
  const { meshes, A, b, turn, blend } = baked, { man } = pkg, keys = Array.from({ length: man.modes }, (_, i) => `jiggle_${String(i + 1).padStart(2, "0")}`);
  const unit = keys.map(() => 0); // the runtime's coefficient * unit = the key's value: at 1 the point that moves most moves 10 mm
  for (const { idx, delta: d } of meshes.flatMap(m => [m.L, m.R])) for (let i = 0; i < d.length; i += 3) { const k = Math.floor(i / 3 / idx.length); unit[k] = Math.max(unit[k], Math.hypot(d[i], d[i + 1], d[i + 2]) / 0.01); }
  const own = ({ idx, delta: d }, { back }) => { // chest frame -> the mesh's space, per unit of the key
    const M = Array.from(idx, back), n = idx.length, out = new Float32Array(d.length);
    for (let i = 0; i < d.length / 3; i++) for (let c = 0, m = M[i % n], u = unit[Math.floor(i / n)] || 1; c < 3; c++) out[3 * i + c] = (m[c][0] * d[3 * i] + m[c][1] * d[3 * i + 1] + m[c][2] * d[3 * i + 2]) / u;
    return { idx, delta: out };
  };
  const about = { format: FORMAT, model: man.name, license: man.license, check: Array.from(pkg.a.q_off.subarray(0, 4)), unit, bones: Object.fromEntries(Object.entries(bones).map(([k, b]) => [k, b.userData.name ?? b.name])), A, b, turn: { A: turn.A, b: turn.b }, blend };
  return addNodes(char.file, meshes.map((m, i) => ({ ...char.number(parts[i].source), ...links(m.where), share: m.share, ...(keep && { L: own(m.L, parts[i]), R: own(m.R, parts[i]) }) })), keep ? keys : null, about);
}
