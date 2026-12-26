// A placement as a file:
//   A, b   cup = A p + b, p: meters in the rest frame of the chest bone
//   blend  (may be missing) { up, down, side } m: how far the moves run out past the simulated skin (carrier.js BLEND)
//   A0     (may be missing) an older bake's directions: only its sizes count, the tilt of the moves is always 0 (carrier.js upright)
import { mul3 } from "../../runtime/carrier.js";

const nameOf = bone => bone.userData.name ?? bone.name; // as in the file, not as three.js writes it
function between(bone, frame) { // the chest frame's axes and origin in the bone's rest frame
  const e = bone.matrixWorld.elements, f = frame.elements, R3 = [0, 1, 2];
  const axes = R3.map(c => { const v = R3.map(r => e[4 * c + r]), l = Math.hypot(...v); return v.map(x => x / l); });
  return { C: axes.map(a => R3.map(c => R3.reduce((s, r) => s + a[r] * f[4 * c + r], 0))), o: axes.map(a => R3.reduce((s, r) => s + a[r] * (f[12 + r] - e[12 + r]), 0)) };
}
const times = (A, v) => A.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]), flip = C => C.map((_, i) => C.map(r => r[i]));

export function writeFit({ A, b, A0, blend }, bone, frame) { // of the chest frame -> the file
  const { C, o } = between(bone, frame), M = mul3(A, flip(C)), x = times(M, o);
  return { format: "mlbd-fit 1", bone: nameOf(bone), A: M, b: b.map((v, i) => v - x[i]), ...(blend ? { blend } : {}), ...(A0 ? { A0: mul3(A0, flip(C)) } : {}) };
}

export function readFit(text, bone, frame) { // the file -> of the chest frame; throws what is wrong with it: "file" or "bone"
  let d;
  try { d = JSON.parse(text); } catch { throw new Error("file"); }
  const row = v => Array.isArray(v) && v.length === 3 && v.every(Number.isFinite), square = M => Array.isArray(M) && M.length === 3 && M.every(row);
  if (!square(d?.A) || !row(d.b) || (d.A0 !== undefined && !square(d.A0)) || (d.blend !== undefined && !["up", "down", "side"].every(k => d.blend?.[k] >= 0 && d.blend[k] <= 0.1))) throw new Error("file");
  if (d.bone !== undefined && d.bone !== nameOf(bone)) throw Object.assign(new Error("bone"), { bone: d.bone });
  const { C, o } = between(bone, frame), x = times(d.A, o);
  return { A: mul3(d.A, C), b: d.b.map((v, i) => v + x[i]), ...(d.blend !== undefined ? { blend: d.blend } : {}), ...(d.A0 ? { A0: mul3(d.A0, C) } : {}) };
}
