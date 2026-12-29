// A bra: where it acts and what it does there. It acts on nodes of the model's own skin, so nothing about it moves by itself (cupNodes).
// Every model has the cup it was captured in; one with man.shape takes a cup of any shape. The user's five numbers then say what the cup
// covers and where it sits; from them come the forces' weights on every node (HoldBra's laws, bra.js) and the stabilisation P of the
// step. The network never sees the shape, only the state these forces lead to.
//   apex    mm above the front point     angle   deg: 60 a triangle, 180 a straight upper edge     tilt   deg: + = the outer side higher
//   up      mm the cup sits higher       gather  mm it sits further in                             lining  mm: how soft it is
// shape null: the cup the model was captured in.
import { HoldBra } from "./bra.js";
import { inverse } from "./linear.js";

const smoothstep = x => ((x = Math.min(Math.max(x, 0), 1)), x * x * (3 - 2 * x));

// The nodes a bra can reach (cup_node: of the left breast; then the right one's, their mirror images) -> per node
//   J 3 x n_q: its move per state unit     N the lining's normal     X its captured place, d: standing, off it     Y: how far it goes with either clavicle's turn
//   lining, hold, mid: the captured cup, m2     at (mm up, outward, along the skin from the front point), area (m2), med (0..1: on the breast, not between the two): for a cup of any shape
export function cupNodes({ modes: K }, a) {
  const { cup_node: at, basis: B, basis_scale: scale, ref_mirror: mirror, ref_X: X } = a, m = at.length, n = 2 * m, V = mirror.length, J = new Float32Array(6 * n * K), z = c => (c === 2 ? -1 : 1);
  for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) for (let k = 0, o = (3 * i + c) * 2 * K; k < K; k++) { // it goes with its own breast's numbers, and with the other's as its twin does with those of its own
    const v = at[i % m], w = mirror[v], [l, r] = i < m ? [v, w] : [w, v];
    (J[o + k] = scale[k] * B[(k * V + l) * 3 + c]), (J[o + K + k] = z(c) * scale[k] * B[(k * V + r) * 3 + c]);
  }
  const both = (v, w, side = () => 1) => v && Float64Array.from({ length: n * w }, (_, i) => v[i % (m * w)] * (i < m * w ? 1 : side(i % w)));
  const d = both(a.cup_d, 3, z), own = both(a.cup_own, 3), of = c => own.filter((_, i) => i % 3 === c);
  return { n, J, d, N: both(a.cup_n, 3, z), at: both(a.cup_at, 3), area: both(a.cup_area, 1), med: both(a.cup_med, 1), lining: of(0), hold: of(1), mid: of(2),
    X: d.map((v, i) => { const e = Math.floor(i / 3), p = at[e % m]; return X[3 * (e < m ? p : mirror[p]) + (i % 3)] - v; }),
    Y: Float64Array.from({ length: 6 * n }, (_, i) => { const e = Math.floor(i / 6), k = i % 6; return e < m ? a.cup_Y[i] : z(k % 3) * a.cup_Y[6 * (e - m) + ((k + 3) % 6)]; }) };
}

// 0 a triangle, 1 a sports bra or a wrapped chest, 2 any other cup
const family = ({ apex, angle }) => (angle < 120 ? 0 : apex > 35 && angle > 160 ? 1 : 2);

// Is there such a garment? The combinations the training left out
export function sensible(range, s) {
  for (const [k, [lo, hi]] of Object.entries(range)) if (!(s[k] >= lo && s[k] <= hi)) return false;
  const f = family(s);
  if (f === 0) return s.apex >= 20 && s.tilt <= 12 && s.up <= 6 && s.gather <= 5;
  if (f === 1) return s.up <= 6 && s.gather <= 3;
  return s.gather <= 2 + 0.6 * s.up;
}

// How much a cup covers a place, 0..1: mm up, mm outward, mm along the skin from the front point
export function covering({ low, edge }, { apex, angle, tilt }) {
  const r = Math.PI / 180, i = (angle / 2 - tilt) * r, e = (angle / 2 + tilt) * r, [si, ci, se, ce] = [Math.sin(i), Math.cos(i), Math.sin(e), Math.cos(e)], both = angle <= 180 ? Math.min : Math.max;
  return (up, out, far) => smoothstep(Math.min(both((apex - up) * si + out * ci, (apex - up) * se - out * ce), low + 4 * Math.max(out - 20, 0) - far) / edge); // both: mm inside of its inner and outer line
}
export function cover({ man, cup: { n, at, hold, area } }, shape) { // -> per node; null: the captured cup's
  const c = shape && covering(man.shape, shape);
  return Float64Array.from({ length: n }, (_, i) => (c ? c(at[3 * i], at[3 * i + 1], at[3 * i + 2]) : hold[i] / area[i]));
}

// Its area over the captured cup's; the training's cups are above 0.25, and carry at most the highest lift x this
export function share(run, shape) {
  const { n, area, med } = run.cup, c = cover(run, shape);
  let s = 0;
  for (let i = 0; i < n; i++) s += c[i] * area[i] * med[i];
  return s / run.man.shape.own_area;
}

// The captured cup, as near as the numbers come: 1.5 mm apart at most while standing, 0.4 mm on the whole
export const USUAL = { apex: 5, angle: 182, tilt: 29, up: 0, gather: 0, lining: 30 };
export const LINING = [6, 30]; // mm

export const fits = (run, shape) => sensible(run.man.shape.range, shape) && (shape.angle > 60 || share(run, shape) > 0.25); // is there such a bra? Only a narrow one can be too small
export const carries = ({ man: { bra: { lifts } } }, size) => lifts.at(-1) * Math.min(1, 1.5 * size); // the lift (%) a cup of a size can carry, 1.5 x the training's: compared with the exact answer up to 1.4 x

// A bra ready to wear: { refused } for a shape there is no garment of, else { most, lift, cup, P, bra }. most: the lift it can carry (%)
export function fitted(run, { lift, hold, press, shape }, S) {
  if (shape && !fits(run, shape)) return { refused: true };
  const most = carries(run, shape ? share(run, shape) : 1), kept = Math.min(lift, most), cup = { ...forces(run, { lift: kept, hold, press, shape }), shape };
  return { most, lift: kept, cup, P: stabilise(run, cup, S), bra: new HoldBra(run.cup, cup, run.man.bra) };
}

// { lift %, hold, press kPa/m, shape: the numbers above or null } -> on: per node N/m of the lining, of hold, of press, and of the push
// between the cups; pre: m the lining is pressed in where the cup sits; shift: m the cup is moved (up, forward, outward)
export function forces(run, { lift, hold, press, shape }) {
  const { man: { bra: own, shape: m }, cup } = run, { n, area, med, N } = cup, on = new Float32Array(4 * n), put = (i, ...v) => on.set(v, 4 * i), of = (lift / 100) * own.weight;
  if (!shape) {
    const k = of / (own.pre * own.down);
    for (let i = 0; i < n; i++) put(i, k * cup.lining[i], 1e3 * hold * cup.hold[i], 1e3 * press * cup.hold[i], k * cup.mid[i]);
    return { on, pre: own.pre, shift: [0, 0, 0] };
  }
  const c = cover(run, shape), pre = shape.lining / 1e3;
  let down = 0; // the lift on the left breast per Pa of the lining
  for (let i = 0; i < n / 2; i++) down -= area[i] * c[i] * med[i] * N[3 * i];
  for (let i = 0; i < n; i++) { const w = area[i] * c[i]; put(i, (of / (pre * down)) * w * med[i], 1e3 * hold * w, 1e3 * press * w, (of / (m.depth * down)) * m.mid * w * (1 - med[i])); }
  return { on, pre, shift: [shape.up / 1e3, 0, -shape.gather / 1e3] };
}

// What the step still gives way in it: P = (I + S H / 4)^-1, H its stiffness on the state as the captured shape stands
export function stabilise({ man: { bra: { toe } }, cup: { n, N, J } }, { on, pre, shift }, S) {
  const NQ = Math.sqrt(S.length), H = new Float64Array(NQ * NQ), r = new Float64Array(NQ);
  const lifted = Math.min(Math.max(shift[0] / toe, 0), 1), add = k => { for (let x = 0; x < NQ; x++) { const v = k * r[x]; if (v) for (let y = 0; y <= x; y++) H[x * NQ + y] += v * r[y]; } };
  for (let i = 0; i < n; i++) {
    const o = 3 * i, z = i < n / 2 ? shift[2] : -shift[2], row = o * NQ; // outward of the right breast is the other way
    if (on[4 * i] && pre - N[o] * shift[0] - N[o + 1] * shift[1] - N[o + 2] * z > 0) {
      for (let k = 0; k < NQ; k++) r[k] = N[o] * J[row + k] + N[o + 1] * J[row + NQ + k] + N[o + 2] * J[row + 2 * NQ + k];
      add(on[4 * i]);
    }
    const u = lifted * (on[4 * i + 1] + on[4 * i + 3]); // moved up, its springs pull already
    if (u) r.set(J.subarray(row, row + NQ)), add(u);
  }
  const M = new Float64Array(NQ * NQ);
  for (let x = 0; x < NQ; x++) for (let y = 0; y < x; y++) H[y * NQ + x] = H[x * NQ + y];
  for (let x = 0; x < NQ; x++) for (let k = 0; k < NQ; k++) { const v = 0.25 * S[x * NQ + k]; if (v) for (let y = 0; y < NQ; y++) M[x * NQ + y] += v * H[k * NQ + y]; }
  for (let x = 0; x < NQ; x++) M[x * NQ + x] += 1;
  return inverse(M, NQ);
}
