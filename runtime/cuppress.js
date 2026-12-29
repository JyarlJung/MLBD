// The cup pressed into the skin, as the tissue gives way: a look, not a force on the state. What a push on any place of the skin does to
// the rest of it is the FEM's own answer (weights/NAME.press.bin: its stiffness at the captured shape, both breasts pushed alike, the
// middle of their mass held: where that goes is the dynamics' part). From it, for a cup of any shape: everything it covers sits 1 mm
// deeper, it only pushes, and the skin around follows as it must. feedback.js adds the fields to the vertices.
// Between the breasts the cloth goes straight across: where the skin turns away from it, it is pressed in less and less and then not at all.
//   depth = the setting x the force the bra carries now / what the usual one carries. No bra or no lift: 0, nothing stays behind
// A model that knows one cup only (no man.shape): what is painted on the mesh is what the cup covers, each side its own, and where
// nothing is painted the captured cup. While it is being painted (set.painting) the press shows as in the usual bra, standing.
const MOST = 6, LOAD = 0.4, EASE = 1 / 30, INNER = 0.35, R = 0.010, SOFT = 3, FIRM = 0.3, SWEEPS = [16, 6, 80]; // mm; of a breast's weight: carried by the usual bra; s, on a force that is a step old; how far the skin turns to the middle where the cloth leaves it (sine); m around a vertex; mm: the edge between two points of the skin; at once, a frame, in all
const smoothstep = x => ((x = Math.min(Math.max(x, 0), 1)), x * x * (3 - 2 * x)), C3 = [0, 1, 2];

export async function readPress(weights) { // of a model with cups -> { n: the points a cup can push, m: all of the tissue's skin, those first, P: where, show: how much of the press shows there, 0..1, F: the triangles of the points, X, N, at, own: a point's captured place, its normal, where it is on the breast (cupNodes) and how much the captured cup covers it, q, top: what a push of 1 N on point j does, 3 x m }
  const r = await fetch(weights.replace(/\.safetensors$/, ".press.bin"));
  if (!r.ok) return null;
  const b = await r.arrayBuffer(), [n, m, f] = new Uint32Array(b, 0, 3), own = 12 + 4 * n + 16 * m, at = own + 40 * n, o = new Float32Array(b, own, 10 * n), part = (from, w) => Float64Array.from({ length: w * n }, (_, i) => o[10 * Math.floor(i / w) + from + (i % w)]);
  return { n, m, top: new Float32Array(b, 12, n), P: new Float32Array(b, 12 + 4 * n, 3 * m), show: new Float32Array(b, 12 + 4 * n + 12 * m, m), q: new Int16Array(b, at, 3 * m * n), F: new Uint16Array(b, at + 6 * m * n, 3 * f), X: part(0, 3), N: part(3, 3), at: part(6, 3), own: part(9, 1) };
}

export class CupPress {
  // parts: per mesh q (cup frame), share, paint (or none: file.js), idx and M of its moving vertices (actor.js); set: { depth }: mm, in the usual bra, standing; read every frame
  // of: { worn, old, ease }: the bras now (Breast)
  constructor(of, { man }, parts, press, set) {
    const { n, m, P, q, top, show, N } = press, G = new Float32Array(n * n);
    for (let j = 0; j < n; j++) for (let i = 0, k = top[j] / 32767, o = 3 * m * j; i < n; i++) G[j * n + i] = k * (N[3 * i] * q[o + 3 * i] + N[3 * i + 1] * q[o + 3 * i + 1] + N[3 * i + 2] * q[o + 3 * i + 2]);
    Object.assign(this, { of, press, set, man, G, fields: new Map(), mask: 0, across: Float64Array.from({ length: n }, (_, i) => Math.max(1 - (Math.min(N[3 * i + 2], 0) / INNER) ** 2, 0)) }); // across: of the depth, per point
    this.free = !man.shape; // painted, not given by a formula
    const cells = new Map(), key = (x, y, z) => `${Math.floor(x / R)} ${Math.floor(y / R)} ${Math.floor(z / R)}`;
    for (let p = 0; p < m; p++) { const k = key(P[3 * p], P[3 * p + 1], P[3 * p + 2]); cells.has(k) ? cells.get(k).push(p) : cells.set(k, [p]); }
    this.parts = parts.map(({ q: X, share, paint, idx, M }) => {
      const from = [0], node = [], w = [], range = [], usual = [], left = [];
      for (const o of idx) {
        const l = share[o] > 0 ? around(P, cells, key, [X[3 * o], X[3 * o + 1], Math.abs(X[3 * o + 2])]) : [];
        for (const [p, v] of l) node.push(p), w.push(v);
        from.push(node.length), range.push(l.length ? smoothstep(share[o]) : 0), usual.push(Math.min(Math.max(l.reduce((s, [p, v]) => s + v * show[p], 0), 0), 1)), left.push(smoothstep(0.5 + X[3 * o + 2] / 0.03));
      }
      return { ids: idx, M, from: Int32Array.from(from), node: Int32Array.from(node), w: Float32Array.from(w), range, usual, fade: masked({ ids: idx, range, usual }, paint), left, side: Float32Array.from(idx, o => Math.sign(X[3 * o + 2]) * smoothstep(Math.abs(X[3 * o + 2]) / 0.015)), ...(this.free && { q: X, share, ink: paint }) }; // side: sideways the two halves go apart alike, 0 in the middle
    });
    if (this.free) this.region();
  }

  // ---- painted ----
  region() { // per point of the skin and side the vertices around it, and the captured cup on the points and on the vertices
    const { n, P, m } = this.press, own = this.covers({ shape: null }), all = new Float64Array(m);
    all.set(own), (this.own = own);
    const list = this.parts.flatMap(({ ids, q }, i) => Array.from(ids, (o, e) => [i, o, e, q[3 * o], q[3 * o + 1], q[3 * o + 2]]));
    const cell = 0.012, key = (x, y, z) => `${Math.floor(x / cell)} ${Math.floor(y / cell)} ${Math.floor(z / cell)}`, cells = new Map();
    for (const v of list) { const k = key(v[3], v[4], v[5]); cells.has(k) ? cells.get(k).push(v) : cells.set(k, [v]); }
    const near = (x, y, z) => { // the four nearest vertices
      const l = [];
      for (const a of [-cell, 0, cell]) for (const b of [-cell, 0, cell]) for (const c of [-cell, 0, cell]) for (const v of cells.get(key(x + a, y + b, z + c)) ?? []) l.push([(v[3] - x) ** 2 + (v[4] - y) ** 2 + (v[5] - z) ** 2, v]);
      l.sort((a, b) => a[0] - b[0]).splice(4);
      const s = l.reduce((t, [d]) => t + 1 / (d + 1e-8), 0);
      return l.map(([d, [i, o, e]]) => [i, o, e, 1 / (d + 1e-8) / s]);
    };
    this.near = [1, -1].map(s => Array.from({ length: n }, (_, p) => near(P[3 * p], P[3 * p + 1], s * P[3 * p + 2])));
    for (const p of this.parts) { // the brush's "default" is the captured cup, not how much shows
      p.show = p.usual;
      p.usual = Array.from(p.ids, (_, e) => { let s = 0; for (let l = p.from[e]; l < p.from[e + 1]; l++) s += p.w[l] * all[p.node[l]]; return Math.min(Math.max(s, 0), 1); });
    }
    this.paint(this.parts.map(p => p.ink));
  }

  painted() { // -> per side and point 0..1: how much of it the cup covers
    const { parts, own, across } = this;
    return this.near.map(side => Float64Array.from(side, (l, p) => (across[p] > 0) * (l.some(([i, o]) => parts[i].ink?.[o]) ? l.reduce((s, [i, o, e, w]) => s + w * (parts[i].ink?.[o] ? (parts[i].ink[o] - 1) / 65534 : parts[i].usual[e]), 0) : own[p])));
  }

  drawn() { // the field of what is painted now
    const f = (this.one ??= { mask: -1, sides: [] }), n = this.press.n;
    if (f.mask !== this.mask) {
      const c = this.painted(), alike = c[0].every((v, i) => Math.abs(v - c[1][i]) < 0.02);
      f.mask = this.mask, f.parts = null;
      f.sides = (alike ? [c[0]] : c).map((c, s) => { const e = this.begin(c, f.sides[s]?.last ?? f.sides[0]?.last, true); this.sweep(e, SWEEPS[+(f.sides.length > 0)]); return e; });
    } else if (f.sides[0].done < SWEEPS[2]) f.sides.forEach(e => this.sweep(e, SWEEPS[1])), (f.parts = null);
    if (!f.parts) f.parts = this.vertices(f.sides[0].U, f.sides.at(-1).U);
    return f;
  }

  begin(c, last, part = false) { // -> what sweep() takes, from the last answer. part: a place covered by half goes half as deep, and hardly covered it is soft, so the skin there may still rise
    const { G, press: { n } } = this, on = Int32Array.from([...c.keys()].filter(i => c[i] > 0.02));
    const f = { on, x: Float64Array.from(on, i => last?.[i] ?? 0), goal: Float64Array.from(on, i => 1e-3 * this.across[i] * (part ? c[i] : 1)), slack: Float64Array.from(on, i => G[i * n + i] * (1 / (part ? smoothstep(c[i] / FIRM) : c[i]) - 1)), g: new Float64Array(on.length), done: 0 };
    on.forEach((j, b) => f.x[b] && on.forEach((i, e) => (f.g[e] += G[j * n + i] * f.x[b])));
    return f;
  }

  covers(cup) { // per point of the left breast's skin 0..1, sharp but for the edge that runs between the points
    const { man: { shape: m }, press: { n, F, X: P, at, own } } = this;
    let v;
    if (!cup.shape) v = own.map(c => c - 0.5); // the captured bra has no lines
    else {
      const { apex, angle, tilt } = cup.shape, r = Math.PI / 180, i = (angle / 2 - tilt) * r, e = (angle / 2 + tilt) * r;
      v = Float64Array.from({ length: n }, (_, p) => {
        const u = at[3 * p] - apex, o = at[3 * p + 1], one = -u * Math.sin(i) + o * Math.cos(i), two = -u * Math.sin(e) - o * Math.cos(e);
        return Math.min(angle <= 180 ? Math.min(one, two) : Math.max(one, two), m.low + 4 * Math.max(o - 20, 0) - at[3 * p + 2]);
      });
    }
    const line = [];
    for (let t = 0; t < F.length; t++) { const i = F[t], j = F[t % 3 === 2 ? t - 2 : t + 1]; if (v[i] > 0 !== v[j] > 0) { const w = v[i] / (v[i] - v[j]); line.push(C3.map(c => P[3 * i + c] + w * (P[3 * j + c] - P[3 * i + c]))); } }
    return v.map((s, i) => { let d = Infinity; for (const p of line) d = Math.min(d, (p[0] - P[3 * i]) ** 2 + (p[1] - P[3 * i + 1]) ** 2 + (p[2] - P[3 * i + 2]) ** 2); return Math.min(Math.max((SOFT + 1e3 * Math.sqrt(d) * Math.sign(s)) / (2 * SOFT), 0), 1) * (this.across[i] > 0); });
  }

  field(worn) { // of a worn bra: what 1 mm of it does; it gets better over the first frames
    const { cup } = worn;
    if (!cup) return null;
    const k = cup.shape ? [cup.shape.apex, cup.shape.angle, cup.shape.tilt].join(" ") : "own";
    let f = this.fields.get(k);
    if (!f) {
      const c = this.covers(cup);
      f = this.begin(c, this.last);
      if (this.fields.size > 30) this.fields.clear();
      this.fields.set(k, f), this.solve(f, SWEEPS[0]);
    } else if (f.done < SWEEPS[2]) this.solve(f, SWEEPS[1]);
    else if (f.mask !== this.mask) this.spread(f);
    return f;
  }

  solve(f, sweeps) { this.sweep(f, sweeps), (this.last = f.last), this.spread(f); }

  sweep(f, sweeps) { // f.x: N on the points it covers, >= 0, so that each lies 1 mm deeper (across: less): Gauss-Seidel
    const { G, press: { n, m, q, top } } = this, { on, x, g, slack, goal } = f;
    for (let s = 0; s < sweeps; s++) for (let e = 0; e < on.length; e++) {
      const o = on[e] * n, v = Math.max(0, x[e] + (goal[e] - g[e] - slack[e] * x[e]) / (G[o + on[e]] + slack[e])), d = v - x[e];
      if (d) { x[e] = v; for (let b = 0; b < on.length; b++) g[b] += d * G[o + on[b]]; }
    }
    f.done += sweeps, f.force = x.reduce((s, v) => s + v, 0), f.last = new Float64Array(n);
    const U = new Float32Array(3 * m); // m, per mm of depth
    on.forEach((j, e) => { f.last[j] = x[e]; if (x[e]) for (let i = 0, k = (-x[e] * top[j]) / 32767, o = 3 * m * j; i < 3 * m; i++) U[i] += k * q[o + i]; });
    f.U = U;
  }

  paint(list) { // another mask, per mesh: a vertex' number in the file
    this.parts.forEach((p, i) => ((p.ink = list[i]), (p.fade = masked(p, list[i])))), this.mask++;
  }

  spread(f) { (f.mask = this.mask), (f.parts = this.vertices(f.U)); }

  vertices(L, R = L) { // the points' moves for the left and the right breast, each as on the left -> per mesh its vertices' moves
    return this.parts.map(({ ids, from, node, w, fade: tint, show, range, left, side, M }) => {
      const fade = show ? show.map((v, e) => v * range[e]) : tint;
      const D = new Float32Array(3 * ids.length);
      for (let k = 0, r = 0; k < ids.length; k++, r += 9) {
        let a = 0, b = 0, c = 0;
        for (const [U, s] of L === R ? [[L, 1]] : [[L, left[k]], [R, 1 - left[k]]]) if (s) for (let l = from[k]; l < from[k + 1]; l++) { const o = 3 * node[l], v = s * w[l]; (a += v * U[o]), (b += v * U[o + 1]), (c += v * U[o + 2]); }
        (a *= fade[k]), (b *= fade[k]), (c *= fade[k] * side[k]);
        for (const i of C3) D[3 * k + i] = M[r + 3 * i] * a + M[r + 3 * i + 1] * b + M[r + 3 * i + 2] * c;
      }
      return D;
    });
  }

  amounts(dt) { // what presses now: [{ f: its field, deep: mm on the left, on the right }]
    const { of: b, set } = this, e = b.old ? b.ease ?? 1 : 1, keep = Math.exp(-dt / EASE);
    if (!set.depth) return [];
    if (this.free) {
      const now = [[b.worn, e], ...(b.old ? [[b.old, 1 - e]] : [])], of = LOAD_OF(this.man);
      for (const [w] of now) { const held = w.bra?.held ?? [0, 0]; w.load = held.map((v, s) => v + keep * ((w.load?.[s] ?? v) - v)); }
      return [{ f: this.drawn(), deep: [0, 1].map(s => (set.painting ? set.depth : Math.min((set.depth * now.reduce((t, [w, e]) => t + e * w.load[s], 0)) / of, MOST))) }];
    }
    const list = [[b.worn, e], ...(b.old ? [[b.old, 1 - e]] : [])].map(([worn, w]) => ({ worn, w, f: this.field(worn) })).filter(l => l.f);
    for (const l of list) (l.worn.load = l.worn.bra.held.map((v, s) => v + keep * ((l.worn.load?.[s] ?? v) - v))), (l.deep = l.worn.load.map(v => l.w * Math.min((set.depth * v) / (LOAD * this.man.bra.weight), MOST)));
    return list;
  }
}

const LOAD_OF = man => (man.bra.worn.lift / 100) * man.bra.weight; // N: the usual bra, standing

// How much of the press shows on a vertex, 0..1: range, how far it goes with the breasts, x what is painted on it, or x usual, which thins
// out to the end of the tissue. paint: 0: nothing, else 1 + 65534 x the share
const masked = ({ ids, range, usual }, paint) => Float32Array.from(ids, (o, e) => range[e] * (paint?.[o] ? (paint[o] - 1) / 65534 : usual[e]));

function around(P, cells, key, x) { // the points of the skin around a place and their weights, right for anything linear; none past its end
  const m = [0, 0, 0], M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], l = [], near = [-R, 0, R];
  let s = 0, u = 0;
  for (const a of near) for (const b of near) for (const c of near) for (const p of cells.get(key(x[0] + a, x[1] + b, x[2] + c)) ?? []) { const d = (P[3 * p] - x[0]) ** 2 + (P[3 * p + 1] - x[1]) ** 2 + (P[3 * p + 2] - x[2]) ** 2; if (d < R * R) { const w = (1 - d / (R * R)) ** 2; l.push([p, w]), (s += w); } }
  for (const [p, w] of l) { const d = C3.map(c => (P[3 * p + c] - x[c]) / R); C3.forEach(i => ((m[i] += (w / s) * d[i]), C3.forEach(j => (M[i][j] += (w / s) * d[i] * d[j])))); }
  C3.forEach(i => (M[i][i] += 0.02));
  const g = solve3(M, m); // moving least squares, held where the points lie in a plane
  for (const e of l) (e[1] = (e[1] / s) * Math.max(1 - C3.reduce((q, c) => q + (g[c] * (P[3 * e[0] + c] - x[c])) / R, 0), 0)), (u += e[1]);
  return l.map(([p, w]) => [p, w / u]);
}
function solve3(M, b) {
  const det = m => m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]), d = det(M);
  return C3.map(c => det(M.map((r, i) => r.map((v, j) => (j === c ? b[i] : v)))) / d);
}
