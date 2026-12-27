// Does this device's GPU give the right answer? Some drivers return wrong numbers without any error, and then the breasts crumple as soon
// as something touches them. Once, when a character is opened: three steps from rest with a ball pressed into each breast, every stage
// against the same sums done here. -> null, or { stage: the first one that is off, off: by how much of its largest number }
import { STRIDE } from "./near.js";
import { AT, SLOT, sizes } from "./shaders.js";

const STEPS = 3, STIFF = 4e4, RADIUS = 0.04, DEEP = 0.012, TOE = 800; // Pa per m, m, m, Pa (law())
const FAR = 0.02; // of the largest number: rounding stays below 1e-3 of it, a wrong answer is off by far more
const range = (n, f) => Array.from({ length: n }, (_, i) => f(i)), dot3 = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

export async function check(g) { // g: a GpuBreast before its first frame
  const { step, p, m, dev, buf } = g, { C, L: { at, nets } } = step, { NQ, HALF, ROWS, GRAM, W0, X0, QSIZE, CUR } = sizes(step.NQ), K = p.data, V = m.data;
  const S = p.S.slice(), F = new Float32Array(S), I = new Int32Array(S), lk = g.keys;
  for (const { at: i } of p.list) F.set(p.rest.subarray(3 * i, 3 * i + 3), 24 * i), I.fill(0, 24 * i + 8, 24 * i + 12), F.set([1, 0, 0, 0], 24 * i + 12); // the points where they stand at rest, on one bone that does nothing
  const still = Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);

  // ---- the balls: at the point of each breast that stands furthest off the ribs, on its way in ----
  const balls = new Float32Array(2 * STRIDE);
  for (const s of [0, 1]) {
    let best = -Infinity, c = [0, 0, 0];
    for (const { s: of, at: i } of p.list) if (of === s && F[24 * i + 3] > 0) { const x = p.rest.subarray(3 * i, 3 * i + 3), room = dot3(F.subarray(24 * i + 4, 24 * i + 7), x) + F[24 * i + 7]; if (room > best) (best = room), (c = range(3, k => x[k] - (RADIUS - DEEP) * p.D[3 * i + k])); }
    balls.set([...c, RADIUS, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, STIFF, 0], STRIDE * s);
  }

  // ---- the sums ----
  const law = (d, k, c) => { const t = TOE / k, b = (c * k) / (2 * t); if (d >= t + b * t * t) { const s = k / (1 + c * k); return [(d - 0.5 * t) * s, s]; } const u = (2 * d) / (1 + Math.sqrt(1 + 4 * b * d)), s = (k * u) / t; return [0.5 * s * u, s / (1 + c * s)]; };
  const press = (i, X) => {
    const o = 24 * i, x = [...F.subarray(o, o + 3)], area = F[o + 3];
    if (!area) return [0, 0];
    for (const s of [0, 1]) if (I[o + 20 + s] >= 0) for (let r = 0; r < 3; r++) for (let k = 0, e = 4 * I[o + 20 + s] + r * HALF; k < HALF; k++) x[r] += X[s * HALF + k] * K[e + k];
    const most = Math.max(dot3(F.subarray(o + 4, o + 7), x) + F[o + 7], 0);
    let f = [0, 0];
    for (const s of [0, 1]) { const b = balls.subarray(STRIDE * s), d = Math.min(b[3] - Math.hypot(x[0] - b[0], x[1] - b[1], x[2] - b[2]), most), l = d > 0 ? law(d, STIFF, F[o + 22]) : f; if (l[0] > f[0]) f = l; }
    return f.map(v => v * area);
  };
  const off = C.subarray(at.off, at.off + NQ), times = (M, v) => { const n = v.length, o = new Float64Array(n); for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) o[i] += M[i * n + j] * v[j]; return o; };
  const inner = (a, b) => a.reduce((s, v, i) => s + v * b[i], 0), give = step.contactStep(g.known), Sc = give.subarray(0, NQ * NQ), Sci = give.subarray(NQ * NQ); // as wear() puts them on the GPU
  function advance(q, qm) { // one step -> what each stage leaves
    const a = times(step.A, q), b = times(step.B, qm), c = times(step.S, C.subarray(at.Q0, at.Q0 + NQ)), lin = a.map((v, i) => v + b[i] + c[i]), X = lin.map((v, i) => v + off[i]);
    const J = new Float64Array(2 * ROWS * p.cols), H = new Float64Array(NQ * (NQ + 1));
    for (const { at: i } of p.list) {
      const [f, slope] = press(i, X), y = Math.sqrt(slope), o = 24 * i;
      if (!(slope > 1e-12)) continue;
      for (const s of [0, 1]) if (I[o + 16 + s] >= 0) { const e = s * ROWS * p.cols + I[o + 16 + s], k0 = 4 * I[o + 18 + s]; for (let k = 0; k < HALF; k++) J[e + k * p.cols] = y * K[k0 + k]; J[e + HALF * p.cols] = f / y; }
    }
    const row = (s, i) => J.subarray((s * ROWS + i) * p.cols, (s * ROWS + i + 1) * p.cols), sum = (x, y, n) => { let s = 0; for (let k = 0; k < n; k++) s += x[k] * y[k]; return s; };
    for (const s of [0, 1]) for (let i = 0; i < HALF; i++) {
      for (let j = 0; j <= i; j++) { const e = (s * HALF + i) * NQ + s * HALF + j, v = sum(row(s, i), row(s, j), p.cols) + Sci[e]; (H[e] = v), (H[(s * HALF + j) * NQ + s * HALF + i] = v); }
      H[NQ * NQ + s * HALF + i] = sum(row(s, HALF), row(s, i), p.cols);
      if (!s) for (let j = 0; j < HALF; j++) { const v = sum(row(0, i), row(1, j), p.both) + Sci[i * NQ + HALF + j]; (H[i * NQ + HALF + j] = v), (H[(HALF + j) * NQ + i] = v); }
    }
    const x = new Float64Array(NQ), r = H.slice(NQ * NQ);
    let z = times(Sc, r), d = z, rz = inner(r, z);
    for (let it = 0; it < 4; it++) { const a = times(H.subarray(0, NQ * NQ), d), al = rz / Math.max(inner(d, a), 1e-30); for (let i = 0; i < NQ; i++) (x[i] += al * d[i]), (r[i] -= al * a[i]); z = times(Sc, r); const n = inner(r, z), b = n / Math.max(rz, 1e-30); (rz = n), (d = z.map((v, i) => v + b * d[i])); }
    const w = lin.map((v, i) => v + x[i]);
    let h = new Float64Array(nets[0].c);
    h.set(q), h.set(qm, NQ), h.set(w, 2 * NQ);
    nets.forEach((l, n) => { const o = new Float64Array(l.r); for (let i = 0; i < l.r; i++) { let v = C[l.b + i]; for (let j = 0; j < l.c; j++) v += C[l.W + i * l.w + j] * h[j]; o[i] = n < 2 && v < 0 ? Math.exp(v) - 1 : v; } h = o; });
    return { X, J, H, x, w, dq: h, q: w.map((v, i) => Math.min(Math.max(v + h[i], C[at.lo + i]), C[at.hi + i])) };
  }

  // ---- the same on the GPU ----
  const zero = k => dev.queue.writeBuffer(buf[k], 0, new Float32Array(buf[k].size / 4)), U = new Float32Array(28);
  async function run(steps, draw) { // -> the buffers after them
    const T = new Float32Array(SLOT * (steps + 1)), want = [[3, QSIZE], [9, 2 * ROWS * p.cols], [12, NQ * (NQ + 1)], [13, buf[13].size / 4], [8, p.N], [22, 2 * lk], [14, 4 * m.n]];
    for (let s = 0; s < steps; s++) T[SLOT * s + AT.worn] = 1;
    (T[SLOT * steps + AT.alpha] = 1), new Uint32Array(U.buffer).set([m.n, 2]);
    zero(3), zero(9), zero(12), zero(19), dev.queue.writeBuffer(buf[0], 0, U), dev.queue.writeBuffer(buf[2], 0, T), dev.queue.writeBuffer(buf[4], 0, S), dev.queue.writeBuffer(buf[6], 0, still), dev.queue.writeBuffer(buf[7], 0, balls);
    const size = want.reduce((s, [, n]) => s + 4 * n, 0), to = dev.createBuffer({ size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }), en = dev.createCommandEncoder(), pass = en.beginComputePass();
    for (let s = 0; s < steps; s++) g.run(pass, ["lin", "contact", "gram", "solve", "net1", "net2", "net3", "fin"]);
    if (draw) g.run(pass, ["show", "push", "amps", "skin"]);
    pass.end(), want.reduce((o, [b, n]) => (en.copyBufferToBuffer(buf[b], 0, to, o, 4 * n), o + 4 * n), 0), dev.queue.submit([en.finish()]);
    await to.mapAsync(GPUMapMode.READ);
    const D = new Float32Array(to.getMappedRange().slice(0));
    to.unmap(), to.destroy();
    let o = 0;
    return Object.fromEntries(want.map(([b, n]) => [b, D.subarray(o, (o += n))]));
  }

  const apart = (got, want) => { let d = 0, top = 1e-9; for (let i = 0; i < want.length; i++) { top = Math.max(top, Math.abs(want[i])); const e = Math.abs(got[i] - want[i]); if (!(e <= d)) d = Number.isFinite(e) ? e : Infinity; } return d / top; };
  let q = new Float64Array(NQ), qm = q, bad = null;
  g.checked = {}; // stage -> the largest difference; newton: how hard the balls pressed
  for (let n = 1; n <= STEPS && !bad; n++) {
    const want = advance(q, qm), last = n === STEPS, got = await run(n, last), list = [];
    if (!last) list.push(["lin", got[3].subarray(X0, X0 + NQ), want.X]); // drawing writes over it
    list.push(["contact", got[9], want.J], ["gram", got[12], want.H], ["solve", want.X.map((v, i) => got[3][W0 + i] - (v - off[i])), want.x], ["net", got[13].subarray(g.src.act.d3, g.src.act.d3 + NQ), want.dq], ["state", got[3], [...want.q, ...q]]);
    if (last) {
      const X = want.q.map((v, i) => v + off[i]), P = new Float64Array(p.N), A = new Float64Array(2 * lk), skin = [[], []];
      for (const { at: i } of p.list) P[i] = press(i, X)[0];
      for (let e = 0; e < 2 * lk; e++) for (let k = 0, o = 4 * p.inAt + e * p.np, s = (e < lk ? 0 : 1) * p.np; k < p.np; k++) A[e] += K[o + k] * P[s + k];
      const R = new Float32Array(m.V), N = new Int32Array(m.V);
      for (let v = 0; v < m.n; v += 7) for (let c = 0; c < 3; c++) { // how far each moves
        let d = 0;
        for (const s of [0, 1]) {
          const r = 4 * N[36 * v + 12 + s], k = 4 * N[36 * v + 14 + s];
          if (r >= 0) for (let i = 0; i < HALF; i++) d += X[s * HALF + i] * V[r + c * HALF + i];
          if (k >= 0) for (let i = 0; i < lk; i++) d += A[s * lk + i] * V[k + c * lk + i];
        }
        skin[0].push(got[14][4 * v + c] - R[36 * v + c]), skin[1].push(d);
      }
      (g.checked.newton = P.reduce((s, f) => s + f, 0)), list.push(["push", got[8], P], ["dent", got[22], A], ["skin", ...skin]);
    }
    for (const [stage, a, b] of list) { const d = apart(a, b); g.checked[stage] = Math.max(g.checked[stage] ?? 0, d); if (d > FAR && !bad) bad = { stage: `${stage} ${n}`, off: d }; }
    [q, qm] = [want.q, q];
  }
  dev.queue.writeBuffer(buf[4], 0, p.S);
  return bad;
}
