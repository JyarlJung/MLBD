// The breast's frame on the GPU: buffers, pipelines and the order of the stages (shaders.js).
//   per fixed step   the bra's force -> linear step -> contact -> network -> state
//   per frame        shown state -> local dent -> vertices and normals in bind space -> back to the page
import { check } from "./check.js";
import { Step, braPoints, inverse, points, vertices } from "./model.js";
import { MAX, Near, STRIDE } from "./near.js";
import { AT, SLOT, sizes, wgsl } from "./shaders.js";

const SLOTS = 8; // of the step buffer: steps in one submission, the drawing's own one after them

export async function openDevice() {
  const ad = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
  if (!ad) throw new Error("WebGPU가 없습니다");
  const time = ad.features.has("timestamp-query"), dev = await ad.requestDevice({
    requiredFeatures: time ? ["timestamp-query"] : [],
    requiredLimits: { maxStorageBuffersPerShaderStage: Math.min(ad.limits.maxStorageBuffersPerShaderStage, 10), maxComputeWorkgroupStorageSize: Math.min(ad.limits.maxComputeWorkgroupStorageSize, 32768) },
  });
  const errors = [];
  dev.addEventListener("uncapturederror", e => (errors.push(e.error.message), console.error(e.error.message)));
  return { dev, errors, time, info: { vendor: ad.info.vendor, architecture: ad.info.architecture, description: ad.info.description } };
}

// entry point -> bindings it uses
const STAGES = {
  bra1: [1, 2, 3, 23, 26], bra2: [23, 26], lin: [1, 2, 3, 26], net1: [1, 2, 3, 13], net2: [1, 13, 24], net3: [1, 13, 24], fin: [1, 3, 13], show: [1, 2, 3],
  contact: [0, 3, 4, 5, 6, 7, 9], gram: [1, 9, 12], solve: [1, 3, 12], push: [0, 3, 4, 5, 6, 7, 8], amps: [5, 8, 22], skin: [0, 3, 7, 8, 14, 19, 20, 21, 22], normal: [0, 14, 16, 17, 18],
};
const SWAP = { net2: 1 }; // the middle layer writes the second buffer of the activations

// The GPU's answer is not to be used. stage: where it goes wrong, gpu: whose it is
const wrong = (stage, { vendor, architecture, description }) => { const gpu = [vendor, architecture, description].filter(Boolean).join(" ") || "?"; return Object.assign(new Error(`wrong numbers from the GPU (${gpu}): ${stage}`), { kind: "gpu", stage, gpu }); };

export class GpuBreast {
  // data: { net, run, keys, skin, rest, bones, meshes: points() -> vertices()' meshes }
  static async create(gpu, data, options = {}) {
    const b = new GpuBreast(gpu, data, options);
    await b.compile();
    const bad = await check(b);
    if (bad) { b.destroy(); throw wrong(bad.stage, gpu.info); }
    return b;
  }

  constructor({ dev, info }, data, { keys: K = 128, push = 0.003, low = 400 } = {}) {
    const D = GPUBufferUsage, S = D.STORAGE | D.COPY_DST | D.COPY_SRC;
    Object.assign(this, { dev, info, balls: 0, push, low, keys: K, spare: [] });
    const mk = (d, usage = S) => { const n = typeof d === "number" ? d : d.byteLength, b = dev.createBuffer({ size: Math.max(16, Math.ceil(n / 4) * 4), usage }); if (n && typeof d !== "number") dev.queue.writeBuffer(b, 0, d); return b; };
    this.mk = mk;
    const step = (this.step = new Step(data.net, data.run)), bra = braPoints(data.run), p = (this.p = points(data.run, data.skin, data.keys, data.rest, K)), m = (this.m = vertices(data.run, data.keys, data.meshes(p), K)), { n } = m;
    const { NQ, HALF, GRAM, QSIZE } = (this.size = sizes(step.NQ));
    this.src = wgsl(step.L, { cols: p.cols, both: p.both, lk: K, bra, inAt: p.inAt, N: p.N, np: p.np });
    const act = 4 * this.src.act.size;
    this.buf = {
      0: mk(112, D.UNIFORM | D.COPY_DST), 1: mk(step.C), 2: mk(4 * SLOT * SLOTS), 3: mk(4 * QSIZE), 4: mk(p.S), 5: mk(p.data), 6: mk(48 * data.bones.points), 7: mk(4 * STRIDE * MAX), 8: mk(4 * p.N), 9: mk(4 * 2 * (HALF + 1) * p.cols), 12: mk(4 * NQ * (NQ + 1)), 13: mk(act), 24: mk(act),
      14: mk(16 * n), 16: mk(16 * n), 17: mk(m.adj), 18: mk(m.nrm), 19: mk(48 * data.bones.vertices), 20: mk(m.V), 21: mk(m.data), 22: mk(8 * K), 23: mk(bra.data), 26: mk(4 * (2 * bra.w + NQ * bra.runs)), 30: mk(4),
    };
    const of = k => Math.ceil(k / 64), [d1, d2, d3] = step.L.nets, P = of(p.N);
    this.count = { bra1: of(bra.n), bra2: of((NQ / 4) * bra.runs), net1: of(d1.r), net2: of(d2.r), net3: of(d3.r), contact: P, push: P, amps: of(2 * K), gram: of(GRAM), skin: of(n), normal: of(n) };
    (this.near = new Near(p, data.bones.standing)), (this.levels = [-1, -1]), (this.normal = data.run.man.normal);
    for (const at of [0, 1]) this.wear(at, { level: -1 });
  }

  async compile() {
    const { dev, buf } = this, module = dev.createShaderModule({ code: this.src.code }), info = await module.getCompilationInfo(), bad = info.messages.filter(m => m.type === "error");
    if (bad.length) throw new Error(bad.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join("\n"));
    this.pipe = {}, this.group = {};
    await Promise.all(Object.entries(STAGES).map(async ([k, own]) => {
      const use = [...own, 30]; // shaders.js linked()
      this.pipe[k] = await dev.createComputePipelineAsync({ label: k, layout: "auto", compute: { module, entryPoint: k } });
      this.group[k] = dev.createBindGroup({ layout: this.pipe[k].getBindGroupLayout(0), entries: use.map(b => ({ binding: b, resource: { buffer: buf[SWAP[k] && (b === 13 || b === 24) ? 37 - b : b] } })) });
    }));
  }

  // A bra ({ level (-1: none), lift, hold, press }) into one of the two places; a step mixes them
  wear(place, worn) {
    const { level } = worn, { step: { L: { at }, NQ }, dev, buf } = this, put = (o, d) => dev.queue.writeBuffer(buf[1], 4 * o, d);
    put(at.held + 3 * NQ * NQ * place, this.step.held(level)), put(at.bra + 4 * place, this.step.scalars(worn)), (this.levels[place] = level);
    const on = level < 0 ? -1 : this.normal; // the contact knows the normal bra's hold at every strength, whatever is worn
    if (on !== this.known) put(at.Sc, this.step.contactStep((this.known = on)));
  }

  // The bones' matrices, 12 numbers each (rows of 3x4): P bind -> cup frame for the points, W bind -> world for the vertices
  setBones(P, W, cup = null) { // cup: THREE's 16 numbers, world -> cup frame
    if (cup) this.cup = cup;
    this.dev.queue.writeBuffer(this.buf[6], 0, P), this.dev.queue.writeBuffer(this.buf[19], 0, W), this.near.pose(P); }

  stepList(bra = true) { return [...(bra ? ["bra1", "bra2"] : []), "lin", ...(this.balls ? ["contact", "gram", "solve"] : []), "net1", "net2", "net3", "fin"]; }
  drawList() { return ["show", ...(this.balls ? ["push", "amps"] : []), "skin", "normal"]; }
  run(pass, list) { for (const k of list) { pass.setPipeline(this.pipe[k]), pass.setBindGroup(0, this.group[k]), pass.dispatchWorkgroups(this.count[k] ?? 1); } }

  // The steps of one frame from the state q, qm and, with draw, the vertices of the pose alpha of the way between the last two.
  // B, n: colliders (cup frame, STRIDE floats each), any number, the first `arms` the character's arms; the GPU gets those
  // near a breast. -> { q, qm, x, n: vertices and normals in bind space (4 floats each), f: N on each point }
  // tap: also what the network of the last step took and gave: w the linear step, h1, h2 its layers, dq its answer
  async frame({ q, qm, slots, alpha, draw, tap = false }, B, n, arms) {
    const { dev, buf, size: { NQ, CUR } } = this, got = this.near.pick(B, n, arms), end = new Float32Array(SLOT);
    (this.balls = got.n), (end[AT.alpha] = alpha);
    dev.queue.writeBuffer(buf[0], 0, this.uniforms(got.n)), dev.queue.writeBuffer(buf[3], 0, Float32Array.from([...q, ...qm]));
    if (got.n) dev.queue.writeBuffer(buf[7], 0, got.data);
    const back = [[3, (tap ? 12 : 8) * NQ], ...(tap ? [[13, buf[13].size], [24, buf[24].size]] : []), ...(draw ? [[14, buf[14].size], [16, buf[16].size], ...(got.n ? [[8, buf[8].size]] : [])] : [])];
    const to = this.spare.pop() ?? dev.createBuffer({ size: 12 * NQ + [13, 24, 14, 16, 8].reduce((s, k) => s + buf[k].size, 0), usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    for (let i = 0; ; i += SLOTS - 1) {
      const part = slots.slice(i, i + SLOTS - 1), last = i + SLOTS - 1 >= slots.length, T = new Float32Array(SLOT * (part.length + 1));
      part.forEach((s, k) => T.set(s, SLOT * k)), T.set(end, SLOT * part.length);
      dev.queue.writeBuffer(buf[2], 0, T), dev.queue.writeBuffer(buf[3], 4 * CUR, new Float32Array(1));
      const en = dev.createCommandEncoder(), pass = en.beginComputePass();
      for (const s of part) {
        const bra = [0, 1].some(b => s[AT.worn + b] && this.levels[b] >= 0);
        this.run(pass, this.stepList(bra || this.pushed)), (this.pushed = bra); // once more after the last bra: its force goes to zero
      }
      if (last && draw) this.run(pass, this.drawList());
      pass.end();
      if (last) back.reduce((o, [b, size]) => (en.copyBufferToBuffer(buf[b], 0, to, o, size), o + size), 0);
      dev.queue.submit([en.finish()]);
      if (last) break;
    }
    const size = back.reduce((s, e) => s + e[1], 0);
    await to.mapAsync(GPUMapMode.READ, 0, size);
    const D = new Float32Array(to.getMappedRange(0, size).slice(0));
    to.unmap(), this.spare.push(to);
    if (this.lost(D)) throw wrong("state", this.info);
    let o = back[0][1] / 4;
    const { d2, d3 } = this.src.act, [A, I] = tap ? back.splice(1, 2).map(([, s]) => D.subarray(o, (o += s / 4))) : [], [x, nn, f] = back.slice(1).map(([, s]) => D.subarray(o, (o += s / 4)));
    return { q: D.subarray(0, NQ), qm: D.subarray(NQ, 2 * NQ), x, n: nn, f: f ?? [], tap: tap ? { w: D.subarray(2 * NQ, 3 * NQ), h1: A.subarray(0, d2), h2: I.subarray(d2, d3), dq: A.subarray(d3, d3 + NQ) } : null };
  }

  lost(q) { // a state no motion leads to: a quarter of it at the ends of its range, or no number at all
    const { C, L: { at }, NQ } = this.step;
    let n = 0;
    for (let i = 0; i < NQ; i++) if (!(q[i] > C[at.lo + i] && q[i] < C[at.hi + i])) n++;
    return n > NQ / 4;
  }

  uniforms(balls) {
    const F = new Float32Array(28), e = this.cup, at = (r, c) => e[4 * c + r], R = [0, 1, 2];
    new Uint32Array(F.buffer).set([this.m.n, balls]), (F[2] = this.push), (F[3] = this.low);
    const B = inverse(R.flatMap(r => R.map(c => at(r, c))), 3);
    for (const r of R) F.set([at(r, 0), at(r, 1), at(r, 2), at(r, 3)], 4 + 4 * r), F.set(B.subarray(3 * r, 3 * r + 3), 16 + 4 * r);
    return F;
  }

  destroy() { [...Object.values(this.buf), ...this.spare].forEach(b => b.destroy()); }
}
