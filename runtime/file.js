// What the baker and everything after it share: the character's own .glb / .vrm with the model's nodes in it. The baker writes it
// (addNodes), the runtime reads it (takeNodes). Everything else that is in the file stays as it is.
//
//   _MLBD_NODES, _MLBD_WEIGHTS   per vertex: the nodes (nodes.js) it is a mix of, 3 numbers, and how much of the cups' press shows on it, if
//                                that is painted (cuppress.js), else 0; how much of each, and how far it goes
//                                with the breasts, 0..1. All the runtime needs
//   MLBD_L_*, MLBD_R_*           shape keys, one per shape of a breast, in every mesh's own space: for other programs, and may be left out
//   extras.mlbd                  { format, model, license, check: the model's first q_off, unit: a shape's coefficient x unit = its key's value,
//                                bones { chest, left, right }: names, A, b, turn { A, b }: where the model sits (carrier.js), blend }
const GLB = 0x46546c67, JSON_CHUNK = 0x4e4f534a, BIN_CHUNK = 0x004e4942, PREFIX = "MLBD_", NODES = "_MLBD_NODES", WEIGHTS = "_MLBD_WEIGHTS";
export const FORMAT = "mlbd-character 1";

export function addNodes(buffer, parts, keys, about) {
  // parts: [{ mesh, primitive (numbers in the file), idx, ids, w (4 each), share (per vertex), L, R: { idx, delta (key, vertex, xyz in the mesh's space) } }];
  // keys: names, the same for both sides, or null: no shape keys
  const { json, bin } = readGlb(buffer), blobs = [bin], views = (json.bufferViews ??= []), accessors = json.accessors;
  let size = bin.byteLength;
  const add = x => { // -> the number of its bufferView
    const gap = -size & 3;
    if (gap) blobs.push(new Uint8Array(gap)), (size += gap);
    views.push({ buffer: 0, byteOffset: size, byteLength: x.byteLength }), blobs.push(x), (size += x.byteLength);
    return views.length - 1;
  };
  const accessor = (count, more) => accessors.push({ componentType: 5126, count, type: "VEC3", ...more }) - 1, still = new Map();
  const zeros = count => still.get(count) ?? (still.set(count, accessor(count, { min: [0, 0, 0], max: [0, 0, 0] })), still.get(count)); // an accessor without data is all 0
  const names = ["L", "R"].flatMap(side => (keys ?? []).map(k => `${PREFIX}${side}_${k}`));

  for (const number of new Set(parts.map(p => p.mesh))) {
    const mesh = json.meshes[number], of = parts.filter(p => p.mesh === number), had = mesh.primitives[0].targets?.length ?? 0;
    const old = mesh.extras?.targetNames ?? mesh.primitives[0].extras?.targetNames ?? [], all = Array.from({ length: had }, (_, i) => old[i] ?? `key_${i}`);
    if (all.some(n => n.startsWith(PREFIX))) throw new Error("this file already has MLBD shape keys");
    if (mesh.primitives.some(p => NODES in p.attributes)) throw new Error("this file already has MLBD nodes");
    const done = new Map(), mixes = new Map(); // POSITION accessor -> its new attributes and targets: primitives that share vertices share these too
    for (const primitive of mesh.primitives) {
      const at = primitive.attributes.POSITION, { count } = accessors[at];
      if (!mixes.has(at)) mixes.set(at, mix(of.filter(p => mesh.primitives[p.primitive].attributes.POSITION === at), count));
      Object.assign(primitive.attributes, mixes.get(at));
      if (!keys) continue;
      if (!done.has(at)) done.set(at, targets(of.filter(p => mesh.primitives[p.primitive].attributes.POSITION === at), count));
      const normal = primitive.targets?.[0]?.NORMAL !== undefined; // the others have one, so these need one
      primitive.targets = [...(primitive.targets ?? []), ...done.get(at).map(POSITION => (normal ? { POSITION, NORMAL: zeros(count) } : { POSITION }))];
      if (primitive.extras?.targetNames) primitive.extras.targetNames = [...all, ...names];
    }
    if (keys) (mesh.extras = { ...mesh.extras, targetNames: [...all, ...names] }), mesh.weights && mesh.weights.push(...names.map(() => 0));
  }
  json.extras = { ...json.extras, mlbd: about };
  json.buffers[0].byteLength = size;
  return new Blob(writeGlb(json, blobs, size));

  function mix(of, count) {
    const ids = new Uint16Array(4 * count), w = new Float32Array(4 * count);
    for (const p of of) p.idx.forEach((v, e) => { if (w[4 * v + 3] < p.share[v]) for (let k = 0; k < 4; k++) (ids[4 * v + k] = k < 3 ? p.ids[4 * e + k] : 0), (w[4 * v + k] = k < 3 ? p.w[4 * e + k] : p.share[v]); });
    if (!w.some(x => x)) return {};
    return Object.fromEntries([[NODES, 5123, ids], [WEIGHTS, 5126, w]].map(([k, componentType, x]) => [k, accessors.push({ bufferView: add(new Uint8Array(x.buffer)), componentType, count, type: "VEC4" }) - 1]));
  }

  function targets(of, count) {
    const best = new Map(); // vertex -> the part that moves it most
    for (const p of of) for (const side of ["L", "R"]) for (const v of p[side].idx) if (!best.has(v) || best.get(v).share[v] < p.share[v]) best.set(v, p);
    return ["L", "R"].flatMap(side => {
      const place = new Map(of.map(p => [p, new Map(Array.from(p[side].idx, (v, i) => [v, i]))]));
      const idx = Uint32Array.from([...best.keys()].filter(v => place.get(best.get(v)).has(v))).sort(), n = idx.length;
      if (!n) return keys.map(() => zeros(count));
      const values = new Float32Array(3 * n * keys.length);
      idx.forEach((v, i) => {
        const p = best.get(v), { idx: own, delta } = p[side], from = place.get(p).get(v);
        for (let k = 0; k < keys.length; k++) for (let c = 0; c < 3; c++) values[3 * (k * n + i) + c] = delta[3 * (k * own.length + from) + c];
      });
      const indices = add(new Uint8Array(idx.buffer)), data = add(new Uint8Array(values.buffer));
      return keys.map((_, k) => {
        const min = [0, 0, 0], max = [0, 0, 0];
        for (let i = 0; i < 3 * n; i++) { const x = values[3 * n * k + i]; (min[i % 3] = Math.min(min[i % 3], x)), (max[i % 3] = Math.max(max[i % 3], x)); }
        return accessor(count, { min, max, sparse: { count: n, indices: { bufferView: indices, componentType: 5125 }, values: { bufferView: data, byteOffset: 12 * n * k } } });
      });
    });
  }
}

function readGlb(buffer) {
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== GLB) throw new Error("only binary glTF files can be exported");
  let json, bin = new Uint8Array();
  for (let at = 12; at < buffer.byteLength; ) {
    const length = view.getUint32(at, true), type = view.getUint32(at + 4, true), data = new Uint8Array(buffer, at + 8, length);
    if (type === JSON_CHUNK) json = JSON.parse(new TextDecoder().decode(data));
    else if (type === BIN_CHUNK) bin = data;
    at += 8 + length;
  }
  return { json, bin: bin.subarray(0, json.buffers[0].byteLength) };
}

function writeGlb(json, blobs, size) {
  const text = new TextEncoder().encode(JSON.stringify(json)), head = new Uint8Array((text.length + 3) & ~3).fill(32), tail = new Uint8Array(-size & 3);
  head.set(text);
  const u32 = (...x) => Uint32Array.from(x);
  return [u32(GLB, 2, 28 + head.length + size + tail.length, head.length, JSON_CHUNK), head, u32(size + tail.length, BIN_CHUNK), ...blobs, tail];
}

// The other way: { buffer: the file without the shape keys, for a glTF loader (it would unfold each of them over every vertex), about:
// extras.mlbd or null, moved: "mesh primitive" -> its vertices the keys move, of a file that is older than the nodes }
export function takeNodes(buffer) {
  const { json, bin } = readGlb(buffer), about = json.extras?.mlbd ?? null, moved = new Map();
  if (!about) return { buffer, about, moved };
  for (const [m, mesh] of json.meshes.entries()) {
    const names = mesh.extras?.targetNames ?? [], ours = names => (_, i) => (names[i] ?? "").startsWith(PREFIX), others = names => (_, i) => !(names[i] ?? "").startsWith(PREFIX);
    for (const [p, primitive] of mesh.primitives.entries()) {
      const own = primitive.extras?.targetNames ?? names, keys = (primitive.targets ?? []).filter(ours(own));
      if (!keys.length) continue;
      if (!(NODES in primitive.attributes)) {
        const used = new Set(primitive.indices === undefined ? Array(json.accessors[primitive.attributes.POSITION].count).keys() : numbers(json, bin, primitive.indices));
        moved.set(`${m} ${p}`, [...new Set(keys.flatMap(t => touched(json, bin, t.POSITION)))].filter(v => used.has(v)));
      }
      (primitive.targets = primitive.targets.filter(others(own))).length || delete primitive.targets;
      if (primitive.extras?.targetNames) primitive.extras.targetNames = own.filter(others(own));
    }
    if (!names.some(ours(names))) continue;
    if (mesh.weights) mesh.weights = mesh.weights.filter(others(names));
    mesh.extras.targetNames = names.filter(others(names));
    if (!mesh.extras.targetNames.length) delete mesh.weights, delete mesh.extras.targetNames;
  }
  const parts = writeGlb(json, [bin], bin.byteLength), out = new Uint8Array(parts.reduce((s, x) => s + x.byteLength, 0));
  parts.reduce((at, x) => (out.set(new Uint8Array(x.buffer, x.byteOffset, x.byteLength), at), at + x.byteLength), 0);
  return { buffer: out.buffer, about, moved };
}
// The file with other numbers for how much of the cups' press shows, everything else as it is. parts: [{ mesh, primitive (numbers in the file), idx: its vertices that move, paint: a number per vertex }]
export function painted(buffer, parts) {
  const out = buffer.slice(0), { json, bin } = readGlb(out);
  for (const { mesh, primitive = 0, idx, paint } of parts) {
    const a = json.accessors[json.meshes[mesh].primitives[primitive].attributes[NODES]], { byteOffset = 0, byteStride = 8 } = json.bufferViews[a.bufferView];
    if (a.componentType !== 5123) throw new Error("the nodes are not as the baker wrote them");
    const to = new DataView(out, bin.byteOffset + byteOffset + (a.byteOffset ?? 0));
    for (const v of idx) to.setUint16(byteStride * v + 6, paint[v], true);
  }
  return out;
}
// A mesh's nodes as the loader has them, or null -> { idx: the vertices of its triangles that move, ids, w (4 each), share, paint (per vertex) }
export function nodesOf({ attributes: { [NODES.toLowerCase()]: N, [WEIGHTS.toLowerCase()]: W, position } }, triangles) {
  if (!N || !W) return null;
  const share = new Float32Array(position.count), paint = new Uint16Array(position.count);
  for (const v of triangles) (share[v] = W.getW(v)), (paint[v] = N.getW(v));
  const idx = Int32Array.from(share.keys()).filter(v => share[v] > 0), ids = new Uint16Array(4 * idx.length), w = new Float32Array(4 * idx.length);
  idx.forEach((v, e) => { for (let k = 0; k < 3; k++) (ids[4 * e + k] = N.getComponent(v, k)), (w[4 * e + k] = W.getComponent(v, k)); });
  return { idx, ids, w, share, paint };
}

const TYPES = { 5120: Int8Array, 5121: Uint8Array, 5122: Int16Array, 5123: Uint16Array, 5125: Uint32Array, 5126: Float32Array };
function read(json, bin, view, offset, type, count, width) { // tightly packed or not
  const { byteOffset = 0, byteStride } = json.bufferViews[view], T = TYPES[type], size = T.BYTES_PER_ELEMENT, step = byteStride ?? size * width, from = bin.byteOffset + byteOffset + offset, out = new T(count * width);
  if (step === size * width) return new Uint8Array(out.buffer).set(new Uint8Array(bin.buffer, from, out.byteLength)), out;
  for (let i = 0; i < count; i++) new Uint8Array(out.buffer, i * size * width, size * width).set(new Uint8Array(bin.buffer, from + i * step, size * width));
  return out;
}
function numbers(json, bin, k) { const { bufferView, byteOffset = 0, componentType, count } = json.accessors[k]; return read(json, bin, bufferView, byteOffset, componentType, count, 1); }
function touched(json, bin, k) { // the vertices of a target: only the listed ones where it is sparse
  const { bufferView, count, sparse: s } = json.accessors[k];
  return bufferView !== undefined ? Array.from({ length: count }, (_, i) => i) : s ? Array.from(read(json, bin, s.indices.bufferView, s.indices.byteOffset ?? 0, s.indices.componentType, s.count, 1)) : [];
}
