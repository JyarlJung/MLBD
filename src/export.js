// The character's own .glb / .vrm with the baked shape keys added to it. Everything that is in the file stays as it is.
const GLB = 0x46546c67, JSON_CHUNK = 0x4e4f534a, BIN_CHUNK = 0x004e4942, PREFIX = "MLBD_";

export function addShapeKeys(buffer, parts, keys, about) {
  // parts: [{ mesh, primitive (numbers in the file), share, L, R: { idx, delta (key, vertex, xyz in the mesh's space) } }]; keys: names, the same for both sides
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
  const names = ["L", "R"].flatMap(side => keys.map(k => `${PREFIX}${side}_${k}`));

  for (const number of new Set(parts.map(p => p.mesh))) {
    const mesh = json.meshes[number], of = parts.filter(p => p.mesh === number), had = mesh.primitives[0].targets?.length ?? 0;
    const old = mesh.extras?.targetNames ?? mesh.primitives[0].extras?.targetNames ?? [], all = Array.from({ length: had }, (_, i) => old[i] ?? `key_${i}`);
    if (all.some(n => n.startsWith(PREFIX))) throw new Error("this file already has MLBD shape keys");
    const done = new Map(); // POSITION accessor -> its new targets: primitives that share vertices share these too
    for (const primitive of mesh.primitives) {
      const at = primitive.attributes.POSITION, { count } = accessors[at];
      if (!done.has(at)) done.set(at, targets(of.filter(p => mesh.primitives[p.primitive].attributes.POSITION === at), count));
      const normal = primitive.targets?.[0]?.NORMAL !== undefined; // the others have one, so these need one
      primitive.targets = [...(primitive.targets ?? []), ...done.get(at).map(POSITION => (normal ? { POSITION, NORMAL: zeros(count) } : { POSITION }))];
      if (primitive.extras?.targetNames) primitive.extras.targetNames = [...all, ...names];
    }
    (mesh.extras = { ...mesh.extras, targetNames: [...all, ...names] }), mesh.weights && mesh.weights.push(...names.map(() => 0));
  }
  json.extras = { ...json.extras, mlbd: about };
  json.buffers[0].byteLength = size;
  return new Blob(writeGlb(json, blobs, size));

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
