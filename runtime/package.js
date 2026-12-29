// A model: a .safetensors file whose metadata "mlbd" holds the model's settings as JSON.
// NAME_scale holds one factor per leading row of an int16 tensor NAME.
import { cupNodes } from "./shape.js";

const TYPES = { F64: Float64Array, F32: Float32Array, I32: Int32Array, I16: Int16Array, U8: Uint8Array };

export function readPackage(buffer) {
  const start = buffer.byteLength > 8 ? 8 + Number(new DataView(buffer).getBigUint64(0, true)) : Infinity;
  if (start > buffer.byteLength) throw new Error("not a .safetensors file");
  const { __metadata__: meta, ...tensors } = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, start - 8)));
  if (!meta?.mlbd) throw new Error("this .safetensors file is not an MLBD model");
  const man = JSON.parse(meta.mlbd), a = {};
  if (man.format !== 3 || !tensors.cup_node) throw new Error(`${man.name ?? "this model"} is made for another version of the baker`);
  for (const [name, { dtype, shape, data_offsets: [from] }] of Object.entries(tensors)) a[name] = new TYPES[dtype](buffer, start + from, shape.reduce((n, c) => n * c, 1));
  return { man, a, cup: cupNodes(man, a), shape: name => tensors[name].shape };
}
