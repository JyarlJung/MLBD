// weights/models.json: the models of this folder, the usual one first:
// { file: weights/FILE.safetensors, .contact.json, .contact.bin (contact.js), .press.bin (cuppress.js: a model with cups of any shape); name; check: the model's first q_off, as a baked file has them (file.js);
//   size: null or "small"; torso: { high, low }: its own body in models/; baked: the one the viewer opens };
//   trial: true: to look at, never chosen by itself }
const DIR = "../weights/";

export async function readModels() {
  const r = await fetch(`${DIR}models.json`);
  if (!r.ok) throw new Error(`${DIR}models.json ${r.status}`);
  return (await r.json()).map(m => ({ ...m, url: `${DIR}${m.file}.safetensors` }));
}

// The model a file was baked with, or null: not one of these
export const modelOf = (models, about) => models.find(m => m.check.every((v, i) => v === about?.check?.[i])) ?? null;
