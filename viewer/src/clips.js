// Animations from a file: .vrma (VRM animation) or .glb with a humanoid's skeleton -> [{ name, clip, rig: { body } }], one rig per file
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { readHumanoid } from "./humanoid.js";

const problem = kind => Object.assign(new Error(kind), { kind });

export async function readClips(buffer, name) {
  const { scene, parser, animations } = await new GLTFLoader().parseAsync(buffer, "");
  if (!animations.length) throw problem("noClip");
  const rig = { body: await readHumanoid(scene, parser) }, title = name.replace(/\.\w+$/, "");
  scene.traverse(o => { if (o.isMesh) o.geometry.dispose(), [o.material].flat().forEach(m => (Object.values(m).forEach(t => t?.isTexture && t.dispose()), m.dispose())); });
  return animations.filter(c => c.duration > 0).map(clip => ({ name: animations.length > 1 ? `${title}: ${clip.name}` : title, clip, rig }));
}
