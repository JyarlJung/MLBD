// See-through materials (glTF's BLEND) do not write depth, so the layers of one garment, its back and its inside would show over its
// front. A copy that only writes depth, drawn right before each such mesh, keeps the nearest layer: what is behind the garment still
// shows through it, the garment itself does not. Parts that are more than half clear stay out of the copy. -> { on(), off() }
import { Mesh, MeshBasicMaterial, SkinnedMesh } from "three";

export function nearestLayers(root) {
  const clear = [], copies = [];
  root.traverse(o => { if (o.isMesh && [o.material].flat().every(m => m.transparent && !m.depthWrite)) clear.push(o); });
  clear.forEach((mesh, i) => {
    const depth = ({ map, opacity, side }) => new MeshBasicMaterial({ map, opacity, side, alphaTest: 0.5, transparent: true, colorWrite: false, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 4 });
    const material = Array.isArray(mesh.material) ? mesh.material.map(depth) : depth(mesh.material), copy = mesh.isSkinnedMesh ? new SkinnedMesh(mesh.geometry, material) : new Mesh(mesh.geometry, material);
    if (mesh.isSkinnedMesh) copy.bind(mesh.skeleton, mesh.bindMatrix);
    copy.position.copy(mesh.position), copy.quaternion.copy(mesh.quaternion), copy.scale.copy(mesh.scale);
    (copy.name = `${mesh.name} (depth)`), (copy.frustumCulled = mesh.frustumCulled = false);
    (copy.renderOrder = 2 * i + 1); // in the file's order, each mesh right after its copy
    if (mesh.morphTargetInfluences) copy.morphTargetInfluences = mesh.morphTargetInfluences;
    copies.push([mesh.parent, copy]);
  });
  const layers = { on: () => copies.forEach(([parent, copy], i) => { parent.add(copy), (clear[i].renderOrder = 2 * i + 2); }), off: () => copies.forEach(([, copy], i) => { copy.removeFromParent(), (clear[i].renderOrder = 0); }) };
  layers.on();
  return layers;
}
