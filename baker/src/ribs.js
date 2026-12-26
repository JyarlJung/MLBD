// The model's chest wall in the placement step: seen through the character, and in another colour where it comes out of the mesh.
import { BufferAttribute, BufferGeometry, GreaterDepth, Group, Mesh, MeshStandardMaterial } from "three";

const SKIN = 0.0015; // m: beside the breasts the wall is the skin itself; it counts as outside only from here on

export class Ribs extends Group {
  constructor() {
    super();
    const look = { roughness: 0.8, metalness: 0 };
    this.inside = new Mesh(new BufferGeometry(), new MeshStandardMaterial({ ...look, color: 0x1fa8a0, transparent: true, opacity: 0.6, depthFunc: GreaterDepth, depthWrite: false }));
    this.outside = new Mesh(new BufferGeometry(), new MeshStandardMaterial({ ...look, color: 0xf08a24 }));
    (this.inside.renderOrder = 1), (this.matrixAutoUpdate = false), (this.visible = false), this.add(this.inside, this.outside);
    for (const m of this.children) m.frustumCulled = false;
  }

  set({ a: { wall_X: X, wall_T: T } }) { // of a model; false: it has none
    if ((this.known = !!X)) {
      const g = new BufferGeometry().setAttribute("position", new BufferAttribute(Float32Array.from(X), 3)).setIndex(new BufferAttribute(Uint32Array.from(T), 1));
      g.computeVertexNormals();
      const n = g.attributes.normal, deep = g.clone(), p = deep.attributes.position;
      for (let i = 0; i < 3 * p.count; i++) p.array[i] -= SKIN * n.array[i];
      this.inside.geometry.dispose(), this.outside.geometry.dispose();
      (this.inside.geometry = g), (this.outside.geometry = deep);
    }
    return this.known;
  }
}
