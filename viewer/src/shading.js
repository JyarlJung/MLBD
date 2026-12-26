// The shaders of the user (shaders/README.md): one JavaScript module each, put on the character and taken off again. Without one the
// materials stay as they are in the file.
import { Group } from "three";
import { list } from "./sets.js";

const ROOT = new URL("../../shaders/", import.meta.url);

export async function readShaders() { // -> [{ name, url }]: shaders/<name>.js and shaders/<name>/shader.js
  const top = await list(ROOT);
  const inside = await Promise.all(top.filter(f => f.folder).map(async f => ({ name: f.name, url: (await list(f.url)).find(g => g.name === "shader.js")?.url.href })));
  return [...inside.filter(f => f.url), ...top.filter(f => !f.folder && /\.js$/i.test(f.name)).map(f => ({ name: f.name.slice(0, -3), url: f.url.href }))];
}

export class Shading {
  // layers: { on(), off() } the copies of layers.js. A shader that fails leaves everything as it was, and its error goes on
  static async start(url, { root, parser, scene, camera, renderer, layers }) {
    const { create, name, layers: keeps = true } = await import(url), s = new Shading(), meshes = [];
    if (typeof create !== "function") throw new Error("no create()");
    if (!keeps) layers.off();
    Object.assign(s, { name, scene, camera, renderer, root, layers, group: new Group(), before: new Set(), was: [] });
    root.traverse(o => { s.before.add(o); if (o.isMesh) s.was.push([o, o.material, o.renderOrder, o.visible, o.frustumCulled]), o.material.colorWrite !== false && meshes.push(o); });
    scene.add(s.group);
    try { s.look = (await create({ root, meshes, parser, scene, camera, renderer, group: s.group })) ?? {}; } catch (e) { s.stop(); throw e; }
    return s;
  }

  get controls() { return this.look.controls ?? []; }

  draw(dt) {
    this.look.update?.(dt);
    if (this.look.render) this.look.render(); else this.renderer.render(this.scene, this.camera);
  }

  stop() {
    try { this.look?.dispose?.(); } catch (e) { console.error(e); }
    const added = [];
    this.root.traverse(o => { if (!this.before.has(o)) added.push(o); });
    added.forEach(o => o.removeFromParent()), this.group.removeFromParent();
    for (const [o, material, renderOrder, visible, frustumCulled] of this.was) Object.assign(o, { material, renderOrder, visible, frustumCulled });
    this.layers.on();
  }
}
