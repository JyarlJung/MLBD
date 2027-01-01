// What the user hangs on a character (garments/README.md): garments/<name>/garment.js, each putting itself on the bodies it was made for.
import { list } from "./sets.js";

const ROOT = new URL("../../garments/", import.meta.url);
let found = null; // the modules, looked for once

const modules = async () => Promise.all((await list(ROOT)).filter(f => f.folder).map(async f => (await list(f.url)).find(g => g.name === "garment.js")?.url.href)).then(l => l.filter(Boolean));

export class Garments {
  constructor(list = []) { this.list = list; }

  static async put(o) { // o: { root, parser, renderer }. One that fails is left out
    const made = await Promise.all((await (found ??= modules())).map(async url => { try { return await (await import(url)).create(o); } catch (e) { return console.error(url, e), null; } }));
    return new Garments(made.filter(Boolean));
  }

  pose() { for (const g of this.list) g.pose?.(); } // the clip has moved the bones
  update() { for (const g of this.list) g.update?.(); } // and the breasts are in place
  shaded() { for (const g of this.list) g.shaded?.(); } // a shader was put on the character, or taken off
  dispose() { for (const g of this.list) g.dispose?.(); this.list = []; }
}
