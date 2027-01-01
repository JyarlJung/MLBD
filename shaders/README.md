# Shaders

The viewer shows a character with the materials of its file (three.js defaults). A shader here replaces them. Each one is a JavaScript module, `<name>.js` or `<name>/shader.js`; put it here, reload the viewer and pick it under Shading. Only add modules you trust: they run in the page.

```js
import { ShaderMaterial } from "three";

export const name = "My shader";

export function create({ meshes }) {
  const bright = { value: 1 }; // one setting for all materials
  for (const mesh of meshes) mesh.material = new ShaderMaterial({
    side: mesh.material.side, transparent: mesh.material.transparent, depthWrite: mesh.material.depthWrite,
    uniforms: { bright, map: { value: mesh.material.map } },
    vertexShader: `
      #include <skinning_pars_vertex>
      varying vec2 vUv; varying vec3 vNormal;
      void main() {
        vUv = uv;
        #include <beginnormal_vertex>
        #include <skinbase_vertex>
        #include <skinnormal_vertex>
        #include <begin_vertex>
        #include <skinning_vertex>
        vNormal = normalMatrix * objectNormal;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(transformed, 1.0);
      }`,
    fragmentShader: `
      uniform sampler2D map; uniform float bright; varying vec2 vUv; varying vec3 vNormal;
      void main() {
        vec4 base = texture2D(map, vUv);
        gl_FragColor = vec4(base.rgb * bright * (0.6 + 0.4 * abs(normalize(vNormal).z)), base.a);
        #include <colorspace_fragment>
      }`,
  });
  return {
    controls: [{ label: "Brightness", value: 1, range: [0, 2, 0.05], set: v => (bright.value = v) }],
    dispose() { for (const mesh of meshes) mesh.material.dispose(); },
  };
}
```

It expects a texture on every material; a real one also handles materials without a map and cut-out alpha.

## `create(context)`

Called once for a character, may be async. If it throws, the viewer shows the message and keeps the materials of the file.

| In `context` | |
|---|---|
| `meshes` | the character's meshes with the materials of the file |
| `root` | the character. What you add inside goes away with the shader |
| `parser` | the `GLTFLoader` parser: `parser.json`, `parser.getDependency("texture", i)`. Extra data of a material (`extras`) is in `material.userData` |
| `scene`, `camera`, `renderer` | three.js r170, WebGL. Give the renderer back as it was |
| `group` | an empty group in the scene for lights and other objects of the shader |

Everything it returns is optional:

| Returned | |
|---|---|
| `controls` | settings for the panel: `{ label, value, set(v) }` with `range: [min, max, step]` for a slider, with `options: [[value, text], …]` for a list, with `color: true` for a color (`"#rrggbb"`), or with none of them for a check box |
| `update(dt)` | before every frame, when the bones and the breasts are in place |
| `render()` | draws the frame instead of `renderer.render(scene, camera)`: shadow maps, extra passes |
| `dispose()` | frees what the shader made. The viewer puts the meshes' materials, `renderOrder`, `visible` and `frustumCulled` back by itself |

## Good to know

- The breasts move on the CPU side: `position` and `normal` of the geometry change every frame. A shader only needs the usual skinning.
- See-through materials (glTF `BLEND`) get a copy that writes depth first, so that the inside of a garment does not show over its front. `export const layers = false` turns that off for a shader that does it itself.
- `three` and `three/addons/…` can be imported by name; files beside the shader by a relative path.
