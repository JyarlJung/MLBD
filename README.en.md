# MLBD: ML Breast Dynamics

A small neural model of breast soft tissue for real-time characters, a baker that puts it on your own mesh, and a viewer that plays the result, in the browser.

[한국어](README.md) · English · [日本語](README.ja.md)

**[Open the Baker and the Viewer](https://jyarljung.github.io/MLBD/)** (runs in the browser, nothing to install)

https://github.com/user-attachments/assets/b58046bf-5c6c-4484-b267-bcf980a3738f

(The video shows v0.1.)

The model (MLBD v0.3) is computed in a reduced space of 64 basis vectors (32 per breast) and was trained on FEM simulations. A bake takes seconds and needs no training: only the mesh, three bones and a placement.

A model for small breasts will be added in a later release.

## Use it

Open the [page](https://jyarljung.github.io/MLBD/), or serve this folder yourself (`python -m http.server`) and open it in a browser. The first page leads to the baker or the viewer.

### Baker

The panel goes through five pages.

1. **Mesh.** The default mesh, a torso (subdivided or low poly), or your own skinned `.glb` / `.vrm`. Its bones are drawn over it. It has to stand upright in its rest pose; an A pose or a T pose both work. Draco and meshopt files are not supported.
2. **Chest bones.** The chest bone and both clavicles. They are found by name; check them. Only the meshes with weight on these bones get shape keys; open the list to choose them yourself. The red dots are the model's tissue, the green surface is the rib cage behind it, orange where it comes out of the mesh; the sliders place them on your mesh. There are flat views from the front and the side, and the placement can be saved to a file.
3. **Weights.** The model to bake onto the mesh. Another MLBD model of the same format (`.safetensors`) opens too. v0.1 files do not open.
4. **Bake.** Shows what moves (blue stays, red follows fully). Set how far past the breast the motion runs out: up, down and to the sides. Then it bakes and exports your character with the shape keys added: `.glb`, or `.vrm` if you opened a `.vrm`.
5. **Test.** Drag the torso to shake it. "Open in the Viewer" shows the baked result in a new tab.

### Viewer

It opens a `.glb` or `.vrm` from the baker, and can send a file without a bake there. No character is included: bring your own. Put them in the `characters/` folder to pick them from a list. Bake files from the baker of v0.2.x again with that of v0.3. To keep an old bake, open the `.safetensors` of v0.2 with the button; contact does not work then.

- **Motion.** Two test motions are included: `acceleration-test` moves the body up and down, `turn-test` turns it left and right. It also plays your own `.vrma` and `.glb` animations, at any speed up to real time, with a time bar to stop at any moment. Put them in the `animations/` folder to pick them from a list, or open one file with the button. With nothing to play the character stays in its rest pose. If an animation was made for another character, the bones are paired by their names and the poses carried over; a bone that was not recognized can be chosen on the page. It plays on the spot, without facial expressions.
- **Breast motion.** Change the strength of the bra (a lift of 0% takes it off) and tune the delay layer. With "Paint what moves less" paint where the bra holds the mesh, and set how much of the motion is left there. While you paint, the character stands in its rest pose and only the brush is shown. Save what you painted as a file.
- **Contact.** Drag a plate into the body, or press it with a hand that follows the pointer. The character's own arms press too, and can be turned off. You can set how stiff each of them is.
- **Shading.** By default the materials of the file (three.js defaults). A shader in the `shaders/` folder can replace them; [shaders/README.md](shaders/README.md) tells how to write one. The field of view can be changed, and the view can stay centered on the chest bone.

Files you open are not uploaded anywhere.

## How it works

Per breast the baker makes 32 shape keys (morph targets, blend shapes). With all keys at 0 the mesh is as it was, and that is the shape standing in the normal bra. The network sets their values in every step.

- **Dynamics.** Every 1/60 s a linear step `q1 = A q0 + B q-1 + S f` carries inertia and damping. A network with two hidden layers of 384 adds the nonlinear rest. So a network that outputs zero still leaves a moving, stable system. The sag of a pose comes from the same network.
- **Bra.** A force from outside: a lift, a hold against sagging and a press against flying up. It can be changed or taken off without retraining.
- **Contact.** Pressures are solved at every vertex of the model's skin (about 560 per breast), with a response table from FEM for the local dent. Nothing has to be retrained for a new collider.
- **Motion where painted.** Drawn on top, for the look only: where it is painted, the motion off the shape that stands still in the bra is scaled down, and over 70 mm around it returns to the full motion. Without a bra it does nothing, and an unpainted mesh moves as before.
- **Onto the mesh.** The network, the bra and the contact are solved on the CPU (WebAssembly), and the GPU moves the vertices of the mesh (WebGL2). Each vertex only holds the numbers and weights of three of the model's nodes, so more shape keys do not make the mesh cost more.
- **Input filter and delay layer.** Accelerations beyond what the model was trained on are compressed smoothly, and a frame that lags a little behind the chest softens the motion. The delay layer can be turned off.
- **Baker.** Each vertex goes through the placement into the model's space and takes the motion of the nearest place on the skin of the model's own torso. Skin weights are only used to let the motion run out toward the arms and the neck. The pitch of the placement only decides where the model lies, not the direction it swings in.

The right breast is the left one mirrored. Both are solved in one state, so they influence each other.

| File | Content |
|---|---|
| `baker/`, `viewer/`, `index.html`, `page/` | the baker, the viewer, the first page, their shared style. The baker and the viewer never call each other; only the baked file connects them |
| `baker/src/` | the bake, automatic fit, placement files, drawing the bones and the rib cage, flat views |
| `viewer/src/` | the lists of `animations/` and `characters/`, reading and retargeting animations, see-through clothes, changing shaders, the view, the plate, the arms as colliders, showing the delay layer, painting what moves less |
| `shaders/` | how to write a shader for the viewer |
| `runtime/actor.js` | opens a baked character and makes it follow its bones; the place to start a port to an engine |
| `runtime/breast.js` | the chest's pose in, vertices out |
| `runtime/nodes.js`, `linear.js`, `simd.js` | from the values of the shape keys to the moves of the model's nodes; matrix products |
| `runtime/contact.js`, `near.js` | contact: solving the pressures, finding the nearest triangle |
| `runtime/feedback.js` | the nodes' moves to the vertices and normals of the mesh (WebGL2) |
| `runtime/steady.js`, `cupview.js`, `shape.js` | less motion where it is painted, showing how much is painted, the cups of models whose bra shape can change (not the published ones) |
| `runtime/bra.js`, `runtime/touch.js` | the bra, the hand that follows the pointer |
| `runtime/filter.js`, `lag.js`, `motion.js`, `clavicle.js` | input filter, delay layer, a step's motion inputs, clavicle limit |
| `runtime/carrier.js`, `skin.js` | moving the motion from the model's skin to a mesh |
| `runtime/file.js`, `package.js`, `character.js` | writes and reads the nodes and shape keys of a `.glb` or `.vrm`, reads the model file and the character |

`weights/mlbd-v0.3.safetensors` is a standard safetensors file. It holds the network, the shape keys and the bra as tensors, and the settings as JSON in the metadata field `mlbd`. The data for contact is beside it, in the `.contact.json` and `.contact.bin` of the same name. Other safetensors models do not fit: the baker needs these tensors.

## Limits

- The model was trained on one body shape in one size (about 430 cm³ per breast). Placing it on a body of a very different shape or size scales the motion but not the physics.
- Contact covers the breasts only. Something pressed in very deep goes through.
- The breasts touching each other is not solved separately.
- The export holds the shape keys (`MLBD_L_…`, `MLBD_R_…`) and each vertex's nodes (`_MLBD_NODES`, `_MLBD_WEIGHTS`), not the motion. How much is painted is the fourth number of `_MLBD_NODES`. An engine still needs its own port of the runtime. The runtime here only reads the nodes; the keys are for other programs. A key at 1 moves its strongest point 10 mm; the runtime's coefficients times `unit` give the key values. `unit`, the placement and the three bones are in the file's top-level `extras.mlbd`.

## Training data

The network was trained on simulations driven by motion from [100STYLE](https://ianxmason.github.io/100style/) (Ian Mason, Sebastian Starke, Taku Komura, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)) and by synthetic motion made for this project. Of 100STYLE only chosen stretches were used, retargeted to the skeleton of a body modeled for this project, some of them played faster or slower.

The original motion, the retargeted clips and the simulated trajectories are not part of this repository. The breast's shape is that of a body modeled for this project.

The FEM solver and the training code are not part of this release.

## License

| Part | License |
|---|---|
| The code, the model in `weights/`, the torsos in `models/` | [Apache License 2.0](LICENSE) |
| `vendor/three/` | MIT, [three.js authors](vendor/three/LICENSE) |

Commercial use is fine. A baked file holds the model's shape keys, and that part of it is under the same license. When you distribute a baked file or files of this repository, include [LICENSE](LICENSE) and [NOTICE](NOTICE). The rights to your own mesh stay as they are.

The weights of v0.2.x remain under CC BY-NC 4.0, as they were released.

## Related work and references

- D. Holden, B. C. Duong, S. Datta, D. Nowrouzezahrai. *Subspace Neural Physics: Fast Data-Driven Interactive Simulation.* SCA 2019. The linear step plus a network correction in a reduced space follows this work.
- M. Zheng, Y. Zhou, D. Ceylan, J. Barbič. *A Deep Emulator for Secondary Motion of 3D Characters.* CVPR 2021.
- I. Santesteban, E. Garces, M. A. Otaduy, D. Casas. *SoftSMPL: Data-driven Modeling of Nonlinear Soft-tissue Dynamics for Parametric Humans.* Eurographics 2020.
- TITS (Temporally Informed Tissue Simulation) by [@Ubaste_the_cat](https://x.com/Ubaste_the_cat), shown publicly in December 2026 before this release, addresses the same problem. MLBD was developed independently.
- I. Mason, S. Starke, T. Komura. *Real-Time Style Modelling of Human Locomotion via Feature-Wise Transformations and Local Motion Phases.* Proc. ACM Comput. Graph. Interact. Tech. 5(1), 2022. The paper of the 100STYLE dataset.
- 김락희. [*김락희의 인체 드로잉*](https://product.kyobobook.co.kr/detail/S000000562181) (a book on drawing the human figure, in Korean). 성안당, 2019. ISBN 978-89-315-8850-7.
