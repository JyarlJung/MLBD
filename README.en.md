# MLBD: ML Breast Dynamics

A small neural model of breast soft tissue for real-time characters, a baker that puts it on your own mesh, and a viewer that plays the result, in the browser.

[한국어](README.md) · English · [日本語](README.ja.md)

**[Open the Baker and the Viewer](https://jyarljung.github.io/MLBD/)** (runs in the browser, nothing to install)

https://github.com/user-attachments/assets/b58046bf-5c6c-4484-b267-bcf980a3738f

(The video shows v0.1.)

The model comes in two sizes. The large one (MLBD v0.2) is computed in a reduced space of 72 basis vectors (36 per breast), the small one (MLBD v0.2-s) in one of 56 (28 per breast). Both were trained on FEM simulations. A bake takes seconds and needs no training: only the mesh, three bones and a placement.

## Use it

Open the [page](https://jyarljung.github.io/MLBD/), or serve this folder yourself (`python -m http.server`) and open it in a browser. The first page leads to the baker or the viewer.

### Baker

The panel goes through five pages.

1. **Mesh.** The default mesh, a torso (in two sizes, each subdivided once or low poly), or your own skinned `.glb` / `.vrm`. Its bones are drawn over it. It has to stand upright in its rest pose; an A pose or a T pose both work. Draco and meshopt files are not supported.
2. **Chest bones.** The chest bone and both clavicles. They are found by name; check them. Only the meshes with weight on these bones get shape keys; open the list to choose them yourself. The red dots are the model's tissue, the green surface is the rib cage behind it, orange where it comes out of the mesh; the sliders place them on your mesh. There are flat views from the front and the side, and the placement can be saved to a file.
3. **Weights.** Of the two models the one closer to the proportions of your mesh is chosen for you; you can change it. Another MLBD model of the same format (`.safetensors`) opens too. v0.1 files do not open.
4. **Bake.** Shows what moves (blue stays, red follows fully). Set how far past the breast the motion runs out: up, down and to the sides. Then it bakes and exports your character with the shape keys added: `.glb`, or `.vrm` if you opened a `.vrm`.
5. **Test.** Drag the torso to shake it. "Open in the Viewer" shows the baked result in a new tab.

### Viewer

It opens a `.glb` or `.vrm` from the baker, and can send a file without a bake there. No character is included: bring your own. Files baked with the baker of v0.2.2 or older still open, but painting the press needs a new bake.

- **Motion.** Plays your own `.vrma` and `.glb` animations, at any speed up to real time. Put them in the `animations/` folder to pick them from a list, or open one file with the button. With nothing to play the character stays in its rest pose. If an animation was made for another character, the bones are paired by their names and the poses carried over; a bone that was not recognized can be chosen on the page. It plays on the spot, without facial expressions.
- **Shading.** By default the materials of the file (three.js defaults). A shader in the `shaders/` folder can replace them; [shaders/README.md](shaders/README.md) tells how to write one.
- **Breast motion.** Change the strength of the bra (a lift of 0% takes it off) and tune the delay layer. Set how deep the cups press in, and with "Paint the press" paint where the cups cover the mesh. While you paint, the character stands in its rest pose and only the brush is shown. Save what you painted as a file (v0.2 only).
- **Contact.** Drag a plate into the body, or press it with a hand that follows the pointer. You can set how stiff they are.

Files you open are not uploaded anywhere.

## How it works

Per breast the baker makes 36 shape keys (morph targets, blend shapes) with v0.2, 28 with v0.2-s. With all keys at 0 the mesh is as it was, and that is the shape standing in the normal bra. The network sets their values in every step.

- **Dynamics.** Every 1/60 s a linear step `q1 = A q0 + B q-1 + S f` carries inertia and damping. A network with two hidden layers of 384 adds the nonlinear rest. So a network that outputs zero still leaves a moving, stable system. The sag of a pose comes from the same network.
- **Bra.** A force from outside: a lift, a hold against sagging and a press against flying up. It can be changed or taken off without retraining.
- **Contact.** Pressures are solved at every vertex of the model's skin (572 per breast, 517 on the small one), with a response table from FEM for the local dent. Nothing has to be retrained for a new collider.
- **Cup press.** The dent the cups leave in the skin. It is drawn on top and does not change the motion: where it is painted (where the cups cover), the skin goes in as a response table from FEM says, and the flesh around rises a little. The depth follows the force the bra carries; an unpainted mesh is pressed by the cup the model was trained with.
- **Onto the mesh.** The network, the bra and the contact are solved on the CPU (WebAssembly), and the GPU moves the vertices of the mesh (WebGL2). Each vertex only holds the numbers and weights of three of the model's nodes, so more shape keys do not make the mesh cost more.
- **Input filter and delay layer.** Accelerations beyond what the model was trained on are compressed smoothly, and a frame that lags a little behind the chest softens the motion. The delay layer can be turned off.
- **Baker.** Each vertex goes through the placement into the model's space and takes the motion of the nearest place on the skin of the model's own torso. Skin weights are only used to let the motion run out toward the arms and the neck. The pitch of the placement only decides where the model lies, not the direction it swings in.

The right breast is the left one mirrored. Both are solved in one state, so they influence each other.

| File | Content |
|---|---|
| `baker/`, `viewer/`, `index.html`, `page/` | the baker, the viewer, the first page, their shared style. The baker and the viewer never call each other; only the baked file connects them |
| `baker/src/` | the bake, automatic fit, placement files, drawing the bones and the rib cage, flat views |
| `viewer/src/` | the list of `animations/`, reading and retargeting animations, see-through clothes, changing shaders, the plate, showing the delay layer, painting the press |
| `shaders/` | how to write a shader for the viewer |
| `runtime/actor.js` | opens a baked character and makes it follow its bones; the place to start a port to an engine |
| `runtime/breast.js` | the chest's pose in, vertices out |
| `runtime/nodes.js`, `linear.js`, `simd.js` | from the values of the shape keys to the moves of the model's nodes; matrix products |
| `runtime/contact.js`, `near.js` | contact: solving the pressures, finding the nearest triangle |
| `runtime/feedback.js` | the nodes' moves to the vertices and normals of the mesh (WebGL2) |
| `runtime/cuppress.js`, `cupview.js`, `shape.js` | the dent of the cups, showing how much is painted, the cups of models whose bra shape can change (not the published ones) |
| `runtime/bra.js`, `runtime/touch.js` | the bra, the hand that follows the pointer |
| `runtime/filter.js`, `lag.js`, `motion.js`, `clavicle.js` | input filter, delay layer, a step's motion inputs, clavicle limit |
| `runtime/carrier.js`, `skin.js` | moving the motion from the model's skin to a mesh |
| `runtime/file.js`, `package.js`, `character.js` | writes and reads the nodes and shape keys of a `.glb` or `.vrm`, reads the model file and the character |

`weights/mlbd-v0.2.safetensors` and `mlbd-v0.2-s.safetensors` are standard safetensors files. Each holds the network, the shape keys and the bra as tensors, and the settings as JSON in the metadata field `mlbd`. The data for contact is beside it, in the `.contact.json` and `.contact.bin` of the same name, and the cup press of v0.2 in its `.press.bin`. Other safetensors models do not fit: the baker needs these tensors.

## Limits

- The models were trained on one body shape in two sizes (about 430 and 210 cm³ per breast). Placing one on a very different body scales the motion but not the physics. There is nothing between the two sizes.
- In large turns the small model's lowest point stays higher than in the FEM simulation.
- Contact covers the breasts only. Something pressed in very deep goes through.
- The breasts touching each other is not solved separately.
- The export holds the shape keys (`MLBD_L_…`, `MLBD_R_…`) and each vertex's nodes (`_MLBD_NODES`, `_MLBD_WEIGHTS`), not the motion. How much of the press is painted is the fourth number of `_MLBD_NODES`. An engine still needs its own port of the runtime. The runtime here only reads the nodes; the keys are for other programs. A key at 1 moves its strongest point 10 mm; the runtime's coefficients times `unit` give the key values. `unit`, the placement and the three bones are in the file's top-level `extras.mlbd`.

## Training data

Both models were trained on the same data. The network was trained on simulations driven by motion from [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Ubisoft La Forge, CC BY-NC-ND 4.0), retargeted, and by synthetic trajectories made for this project. The motion was retargeted to a game character's skeleton, and a small amount of game animation was used to check the results and to normalize the inputs. That animation was not used for training. The original motion, the retargeted clips and the simulated trajectories are not part of this repository. The breast's shape is that of a body modeled for this project. No game mesh, texture or animation is included.

The FEM solver and the training code are not part of this release.

## License

| Part | License |
|---|---|
| Code | [Apache License 2.0](LICENSE) |
| `weights/`, and anything baked from it | [CC BY-NC 4.0](weights/LICENSE), non-commercial |
| the torsos in `models/` | [CC BY-NC 4.0](models/LICENSE), non-commercial |
| `vendor/three/` | MIT, [three.js authors](vendor/three/LICENSE) |

The code is open source. The weights and the torso meshes are open for non-commercial use only, which is not the same thing.

## Related work and references

- D. Holden, B. C. Duong, S. Datta, D. Nowrouzezahrai. *Subspace Neural Physics: Fast Data-Driven Interactive Simulation.* SCA 2019. The linear step plus a network correction in a reduced space follows this work.
- M. Zheng, Y. Zhou, D. Ceylan, J. Barbič. *A Deep Emulator for Secondary Motion of 3D Characters.* CVPR 2021.
- I. Santesteban, E. Garces, M. A. Otaduy, D. Casas. *SoftSMPL: Data-driven Modeling of Nonlinear Soft-tissue Dynamics for Parametric Humans.* Eurographics 2020.
- TITS (Temporally Informed Tissue Simulation) by [@Ubaste_the_cat](https://x.com/Ubaste_the_cat), shown publicly in December 2026 before this release, addresses the same problem. MLBD was developed independently.
- 김락희. [*김락희의 인체 드로잉*](https://product.kyobobook.co.kr/detail/S000000562181) (a book on drawing the human figure, in Korean). 성안당, 2019. ISBN 978-89-315-8850-7.
