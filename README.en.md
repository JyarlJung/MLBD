# MLBD: ML Breast Dynamics

A small neural model of breast soft tissue for real-time characters, and a baker that puts it on your own mesh in the browser.

[한국어](README.md) · English · [日本語](README.ja.md)

**[Open the baker](https://jyarljung.github.io/MLBD/)** (runs in the browser, nothing to install)

https://github.com/user-attachments/assets/b58046bf-5c6c-4484-b267-bcf980a3738f

The model is computed in a reduced space of 96 basis vectors (48 per breast). It was trained on FEM simulations. A bake takes seconds and needs no training: only the mesh, three bones and a placement.

## Use it

Open the [baker page](https://jyarljung.github.io/MLBD/), or serve this folder yourself (`python -m http.server`) and open it in a browser.

The panel goes through five pages.

1. **Mesh.** The default mesh, a torso (subdivided once, or low poly), or your own skinned `.glb` / `.vrm`. Its bones are drawn over it. It has to stand upright in its rest pose; an A pose or a T pose both work. Draco and meshopt files are not supported.
2. **Chest bones.** The chest bone and both clavicles. They are found by name; check them. The red dots show the model's shape, already placed on the torso, and the sliders correct it.
3. **Weights.** MLBD v0.1, or another MLBD model (`.safetensors`).
4. **Bake.** Shows what moves (blue stays, red follows fully), and exports your character with the shape keys added: `.glb`, or `.vrm` if you opened a `.vrm`.
5. **Test.** Drag the torso, throw balls at it, drag a plate into it, press it with a hand that follows the pointer.

Files you open are not uploaded anywhere.

## How it works

Per breast the baker makes 49 shape keys (morph targets, blend shapes): one mean shape, 24 for the pose and 24 for the jiggle. The networks set their values in every step.

- **Pose keys (quasi-static).** A small network turns the clavicle rotations and the direction of gravity into the values of the 24 keys.
- **Jiggle keys (dynamic).** Every 1/60 s a linear step `q1 = A q0 + B q-1 + S f` carries inertia and damping. A network with two hidden layers of 384 adds the nonlinear rest. So a network that outputs zero still leaves a moving, stable system.
- **Contact.** Forces from outside enter the linear step only, and the network never sees them. Pressures at 256 points per breast are solved together with the step, with a response table from FEM for the local dent. That is why nothing has to be retrained for a new collider.
- **Input filter.** Accelerations beyond what the model was trained on are compressed smoothly.
- **Baker.** The model lives in a band of tetrahedra under the skin. Each vertex goes through the placement into that space, takes the displacement there and brings it back. How far it follows is decided by the distances to the breast's shape and to the rib cage, not by skin weights.

The right breast is the left one mirrored. Both are solved in one state, so they influence each other.

| File | Content |
|---|---|
| `src/export.js` | adds the shape keys to the opened `.glb` or `.vrm`, and leaves the rest as it is |
| `src/bake.js` | the baker: placement, automatic fit, follow share, embedding, contact points |
| `src/breast.js` | the runtime: pose in, vertices out |
| `src/contact.js`, `src/balls.js`, `src/touch.js` | contact, thrown balls, the hand that follows the pointer |
| `src/filter.js`, `src/clavicle.js` | input filter, clavicle limit |
| `src/package.js` | reads the model file |
| `src/character.js`, `src/skeleton.js`, `src/normals.js` | reads the character, draws its bones, updates normals |

`weights/mlbd-v0.1.safetensors` is a standard safetensors file. It holds the networks, the shape keys and the contact table as tensors, and the settings as JSON in the metadata field `mlbd`. Other safetensors models do not fit: the baker needs these tensors.

## Limits

- This page keeps the clavicles at rest. The model does take their rotation (`turns` in `src/breast.js`).
- The model was trained on one body shape and one size. Placing it on a very different one scales the motion but not the physics.
- Contact covers the breasts only. Very fast or heavy balls leave the range it was trained and checked in.
- The export holds the shape keys (`MLBD_L_…`, `MLBD_R_…`), not the motion. An engine still needs its own port of the runtime. A pose or jiggle key at 1 moves its strongest point 10 mm; the runtime's coefficients times `unit` give the key values. `unit`, the placement and the three bones are in the file's top-level `extras.mlbd`.

## Training data

The simulations were driven by motion from [LAFAN1](https://github.com/ubisoft/ubisoft-laforge-animation-dataset) (Ubisoft La Forge, CC BY-NC-ND 4.0), retargeted, and by synthetic trajectories made for this project. The original motion, the retargeted clips and the simulated trajectories are not part of this repository. The breast's shape is a parametric model whose proportions were set with a game character's build as reference. No game mesh, texture or animation is included.

The FEM solver and the training code are not part of this release.

## License

| Part | License |
|---|---|
| Code | [Apache License 2.0](LICENSE) |
| `weights/`, and anything baked from it | [CC BY-NC 4.0](weights/LICENSE), non-commercial |
| `models/torso.glb`, `models/torso-high.glb` | [CC BY-NC 4.0](models/LICENSE), non-commercial |
| `vendor/three/` | MIT, [three.js authors](vendor/three/LICENSE) |

The code is open source. The weights and the torso meshes are open for non-commercial use only, which is not the same thing.

## Related work and references

- D. Holden, B. C. Duong, S. Datta, D. Nowrouzezahrai. *Subspace Neural Physics: Fast Data-Driven Interactive Simulation.* SCA 2019. The linear step plus a network correction in a reduced space follows this work.
- M. Zheng, Y. Zhou, D. Ceylan, J. Barbič. *A Deep Emulator for Secondary Motion of 3D Characters.* CVPR 2021.
- I. Santesteban, E. Garces, M. A. Otaduy, D. Casas. *SoftSMPL: Data-driven Modeling of Nonlinear Soft-tissue Dynamics for Parametric Humans.* Eurographics 2020.
- TITS (Temporally Informed Tissue Simulation) by [@Ubaste_the_cat](https://x.com/Ubaste_the_cat), shown publicly in December 2026 before this release, addresses the same problem. MLBD was developed independently.
- 김락희. [*김락희의 인체 드로잉*](https://product.kyobobook.co.kr/detail/S000000562181) (a book on drawing the human figure, in Korean). 성안당, 2019. ISBN 978-89-315-8850-7.
