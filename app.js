import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { Baker, FIT, autoFit, placement } from "./src/bake.js";
import { GLASS } from "./src/balls.js";
import { Breast } from "./src/breast.js";
import { readCharacter } from "./src/character.js";
import { Normals } from "./src/normals.js";
import { addShapeKeys } from "./src/export.js";
import { readPackage } from "./src/package.js";
import { Skeleton } from "./src/skeleton.js";
import { Touch } from "./src/touch.js";
import { TEXT } from "./text.js";

const DEFAULT = { torso: { high: "models/torso-high.glb", low: "models/torso.glb" }, weights: "weights/mlbd-v0.1.safetensors", fit: { up: 0.0629, front: 0.1255, scale: 1.02, width: 0.99, height: 1.02, depth: 1, tilt: 2 } };
const BONES = ["chest", "left", "right"], $ = id => document.getElementById(id);
const COLOR = { chest: "#e09a2b", left: "#3b8de0", right: "#35a565" };
const S = { step: 1, fit: { ...FIT }, tool: "move", ball: { speed: 2.5, massG: 60, sizeMm: 35 }, wall: { depthMm: 10 }, finger: { sizeMm: 25, depthMm: 30 }, rate: 1 };
let lang = ["ko", "ja"].find(l => navigator.language.startsWith(l)) ?? "en";
const t = (k, ...a) => { const v = TEXT[lang][k] ?? k; return typeof v === "function" ? v(...a) : v; };

// ---- scene ----
const renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true, alpha: true }), canvas = renderer.domElement;
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(28, 1, 0.01, 20), orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
const sun = new THREE.DirectionalLight(0xffffff, 2.4);
sun.position.set(-0.7, 0.9, 1), camera.add(sun, sun.target), scene.add(camera, new THREE.HemisphereLight(0xffffff, 0x8a929c, 1.3));
const body = new THREE.Group(); // the chest frame
body.matrixAutoUpdate = false;
const PLATE = [0.13, 0.006, 0.24], DEEPEST = 30; // m: height, thickness, width; mm: deeper, the skin comes through
const wall = new THREE.Mesh(new THREE.BoxGeometry(...PLATE), GLASS);
const cloud = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: 0xe2574c, size: 2, sizeAttenuation: false, transparent: true, opacity: 0.55, depthTest: false }));
(wall.visible = cloud.visible = false), (wall.renderOrder = 2), (cloud.renderOrder = 3), (cloud.matrixAutoUpdate = false);
body.add(cloud, wall), scene.add(body);

function material({ source: { material: own } }) {
  const heat = S.step === 4 && !!S.breast, map = heat ? null : (own.map ?? null);
  const o = { color: heat || map ? 0xffffff : 0xc9ccd1, map, vertexColors: heat, side: THREE.DoubleSide, alphaTest: own.alphaTest ?? 0 };
  return new THREE.MeshStandardMaterial({ ...o, roughness: 0.75 });
}

// ---- 1 mesh ----
async function openMesh(buffer, name, torso = null) {
  const char = await readCharacter(buffer), kept = torso && S.torso && S.tuned ? { ...S.fit } : null; // the two torsos are the same body
  stop();
  Object.assign(S, { char, bones: { ...char.guess }, fit: { ...FIT }, preset: torso && DEFAULT.fit, torso });
  S.used = new Set(char.meshes.filter(m => !/hair|face|eye|teeth|tongue|brow|lash|shoe/i.test(m.name)));
  if (!S.used.size) S.used = new Set(char.meshes);
  (S.name = name), ($("meshNote").textContent = "");
  $("meshes").replaceChildren(...(char.meshes.length > 1 ? char.meshes.map(m => check(m.name || "mesh", S.used.has(m), on => (on ? S.used.add(m) : S.used.delete(m), pose0()))) : []));
  $("used").hidden = char.meshes.length < 2;
  for (const k of BONES) {
    $(k).replaceChildren(new Option("–", ""), ...char.bones.map((b, i) => new Option(b.name, i)));
    $(k).value = S.bones[k] ? char.bones.indexOf(S.bones[k]) : "";
  }
  pose0(), fitted();
  if (kept) (S.fit = kept), (S.tuned = true), sliders();
  go(1), look(false);
}

function pose0() { // the rest pose in the chest frame, again after another choice of meshes or bones
  stop();
  for (const p of S.parts ?? []) p.mesh.removeFromParent(), p.geometry.dispose();
  S.skeleton?.dispose();
  const { char, bones, used } = S;
  try { (S.frame = char.frame(bones)), (S.placed = used.size > 0); } catch { // not chosen yet: a frame to look at it
    const middle = char.bones.reduce((v, b) => v.add(new THREE.Vector3().setFromMatrixPosition(b.matrixWorld)), new THREE.Vector3()).divideScalar(char.bones.length);
    (S.frame = new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0)).setPosition(middle)), (S.placed = false);
  }
  S.home = new THREE.Vector3().setFromMatrixPosition(S.frame);
  S.parts = [...used].map(m => char.mesh(m, S.frame));
  for (const p of S.parts) {
    const g = (p.geometry = new THREE.BufferGeometry()), { normal, uv } = p.source.geometry.attributes, v = new THREE.Vector3();
    g.setAttribute("position", new THREE.BufferAttribute(Float32Array.from(p.p), 3));
    g.setIndex(new THREE.BufferAttribute(p.triangles, 1));
    if (uv) g.setAttribute("uv", uv);
    g.computeVertexNormals();
    if (normal) for (let i = 0; i < normal.count; i++) { // the authored ones: with the inverse transpose, which is back's transpose
      const M = p.back(i), n = normal, x = n.getX(i), y = n.getY(i), z = n.getZ(i);
      v.set(...[0, 1, 2].map(c => M[0][c] * x + M[1][c] * y + M[2][c] * z)).normalize();
      g.attributes.normal.setXYZ(i, v.x, v.y, v.z);
    }
    g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(p.p.length).fill(1), 3));
    p.mesh = new THREE.Mesh(g, material(p)), (p.mesh.frustumCulled = false), body.add(p.mesh);
  }
  body.add((S.skeleton = new Skeleton(used.size ? [...used] : char.meshes, S.frame, $("labels"))));
  say(2, S.placed ? "" : () => t("needBones"), true), say(4, ""), refresh();
}

function look(smooth = true) { // the first page shows the whole character, the others its chest
  if (!S.parts) return;
  const e = S.frame.elements, front = new THREE.Vector3(e[4], e[5], e[6]), left = new THREE.Vector3(e[8], e[9], e[10]), to = S.home.clone().addScaledVector(front, 0.04), v = new THREE.Vector3();
  let far = 1.37;
  if (S.step === 1 || !S.placed) {
    const box = new THREE.Box3();
    for (const { p } of S.parts) for (let i = 0; i < p.length; i += 3) box.expandByPoint(v.fromArray(p, i).applyMatrix4(S.frame));
    if (box.isEmpty()) return;
    const size = box.getSize(v), half = Math.tan((camera.fov * Math.PI) / 360), wide = Math.max(size.x, size.z), { clientWidth: w, clientHeight: h } = canvas.parentElement;
    (far = Math.max(size.y, (wide * h) / w) * 0.58 / half + Math.min(size.x, size.z) / 2), box.getCenter(to);
  }
  const from = to.clone().add(front.multiplyScalar(0.915).addScaledVector(left, 0.4).addScaledVector(v.set(0, 1, 0), 0.09).multiplyScalar(far));
  S.view = { t: smooth ? 0 : 1, from: camera.position.clone(), on: orbit.target.clone(), to: from, at: to };
}
function glide(dt) { // the camera on its way to a new place
  const w = S.view;
  if (!w) return;
  const x = (w.t = Math.min(w.t + dt / 0.5, 1)), k = x * x * (3 - 2 * x);
  camera.position.lerpVectors(w.from, w.to, k), orbit.target.lerpVectors(w.on, w.at, k);
  if (x === 1) S.view = null;
}
for (const n of ["pointerdown", "wheel"]) canvas.addEventListener(n, () => (S.view = null), { capture: true, passive: true });

// ---- 2 bones and placement ----
for (const k of BONES) $(k).addEventListener("change", () => { if (S.char) (S.bones[k] = S.char.bones[$(k).value] ?? null), (S.preset = null), pose0(), fitted(); });
function fitted() { // the placement that comes with the mesh, else one from its shape
  S.tuned = false;
  if (!S.placed || !S.baker) return;
  const r = S.preset ? { fit: { ...FIT, ...S.preset } } : autoFit(S.baker, S.parts);
  if (r) S.fit = r.fit;
  sliders(), say(4, ""), say(2, r ? "" : () => t("fitFail"), true), refresh();
}
$("default").addEventListener("click", () => (stop(), fitted())); // the placement the mesh was opened with
const RANGE = { up: [-0.3, 0.3, 0.001], front: [-0.1, 0.3, 0.001], scale: [0.5, 2, 0.01], width: [0.6, 1.6, 0.01], height: [0.6, 1.6, 0.01], depth: [0.6, 1.6, 0.01], tilt: [-30, 30, 0.5] };
function sliders() {
  const show = { up: mm, front: mm, tilt: v => `${v.toFixed(1)}°` };
  $("fit").replaceChildren(...Object.entries(RANGE).map(([k, r]) => slider(t(`fit_${k}`), r, S.fit[k], v => ((S.fit[k] = v), (S.tuned = true), stop(), say(2, ""), say(4, ""), refresh()), show[k] ?? (v => v.toFixed(2)))));
}
const mm = v => `${(v * 1000).toFixed(0)} mm`;

function slider(label, [min, max, step], value, set, show = String) {
  const l = document.createElement("label"), s = document.createElement("span"), o = document.createElement("output"), i = Object.assign(document.createElement("input"), { type: "range", min, max, step, value });
  (l.className = "slide"), (s.textContent = label), (o.textContent = show(+value));
  i.addEventListener("input", () => ((o.textContent = show(+i.value)), set(+i.value)));
  l.append(s, i, o);
  return l;
}
function check(label, on, set) {
  const l = document.createElement("label"), i = Object.assign(document.createElement("input"), { type: "checkbox", checked: on });
  (l.className = "check"), i.addEventListener("change", () => set(i.checked)), l.append(i, label);
  return l;
}

// ---- 3 weights ----
function openPackage(buffer, name) {
  const pkg = readPackage(buffer);
  stop();
  (S.file = name), (S.pkg = pkg), (S.baker = new Baker(pkg));
  $("pkgNote").textContent = "", info(buffer.byteLength);
  const o = S.baker.outline, few = [];
  for (let i = 0; i < o.length; i += 27) few.push(o[i], o[i + 1], o[i + 2]);
  cloud.geometry.setAttribute("position", new THREE.Float32BufferAttribute(few, 3));
  refresh();
  if (!S.tuned) fitted(); // a placement set by hand stays
}
function info(bytes = S.bytes) {
  S.bytes = bytes;
  if (!S.pkg) return;
  const { man } = S.pkg, rows = [["pkgModel", man.name], ["pkgSize", `${(bytes / 1e6).toFixed(1)} MB`], ["pkgKeys", t("pkgKeysOf", man.targets - 1, man.modes)], ["pkgLicense", man.license]];
  $("pkgInfo").replaceChildren(...rows.flatMap(([k, v]) => [Object.assign(document.createElement("dt"), { textContent: t(k) }), Object.assign(document.createElement("dd"), { textContent: v })]));
}

// ---- 4 bake ----
$("bake").addEventListener("click", async () => {
  stop(), say(4, () => t("baking")), ($("bake").disabled = true);
  await new Promise(r => setTimeout(r, 30)); // let the note show
  try {
    const t0 = performance.now(), r = S.baker.bake(S.parts.map(p => ({ ...p, back: null })), placement(S.pkg, S.fit)), moved = r.meshes.map(m => new Set([...m.L.idx, ...m.R.idx])), n = moved.reduce((s, m) => s + m.size, 0);
    if (!n) return say(4, () => t("nothing"), true);
    const { S: points, missed } = S.baker.points(r, S.parts), dent = S.baker.dents(r);
    S.breast = new Breast(S.pkg, S.parts.map((p, i) => ({ position: p.geometry.attributes.position, L: r.meshes[i].L, R: r.meshes[i].R, dent: dent[i] })), points, r);
    S.normals = S.parts.map((p, i) => new Normals(p.geometry, [...moved[i], ...dent[i].idx])).filter(x => x.W.length);
    const c = new THREE.Color();
    S.parts.forEach((p, i) => { const a = p.geometry.attributes.color; r.meshes[i].share.forEach((v, k) => (c.setHSL(0.6 - 0.58 * v, 0.7, 0.55), a.setXYZ(k, c.r, c.g, c.b))), (a.needsUpdate = true); });
    S.hand = new Touch(S.parts.map((p, i) => ({ position: p.geometry.attributes.position.array.slice(), normal: p.geometry.attributes.normal.array.slice(), index: p.triangles, share: r.meshes[i].share })), S.finger);
    (S.breast.colliders = () => (pushWall(), touching() && S.hand.collide(S.breast))), scene.add(S.breast.view), body.add(S.hand.mesh);
    (S.baked = r), (S.touch = null);
    const seconds = ((performance.now() - t0) / 1000).toFixed(1);
    say(4, () => t("baked", n, seconds) + (missed > 0.05 * points.length ? ` ${t("missed")}` : "")), refresh();
  } catch (e) { console.error(e), say(4, () => `${t("failed")}: ${e.message}`, true); } finally { $("bake").disabled = false; }
});

function stop() { // back to the rest pose, without a model
  if (!S.breast) return;
  S.breast.balls.clear(), S.breast.view.removeFromParent(), S.hand.dispose();
  for (const { geometry: { attributes: { position } }, p } of S.parts) position.array.set(p), (position.needsUpdate = true);
  for (const n of S.normals) n.update();
  (S.breast = S.baked = S.normals = S.touch = S.hand = null), (wall.visible = false);
}

const kind = () => (/\.vrm$/i.test(S.name ?? "") ? ".vrm" : ".glb");
function exported() { // the opened file with the shape keys, in every mesh's own space
  const { meshes, A, b } = S.baker.bake(S.parts, S.baked), { bones, fit, char, pkg: { man } } = S, two = i => String(i + 1).padStart(2, "0");
  const keys = ["mean", ...Array.from({ length: man.targets - 1 }, (_, i) => `pose_${two(i)}`), ...Array.from({ length: man.modes }, (_, i) => `jiggle_${two(i)}`)];
  const unit = keys.map(() => 0); // the runtime's coefficient * unit = the key's value: at 1 the point that moves most moves 10 mm; the mean shape is simply on at 1
  const flat = S.baker.bake(S.parts.map(p => ({ ...p, back: null })), S.baked).meshes.flatMap(m => [m.L, m.R]);
  for (const { idx, delta: d } of flat) for (let i = 0; i < d.length; i += 3) { const k = Math.floor(i / 3 / idx.length); unit[k] = Math.max(unit[k], Math.hypot(d[i], d[i + 1], d[i + 2]) / 0.01); }
  unit[0] = 1;
  for (const { idx, delta: d } of meshes.flatMap(m => [m.L, m.R])) for (let i = 0; i < d.length; i++) d[i] /= unit[Math.floor(i / 3 / idx.length)] || 1;
  const about = { model: man.name, license: man.license, unit, bones: Object.fromEntries(BONES.map(k => [k, bones[k].name])), fit, A, b }; // what a runtime needs besides the weights
  return addShapeKeys(char.file, meshes.map((m, i) => ({ ...char.number(S.parts[i].source), share: m.share, L: m.L, R: m.R })), keys, about);
}
$("save").addEventListener("click", () => {
  try {
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(exported()), download: `${(S.name ?? DEFAULT.torso[S.torso].slice(7)).replace(/\.\w+$/, "")}_mlbd${kind()}` });
    a.click(), setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
  } catch (e) { console.error(e), say(4, () => `${t("exportFailed")}: ${e.message}`, true); }
});

// ---- 5 test ----
const drag = { on: false, goal: [0, 0, 0, 0], x: [0, 0, 0, 0], v: [0, 0, 0, 0] }; // up (m), turn, tilt forward, lean to the side
const PIVOT = 0.25, ray = new THREE.Raycaster(); // m under the chest bone: the body turns over the hips
function onBody(e, more = []) {
  point(e);
  return ray.intersectObjects([...S.parts.map(p => p.mesh), ...more], false).length > 0;
}
function point(e) {
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), camera);
}
canvas.addEventListener("pointerdown", e => {
  if (!S.breast || S.step !== 5 || !onBody(e, S.tool === "wall" ? [wall] : S.tool === "touch" ? [S.hand.mesh] : [])) return;
  orbit.enabled = false;
  if (S.tool === "touch") return S.hand.aim(ray.ray, body.matrixWorld), (S.hand.held = true), canvas.setPointerCapture(e.pointerId);
  if (S.tool === "wall") return (pull = { at: [e.clientX, e.clientY], from: S.wall.depthMm, per: pushOnScreen() }), canvas.setPointerCapture(e.pointerId), void (canvas.style.cursor = "grabbing");
  if (S.tool === "move") return Object.assign(drag, { on: true, lean: e.button === 2 || e.shiftKey, at: [e.clientX, e.clientY] }), canvas.setPointerCapture(e.pointerId);
  const { origin, direction } = ray.ray, { balls } = S.breast, reach = S.breast.aim(origin, direction, S.home);
  Object.assign(balls.s, S.ball), balls.shoot(origin.clone().addScaledVector(direction, reach), direction, reach);
}, true);
const touching = () => S.step === 5 && S.tool === "touch" && !!S.hand;
let pull = null; // the plate held by the pointer
function pushOnScreen() { // m of depth per pixel of pointer movement, so that the plate follows the pointer
  const at = wall.getWorldPosition(new THREE.Vector3()), push = new THREE.Vector3().setFromMatrixColumn(body.matrixWorld, 1).negate(), h = canvas.clientHeight, away = at.clone().sub(camera.position);
  const px = v => { const p = v.project(camera); return [(p.x * canvas.clientWidth) / 2, (-p.y * h) / 2]; }, a = px(at.clone()), b = px(at.clone().addScaledVector(push, 0.01)), s = [100 * (b[0] - a[0]), 100 * (b[1] - a[1])];
  const metre = h / (2 * Math.tan((camera.fov * Math.PI) / 360) * away.length()), along = Math.abs(push.dot(away.normalize()));
  s[1] += (s[1] > 0.02 * metre ? 0.6 : -0.6) * metre * along; // seen from the front the push goes into the screen: up pushes
  const l = s[0] ** 2 + s[1] ** 2;
  return [s[0] / l, s[1] / l];
}
canvas.addEventListener("pointermove", e => {
  if (pull) {
    const d = (e.clientX - pull.at[0]) * pull.per[0] + (e.clientY - pull.at[1]) * pull.per[1];
    return (S.wall.depthMm = Math.round(Math.min(Math.max(pull.from + 1000 * d, 0), DEEPEST))), test();
  }
  if (touching() && (S.hand.held || !e.buttons)) return point(e), S.hand.aim(ray.ray, body.matrixWorld);
  if (S.step === 5 && S.tool === "wall" && S.breast && !e.buttons) canvas.style.cursor = onBody(e, [wall]) ? "grab" : "";
  if (!drag.on) return;
  const [x, y] = [e.clientX - drag.at[0], e.clientY - drag.at[1]].map(v => v / canvas.clientHeight), lim = (v, m) => Math.min(Math.max(v, -m), m);
  drag.goal = drag.lean ? [0, 0, lim(1.5 * y, 0.7), lim(1.5 * x, 0.6)] : [lim(-0.7 * y, 0.25), lim(3 * x, 1.2), 0, 0];
});
for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, () => ((pull = null), S.hand && (S.hand.held = false), (canvas.style.cursor = ""), (drag.on = false), (orbit.enabled = true), drag.goal.fill(0)));
canvas.addEventListener("contextmenu", e => e.preventDefault());

function pose(dt) { // the torso follows the pointer through a critically damped spring, and goes back when let go
  const w = 2 * Math.PI * (drag.on ? 4 : 2.2), n = 8, h = dt / n;
  for (let k = 0; k < n; k++) drag.goal.forEach((g, i) => { (drag.v[i] += h * (w * w * (g - drag.x[i]) - 2 * w * drag.v[i])), (drag.x[i] += h * drag.v[i]); });
  const [y, turn, tilt, lean] = drag.x, e = S.frame.elements, axis = c => new THREE.Vector3(e[4 * c], e[4 * c + 1], e[4 * c + 2]);
  const by = (c, a) => new THREE.Quaternion().setFromAxisAngle(axis(c), a), q = by(0, turn).multiply(by(2, tilt)).multiply(by(1, lean)), hip = S.home.clone();
  hip.y -= PIVOT;
  const p = S.home.clone().sub(hip).applyQuaternion(q).add(hip);
  p.y += y;
  body.matrix.makeRotationFromQuaternion(q).multiply(new THREE.Matrix4().extractRotation(S.frame)).setPosition(p);
  body.updateMatrixWorld(true);
  const m = body.matrix.elements;
  return { R: [0, 1, 2].map(r => [m[r], m[4 + r], m[8 + r]]), p: [m[12], m[13], m[14]] };
}

function pushWall() { // a plate in front of both breasts: depth 0 = it just touches; it moves with the chest
  const { breast: m, baked } = S;
  if (!(wall.visible = S.step === 5 && S.tool === "wall")) return void (S.touch = null);
  if (!S.touch) {
    const B = m.contact.base, tip = side => { let k = side; for (let i = side; i < side + B.length / 2; i += 3) if (B[i + 1] > B[k + 1]) k = i; return k; }, a = tip(0), b = tip(B.length / 2);
    S.touch = { up: (B[a] + B[b]) / 2, front: Math.max(B[a + 1], B[b + 1]), depth: -0.02 };
  }
  const face = S.touch.front - S.touch.depth * m.scale, r = 0.003, deep = 0.03; // the collider is thicker than the plate, away from the body, so nothing gets behind it
  m.add([S.touch.up, face + r + deep, 0], r, [PLATE[0] / 2 - r, PLATE[2] / 2 - r, deep], [1, 0, 0], [0, 0, 1]);
  const v = [S.touch.up, face + PLATE[1] / 2, 0].map((x, i) => x - baked.b[i]);
  wall.position.set(...baked.Ai.map(r => r[0] * v[0] + r[1] * v[1] + r[2] * v[2])), wall.scale.setScalar(1 / m.scale);
}

function test() {
  const { ball, wall: w } = S;
  ($("toolLead").textContent = t(`lead_${S.tool}`)), ($("hint").textContent = t(S.step === 5 ? "hint_test" : "hint"));
  $("rate").replaceChildren(slider(t("rate"), [0.5, 1, 0.05], S.rate, v => (S.rate = v), v => `${v.toFixed(2)}×`));
  $("options").replaceChildren(...(S.tool === "ball" ? [slider(t("speed"), [0.5, 6, 0.1], ball.speed, v => (ball.speed = v), v => `${v.toFixed(1)} m/s`), slider(t("mass"), [10, 300, 5], ball.massG, v => (ball.massG = v), v => `${v} g`), slider(t("size"), [15, 60, 1], ball.sizeMm, v => (ball.sizeMm = v), v => `${v} mm`)]
    : S.tool === "wall" ? [slider(t("depth"), [0, DEEPEST, 1], w.depthMm, v => (w.depthMm = v), v => `${v} mm`)] : []));
}
document.querySelectorAll("[name=tool]").forEach(i => i.addEventListener("change", () => ((S.tool = i.value), test())));

// ---- the panel ----
const noted = {}; // step -> a text, or a function that writes it in the current language
function say(step, note, bad = false) {
  const e = document.querySelector(`[data-note="${step}"]`);
  (noted[step] = note), (e.textContent = typeof note === "function" ? note() : note), e.classList.toggle("bad", bad);
}
const open = n => n <= 2 || (S.placed && (n === 3 || (!!S.pkg && (n === 4 || !!S.breast)))); // which pages there is something to do on
function go(n) {
  const before = S.step;
  S.step = n;
  document.querySelectorAll("#pages section").forEach(e => (e.hidden = +e.dataset.step !== n));
  $("pages").scrollTop = 0;
  if (n !== 5) S.breast?.balls.clear(), (drag.on = false), drag.goal.fill(0);
  if ((before === 1) !== (n === 1)) look();
  refresh();
}
$("back").addEventListener("click", () => go(S.step - 1)), $("next").addEventListener("click", () => go(S.step + 1));

function refresh() {
  const n = S.step, ready = !!S.placed && !!S.pkg;
  ($("bake").disabled = !ready), ($("bake").hidden = n !== 4 || !!S.breast), ($("next").hidden = !$("bake").hidden), ($("after").hidden = !S.breast), ($("save").textContent = t("save", kind()));
  ($("back").style.visibility = n > 1 ? "" : "hidden"), ($("next").style.visibility = n < 5 ? "" : "hidden"), ($("next").disabled = !S.parts || !open(n + 1));
  document.querySelectorAll("#steps button").forEach((b, i) => { (b.disabled = !S.parts || !open(i + 1)), i + 1 === n ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current"); });
  ["low", "high"].forEach(k => $(k).setAttribute("aria-pressed", S.torso === k)), $("glb").parentElement.classList.toggle("on", !!S.name), ($("glbName").textContent = S.name || t("open"));
  $("builtin").setAttribute("aria-pressed", !!S.pkg && !S.file), $("pkg").parentElement.classList.toggle("on", !!S.file), ($("pkgFile").textContent = S.file || t("openWeights"));
  cloud.visible = ready && (n === 2 || n === 3 || (n === 4 && !S.breast)); // the model's shape, until it is baked
  if (ready) { const { A, b } = placement(S.pkg, S.fit); cloud.matrix.set(...A[0], b[0], ...A[1], b[1], ...A[2], b[2], 0, 0, 0, 1).invert(); }
  if (S.skeleton) ($("labels").hidden = !(S.skeleton.visible = n <= 2)), S.skeleton.mark(n === 2 ? Object.fromEntries(BONES.map(k => [COLOR[k], S.bones[k]])) : {});
  for (const p of S.parts ?? []) p.mesh.material.dispose(), (p.mesh.material = material(p));
  test();
}
$("reset").addEventListener("click", () => { if (S.parts) drag.x.fill(0), drag.v.fill(0), S.breast?.reset(), look(); });
$("steps").replaceChildren(...[1, 2, 3, 4, 5].map(n => { const b = Object.assign(document.createElement("button"), { type: "button" }); b.addEventListener("click", () => go(n)); return b; }));
function words() {
  document.documentElement.lang = lang;
  document.querySelectorAll("[data-t]").forEach(e => (e.textContent = t(e.dataset.t)));
  document.querySelectorAll("#steps button").forEach((b, i) => (b.innerHTML = `<b>${i + 1}</b>${t(["mesh", "bonesShort", "weights", "bake", "test"][i])}`));
  $("lang").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.lang === lang)), sliders(), info(), refresh();
  for (const n in noted) say(n, noted[n], document.querySelector(`[data-note="${n}"]`).classList.contains("bad"));
}
$("lang").addEventListener("click", e => e.target.lang && ((lang = e.target.lang), words()));

const get = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${url} ${r.status}`); return r.arrayBuffer(); };
const attempt = async (note, name, open) => { try { await open(); } catch (e) { console.error(e), ($(note).textContent = `${name}: ${e.message}`); } };
const file = (id, note, open) => $(id).addEventListener("change", async () => {
  const f = $(id).files[0];
  if (f) await attempt(note, f.name, async () => open(await f.arrayBuffer(), f.name));
  $(id).value = "";
});
const torso = k => attempt("meshNote", DEFAULT.torso[k], async () => openMesh(await get(DEFAULT.torso[k]), null, k)), builtin = async () => openPackage(await get(DEFAULT.weights), null);
file("glb", "meshNote", (b, name) => openMesh(b, name)), file("pkg", "pkgNote", openPackage);
$("low").addEventListener("click", () => torso("low")), $("high").addEventListener("click", () => torso("high")), $("builtin").addEventListener("click", () => attempt("pkgNote", DEFAULT.weights, builtin));

let before = performance.now();
function frame(now) {
  const real = Math.min(Math.max(now - before, 0) / 1000, 0.1), dt = real * S.rate, { clientWidth: w, clientHeight: h } = canvas.parentElement, size = renderer.getSize(new THREE.Vector2());
  before = now;
  if (size.x !== w || size.y !== h) renderer.setSize(w, h, false), (camera.aspect = w / h), camera.updateProjectionMatrix();
  if (S.parts) {
    const p = pose(dt);
    if (S.touch) S.touch.depth += (S.wall.depthMm / 1000 - S.touch.depth) * (1 - Math.exp(-20 * dt)); // follows softly
    if (S.hand) touching() ? S.hand.move(dt) : S.hand.mesh.visible && S.hand.stop();
    if (S.breast) S.breast.update(dt, p, body.matrixWorld), S.normals.forEach(n => n.update());
  }
  glide(real), orbit.update(), renderer.render(scene, camera);
  if (S.skeleton?.visible) S.skeleton.write(camera, w, h);
}
words(), renderer.setAnimationLoop(frame);
window.mlbd = { exported, S, drag, frame, renderer, camera };
torso("high"), attempt("pkgNote", DEFAULT.weights, builtin);
