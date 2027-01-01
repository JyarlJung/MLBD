import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { check, choice, language, mm, radios as radiosOf, slider } from "../page/ui.js";
import { Actor, openCharacter } from "../runtime/actor.js";
import { braSettings, usualBra } from "../runtime/breast.js";
import { readContact } from "../runtime/contact.js";
import { SCALE } from "../runtime/steady.js";
import { CupView } from "../runtime/cupview.js";
import { modelOf, readModels } from "../runtime/models.js";
import { put, take } from "../runtime/handoff.js";
import { readPackage } from "../runtime/package.js";
import { LINING, USUAL, carries, fits, share } from "../runtime/shape.js";
import { Touch } from "../runtime/touch.js";
import { Arms } from "./src/arms.js";
import { Brush } from "./src/brush.js";
import { readClips } from "./src/clips.js";
import { Garments } from "./src/garments.js";
import { MAIN, readHumanoid } from "./src/humanoid.js";
import { LagView } from "./src/lagview.js";
import { nearestLayers } from "./src/layers.js";
import { NetView } from "./src/netview.js";
import { Plate } from "./src/plate.js";
import { Retarget } from "./src/retarget.js";
import { readSets } from "./src/sets.js";
import { Eye, FOV, FOVS } from "./src/eye.js";
import { Shading, readShaders } from "./src/shading.js";
import { TEXT } from "./text.js";

const $ = id => document.getElementById(id), L = language(TEXT, words), { t } = L;
const LAG = { on: true, hz: 3.5, zeta: 0.5, trav: 1, mix: 0.5, axes: [1, 0, 0], rotAxes: [0, 0, 0] }, KEY = "mlbd-animation", SHADER = "mlbd-shader"; // LAG: DelayLayer.p
const S = { torsos: [], torso: null, meshes: [], mesh: "", page: "mesh", playing: true, time: 0, held: false, rate: 1, tool: "none", bra: braSettings(), lag: { ...LAG }, lagView: { on: false, times: 3, open: false }, finger: { sizeMm: 25, depthMm: 30, stiff: 5e5 }, arms: { on: true, stiff: 2e5 }, limbs: null, on: true, net: true, note: null, lift: 40, cupOpen: true, steady: { scale: SCALE, off: false }, feel: { gain: 1, slow: 1, real: false }, cupView: false, cups: null, brush: null, ink: { on: false, mode: "more", radius: 0.02, strength: 0.5, both: true, look: true, at: null, was: null }, // ink: at: the last dab of the stroke
  sets: [], set: null, find: "", at: "", mine: null, clips: [], clip: null, clipNote: null, fixes: new Map(),
  shaders: [], shader: "", shading: null, shaderNote: null, garments: new Garments() }; // page: the panel's tab, "mesh", "motion", "mlbd" or "shading", or null: folded, on a narrow screen; mesh: the address of the one opened from characters/, or ""; held: the breasts stay as they were at the time chosen; at: the playing file's address, "mine" (the opened file) or "" (the pose at rest)

// ---- scene ----
const renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true, alpha: true, stencil: true }), canvas = renderer.domElement;
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(FOV, 1, 0.01, 50), orbit = new OrbitControls(camera, canvas), plate = new Plate(), lagView = new LagView(), netView = new NetView($("net"));
const sun = new THREE.DirectionalLight(0xffffff, 2.4); // goes with the camera
sun.position.set(-0.7, 0.9, 1), camera.add(sun, sun.target), scene.add(camera, new THREE.HemisphereLight(0xffffff, 0x8a929c, 1.3));
orbit.enableDamping = true;
const eye = new Eye(camera, orbit), chest = () => S.actor?.bones.chest ?? null;

const get = async (url, type = "arrayBuffer") => { const r = await fetch(url); if (!r.ok) throw new Error(`${url} ${r.status}`); return r[type](); };
const models = readModels(), loaded = new Map();
async function builtin(about) { // the built-in model the file was baked with, else the usual one -> { pkg, skin }, each read once
  const list = await models, m = modelOf(list, about) ?? list[0], { url } = m;
  if (!loaded.has(url)) { const pkg = get(url).then(readPackage), none = e => (console.error(e), null); loaded.set(url, Promise.all([pkg, readContact(url).catch(none)])); }
  try { const [pkg, skin] = await loaded.get(url); return { pkg, skin }; } catch (e) { loaded.delete(url); throw e; }
}

// ---- a file ----
let turn = 0, met = false; // which opening is the last one; met: a baked character has been opened
async function open(buffer, name, pkg = null, { torso = null, mesh = "" } = {}) { // torso, mesh: where it is one of S.torsos or of characters/
  const own = ++turn;
  close(), Object.assign(S, { name, buffer, torso, mesh, time: 0, still: true }), say(() => t("opening"));
  try {
    const opened = await openCharacter(buffer), { character, about } = opened;
    if (own !== turn) return;
    S.character = character;
    try { S.frame = character.frame(character.guess); } catch { S.frame = new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0)); }
    scene.add(character.root), (S.layers = nearestLayers(character.root)), look(true);
    S.body = await readHumanoid(character.root, character.parser);
    if (own !== turn) return;
    if (!about) { if (await dress(own)) go(), say(() => t("bare")), ($("bake").hidden = false), await shade(); return; }
    const known = await builtin(about).catch(e => { if (pkg) return {}; throw e; });
    if (own !== turn) return;
    pkg ??= known.pkg;
    const actor = Actor.create(opened, pkg, renderer, { skin: known.skin, bra: S.bra, steady: S.steady });
    Object.assign(S, { actor, frame: actor.frame }), Object.assign(S.bra, usualBra(pkg), { shape: pkg.man.shape ? { ...USUAL } : null }), (S.lift = S.bra.lift), Object.assign(actor.breast.lag.p, S.lag);
    S.hand = new Touch(actor.parts.map(p => ({ position: Float32Array.from(p.p), normal: chestNormals(p), index: p.triangles, share: p.share })), S.finger);
    plate.size(actor.breast.pkg.man.touch ?? 1), lagView.on(S.hand.parts), actor.chest.add(S.hand.mesh, plate.mesh, lagView.lines), scene.add(actor.chest), actor.enable(S.on);
    S.limbs = new Arms(S.body, character.meshes);
    actor.breast.own = pose => { if (S.arms.on && !inking()) S.limbs.collide(actor.breast, pose.toCup, S.arms.stiff); };
    actor.breast.colliders = () => { if (S.tool === "wall") plate.collide(actor.breast, actor.turn, S.finger.stiff); if (S.tool === "touch") S.hand.collide(actor.breast); };
    if (actor.steady) (S.brush = new Brush(actor.steady, actor.parts.map((p, i) => ({ q: p.q, paint: p.paint, normal: S.hand.parts[i].normal })), actor.about)), actor.chest.add(S.brush.ring);
    if (!(await dress(own))) return;
    go();
    await shade();
    if (own !== turn) return;
    if (!met && S.page === "mesh") S.page = "motion"; // from the first one on to the animations; later the tab stays
    met = true;
    look(false), say(() => [t("moving", actor.vertices), actor.missed ? t("missed") : "", actor.contact ? "" : t("noContact")].filter(Boolean).join(" "));
  } catch (e) {
    if (own !== turn) return;
    go(), console.error(e), say(() => (TEXT.en[`bad_${e.kind}`] ? t(`bad_${e.kind}`, e.about?.model) : `${name}: ${e.message}`), true);
    if (e.kind === "model") $("weights").hidden = false;
  }
}
async function dress(own) { // the user's garments that fit; before the clip plays, which they read the rest pose from. -> is this still the file?
  const { root, parser } = S.character, garments = await Garments.put({ root, parser, renderer });
  if (own !== turn) return garments.dispose(), false;
  return (S.garments = garments), true;
}
function close() {
  leave();
  unshade();
  S.garments.dispose();
  S.hand?.dispose(), plate.stop(), S.retarget?.dispose(), S.cups?.dispose(), S.brush?.dispose(), (S.cups = S.brush = S.ink.at = null);
  if (S.actor) S.actor.dispose(); else S.character?.root.removeFromParent();
  Object.assign(S, { actor: null, character: null, hand: null, body: null, limbs: null, retarget: null }), ($("bake").hidden = $("weights").hidden = true);
}
function chestNormals({ source: { geometry: { attributes: { normal: n } } }, back }) { // with the inverse transpose, which is back's transpose
  const out = new Float32Array(3 * n.count), v = new THREE.Vector3();
  for (let i = 0; i < n.count; i++) { const M = back(i), x = n.getX(i), y = n.getY(i), z = n.getZ(i); v.set(...[0, 1, 2].map(c => M[0][c] * x + M[1][c] * y + M[2][c] * z)).normalize().toArray(out, 3 * i); }
  return out;
}
async function torso(m) { // the baked body that comes with a model, to look at without a file of one's own
  const own = turn, { baked } = m.torso;
  try { const b = await get(`../models/${baked}`); if (own === turn) await open(b, baked, null, { torso: m }); } catch (e) { console.error(e), own === turn && say(() => `${baked}: ${e.message}`, true); }
}
async function local(url) { // a file of characters/
  const own = ++turn;
  say(() => t("opening"));
  try { const b = await get(url); if (own === turn) await open(b, name(url), null, { mesh: url }); } catch (e) { console.error(e), own === turn && say(problem(name(url), e), true); }
}
const file = (id, then) => $(id).addEventListener("change", async () => { const f = $(id).files[0]; if (f) await then(f); $(id).value = ""; });
file("file", async f => open(await f.arrayBuffer(), f.name));
file("pkg", async f => { try { open(S.buffer, S.name, readPackage(await f.arrayBuffer()), { torso: S.torso, mesh: S.mesh }); } catch (e) { say(() => `${f.name}: ${e.message}`, true); } });
addEventListener("dragover", e => e.preventDefault());
addEventListener("drop", async e => { e.preventDefault(); const f = e.dataTransfer.files[0]; if (f && /\.vrma$/i.test(f.name)) mine(f); else if (f && /\.(glb|vrm)$/i.test(f.name)) open(await f.arrayBuffer(), f.name); });
$("bake").addEventListener("click", async () => {
  await put("baker", S.name, new Blob([S.buffer]));
  if (!window.open("../baker/?from=viewer", "_blank")) say(() => t("popup"), true);
});

// ---- animations of the user: the files of animations/ (sets.js), or one opened by hand ----
let asked = 0; // which choice is the last one
const name = url => decodeURIComponent(url.split("/").at(-1)), problem = (n, e) => () => `${n}: ${e.kind ? t(`bad_${e.kind}`) : e.message}`;
async function play(at) { // a file's address, "mine" or ""
  const own = ++asked;
  if (at !== "mine") try { localStorage.setItem(KEY, at); } catch {}
  try {
    const clips = !at ? [] : at === "mine" ? S.mine.clips : await readClips(await get(at), name(at));
    if (own !== asked) return;
    Object.assign(S, { at, clips }), fix(), use(clips[0] ?? null);
  } catch (e) {
    if (own !== asked) return;
    console.error(e), Object.assign(S, { at, clips: [] }), use(null), (S.clipNote = problem(name(at), e)), panel();
  }
}
async function mine(f) {
  const own = ++asked;
  try {
    const clips = await readClips(await f.arrayBuffer(), f.name);
    if (own === asked) (S.mine = { name: f.name, clips }), await play("mine");
  } catch (e) { console.error(e), (S.clipNote = problem(f.name, e)), panel(); }
}
file("clip", mine);
const fixes = () => { const k = S.at.slice(0, S.at.lastIndexOf("/") + 1) || S.at; return S.fixes.get(k) ?? S.fixes.set(k, new Map()).get(k); }; // corrected bones, kept for the files of the same folder
function fix() {
  const rig = S.clips[0]?.rig;
  if (rig && S.at !== "mine") for (const [k, n] of fixes()) { let node = null; rig.body.root.traverse(o => { if (n && !o.isMesh && (o.userData.name ?? o.name) === n) node ??= o; }); if (node || !n) rig.body = rig.body.with(k, node); }
}
function use(clip) { (S.clip = clip), act(), panel(); }
const go = () => ((S.still = false), act()); // S.still: a file is being opened. Its rest pose is read from the bones, so nothing may move them before that
function act() { // the clip on the character; without one it stands as it is in its file
  S.retarget?.dispose(), Object.assign(S, { retarget: null, clipNote: null }), restart();
  if (!S.clip || !S.body || S.still || S.ink.on) return;
  const { body: from } = S.clip.rig, lacks = !S.body.complete ? "mesh" : !from.complete ? "clip" : null;
  if (lacks) return void (S.clipNote = () => t(`lacks_${lacks}`));
  S.body.root.updateWorldMatrix(true, true), (S.retarget = new Retarget(S.clip, S.body));
}
function rig(label, body, set) { // which bone is which part, to be corrected
  const box = document.createElement("details"), head = document.createElement("summary"), names = [];
  (head.textContent = t(label)), (box.open = !body.complete || S.rigOpen === label), box.append(head), box.addEventListener("toggle", () => box.isConnected && (S.rigOpen = box.open ? label : S.rigOpen === label ? null : S.rigOpen));
  body.root.traverse(o => !o.isMesh && o.name && names.push(o));
  for (const k of MAIN) {
    const l = document.createElement("label"), s = document.createElement("select"), [part, side] = k.split("_");
    (l.className = "bone"), s.append(new Option("—", ""), ...names.map(o => new Option(o.userData.name ?? o.name, o.uuid, false, body.nodes.get(k) === o)));
    s.addEventListener("change", () => { const o = names.find(o => o.uuid === s.value); S.retarget?.dispose(), (S.retarget = null), set(body.with(k, o), k, o ? o.userData.name ?? o.name : ""), act(), panel(); });
    l.append(Object.assign(document.createElement("span"), { textContent: `${side ? `${t(side)} ` : ""}${t(`part_${part}`)}` }), s), box.append(l);
  }
  return box;
}

// ---- the shader ----
let shades = 0, waiting = false, making = Promise.resolve(); // which choice is the last one; waiting: nothing is drawn while a shader is being made, one at a time
function unshade() {
  S.cups?.dispose(), (S.cups = null); // a shader must not take its mesh for one of the character's
  shades++, S.shading?.stop(), (S.shading = S.shaderNote = null), (waiting = false);
}
async function shade(url = S.shader) { // "": the materials of the file
  unshade(), (S.shader = url), (waiting = true);
  const own = shades, { character } = S, before = making;
  let done;
  (making = new Promise(r => (done = r))), await before;
  if (own === shades && url && character) try {
    const made = await Shading.start(url, { root: character.root, parser: character.parser, scene, camera, renderer, layers: S.layers });
    if (own === shades) (S.shading = made), S.garments.shaded(); else made.stop();
  } catch (e) { console.error(e), own === shades && (S.shaderNote = () => t("noShader", e.message)); }
  done();
  if (own === shades) (waiting = false), panel();
}
function shaded(dt) {
  if (waiting) return;
  if (!S.shading) return renderer.render(scene, camera);
  try { S.shading.draw(dt); } catch (e) { console.error(e), unshade(), renderer.setRenderTarget(null), (S.shaderNote = () => t("noShader", e.message)), panel(); }
}

// ---- the camera ----
function look(whole) {
  if (!S.character) return;
  const e = S.frame.elements, up = new THREE.Vector3(e[0], e[1], e[2]), front = new THREE.Vector3(e[4], e[5], e[6]), left = new THREE.Vector3(e[8], e[9], e[10]), to = new THREE.Vector3().setFromMatrixPosition(S.frame).addScaledVector(front, 0.04);
  let far = 1.37 * eye.reach;
  if (whole) {
    const box = new THREE.Box3().setFromObject(S.character.root, true), size = box.getSize(new THREE.Vector3()), { clientWidth: w, clientHeight: h } = canvas.parentElement;
    (far = (Math.max(size.y, (Math.max(size.x, size.z) * h) / w) * 0.58) / Math.tan((camera.fov * Math.PI) / 360) + Math.min(size.x, size.z) / 2), box.getCenter(to);
  }
  camera.position.copy(to).addScaledVector(front, 0.915 * far).addScaledVector(left, 0.4 * far).addScaledVector(up, 0.09 * far), orbit.target.copy(to), whole ? (eye.last = null) : eye.centre(chest()), orbit.update();
}
$("whole").addEventListener("click", () => look(true)), $("near").addEventListener("click", () => look(false));

// ---- the pointer ----
const ray = new THREE.Raycaster();
let pull = null; // the plate held by the pointer
function point(e) {
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), camera);
}
const onPlate = e => S.tool === "wall" && plate.mesh.visible && (point(e), ray.intersectObject(plate.mesh, false).length > 0);
function skin(e) { // what the pointer meets of the meshes that move, at rest in the chest's frame
  point(e);
  const own = new THREE.Raycaster();
  own.ray.copy(ray.ray).applyMatrix4(S.actor.chest.matrixWorld.clone().invert());
  return own.intersectObjects(S.hand.parts.map(p => p.mesh), false)[0];
}
const onSkin = e => S.tool === "touch" && !!S.hand && (!!skin(e) || ray.intersectObject(S.hand.mesh, true).length > 0);
const inking = () => S.ink.on && S.on && !!S.brush;
function paint(on) { // painting is a mode of its own: only the brush on the panel, the character as it stands in its file, in a bra. Then all as before
  if (!on) leave(); else (S.ink.was = { time: S.time, bra: S.bra.on }), (S.ink.on = S.bra.on = true);
  const { time } = S;
  S.brush.ring.visible = false, act(), (S.time = time), pick("none"), ($("pages").scrollTop = 0);
}
function leave() {
  const { was } = S.ink;
  if (was) (S.ink.on = false), (S.ink.was = null), (S.time = was.time), (S.bra.on = was.bra);
}
function stroke(e, first = false) { // dabs along the way, a quarter of the brush apart. -> is it on a breast?
  const { ink, brush } = S, h = skin(e), { share } = S.hand.parts.find(p => p.mesh === h?.object) ?? {};
  if (!(brush.ring.visible = !!h && [h.face.a, h.face.b, h.face.c].some(v => share[v] > 0))) return false;
  const n = h.face.normal.clone(), p = h.point.toArray();
  if (n.dot(ray.ray.direction.clone().transformDirection(S.actor.chest.matrixWorld.clone().invert())) > 0) n.negate(); // the side that is seen
  brush.aim(p, n.toArray(), ink.radius);
  if (first) brush.begin(); else if (!ink.at || Math.hypot(...p.map((v, i) => v - ink.at[i])) < ink.radius / 4) return true;
  brush.dab(p, n.toArray(), ink), (ink.at = p);
  return true;
}
canvas.addEventListener("pointerdown", e => {
  if (onPlate(e)) (pull = { at: [e.clientX, e.clientY], from: plate.depthMm, per: plate.perPixel(S.actor.chest, camera, canvas.clientWidth, canvas.clientHeight) }), (canvas.style.cursor = "grabbing");
  else if (inking() && e.isPrimary && !e.button && stroke(e, true)) ;
  else if (onSkin(e)) S.hand.aim(ray.ray, S.actor.chest.matrixWorld), (S.hand.held = true);
  else return;
  (orbit.enabled = false), canvas.setPointerCapture(e.pointerId);
}, true);
canvas.addEventListener("pointermove", e => {
  if (pull) return (plate.depthMm = Math.round(Math.min(Math.max(pull.from + (e.clientX - pull.at[0]) * pull.per[0] + (e.clientY - pull.at[1]) * pull.per[1], 0), plate.deepest))), void depth();
  if (inking() && e.isPrimary && (S.ink.at || !e.buttons)) return void stroke(e);
  if (S.tool === "touch" && S.hand && (S.hand.held || !e.buttons)) point(e), S.hand.aim(ray.ray, S.actor.chest.matrixWorld);
  if (!e.buttons) canvas.style.cursor = onPlate(e) ? "grab" : "";
});
for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, () => (S.ink.at && ((S.ink.at = null), panel()), (pull = null), S.hand && (S.hand.held = false), (canvas.style.cursor = ""), (orbit.enabled = true)));

canvas.addEventListener("pointerleave", () => S.brush && (S.brush.ring.visible = false));

// ---- the panel ----
function say(note, bad = false) { (S.note = note), (S.bad = bad), panel(); }
const radios = (id, names, now, set, off = () => false) => radiosOf($(id), id, names.map(n => [n, t(`${id}_${n}`), off(n)]), now, set);
const narrow = matchMedia("(max-width: 760px)"); // as in page/style.css: the panel is under the stage
narrow.addEventListener("change", () => panel());
function pages(can) { // can: which of the tabs there is something for
  if (S.page ? !can[S.page] : !narrow.matches) S.page = "mesh";
  const now = inking() ? "mlbd" : S.page, bad = { mesh: S.bad, motion: S.clipNote, shading: S.shaderNote };
  (document.body.dataset.page = now ?? ""), ($("tabs").hidden = inking()), ($("play").hidden = inking());
  if ($("dock").contains($("play")) === narrow.matches) narrow.matches ? $("clipNote").before($("play")) : $("dock").append($("play")); // the player: under the character, on a narrow screen with the animations
  document.querySelectorAll("#tabs button").forEach(b => { const k = b.dataset.page; (b.disabled = !can[k]), (b.ariaExpanded = `${k === now}`), b.classList.toggle("bad", !!bad[k] && k !== now); });
  document.querySelectorAll("#sheet > div").forEach(e => (e.hidden = e.dataset.page !== now));
}
$("tabs").addEventListener("click", e => { const { page } = e.target.dataset; if (page) (S.page = S.page === page && narrow.matches ? null : page), panel(); });
function restart() { (S.time = 0), (S.held = false), S.actor?.breast.reset(); }
function pick(tool) { (S.tool = tool), plate.stop(), S.hand?.stop(), panel(); }
function depth() { $("depth").replaceChildren(...(S.tool === "wall" ? [slider(t("depth"), [0, plate.deepest, 1], plate.depthMm, v => (plate.depthMm = v), v => `${v} mm`)] : [])); }
const thick = v => (v < 1e6 ? `${Math.round(v / 1e3)} kPa/m` : `${(v / 1e6).toFixed(1)} MPa/m`);
function press() { // on a log scale: the slider holds the power of ten
  $("press").replaceChildren(...(S.tool === "none" ? [] : [slider(t("stiff"), [4.6, 6.7, 0.02], Math.log10(S.finger.stiff), v => (S.finger.stiff = 10 ** v), v => thick(10 ** v))]));
}
function limbs() { // the character's own arms press too
  const { actor, arms, limbs } = S;
  $("arms").replaceChildren(...(actor?.contact && limbs?.list.length ? [check(t("arms"), arms.on, v => ((arms.on = v), panel())), ...(arms.on ? [slider(t("arm_stiff"), [4.6, 5.7, 0.02], Math.log10(arms.stiff), v => (arms.stiff = 10 ** v), v => thick(10 ** v))] : [])] : []));
}
function panel() {
  const { actor, bra, lag } = S, there = { file: !!S.character, breast: !!actor, garment: !!S.garments.list.length };
  if (S.tool !== "none" && actor && !actor.contact) S.tool = "none";
  document.querySelectorAll("#pages section").forEach(e => (e.hidden = e.id === "inkPage" ? !inking() : inking() || !there[e.dataset.on])), ($("empty").hidden = !!S.name), ($("worn").hidden = !there.garment);
  pages({ mesh: true, motion: there.file, shading: there.file, mlbd: there.breast });
  $("ink").replaceChildren(...(inking() ? inks() : []));
  const own = S.torso || S.mesh ? null : S.name;
  $("fileName").textContent = own || t("open"), $("fileName").parentElement.classList.toggle("on", !!own);
  $("torsos").replaceChildren(...S.torsos.map(m => {
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: m.trial ? `${t("torso")} (${m.name})` : t("torso"), ariaPressed: `${S.torso === m}` });
    return b.addEventListener("click", () => torso(m)), b;
  }));
  const files = S.meshes.flatMap(s => s.files.map(f => [f.url, `${s.name && `${s.name}/`}${f.name.replace(/\.\w+$/, "")}`]));
  $("local").replaceChildren(...(files.length ? [options(t("local"), [...(S.mesh ? [] : [["", t("local")]]), ...files], S.mesh, url => url && local(url))] : []));
  ($("note").textContent = S.note?.() ?? ""), $("note").classList.toggle("bad", S.bad);
  ["whole", "near"].forEach(k => ($(k).hidden = !S.character));
  $("ride").replaceChildren(...(actor ? [check(t("ride"), eye.ride, v => ((eye.ride = v), eye.centre(chest())))] : []));
  picker();
  ($("clipName").textContent = S.at === "mine" ? S.mine.name : t("openClip")), $("clipName").parentElement.classList.toggle("on", S.at === "mine");
  ($("clipNote").textContent = S.clipNote?.() ?? ""), $("clipNote").classList.toggle("bad", !!S.clipNote);
  $("rigs").replaceChildren(...(S.clip && S.body ? [rig("rig_clip", S.clip.rig.body, (b, k, name) => ((S.clip.rig.body = b), fixes().set(k, name))), rig("rig_mesh", S.body, b => ((S.body = b), S.limbs && (S.limbs = new Arms(b, S.character.meshes))))] : []));
  $("play").replaceChildren(...(S.retarget ? [check(t("playing"), S.playing, v => ((S.playing = v), (S.held = false))), timeline(), slider(t("rate"), [0.1, 1, 0.05], S.rate, v => (S.rate = v), v => `${v.toFixed(2)}×`)] : []));
  $("shaders").replaceChildren(options(t("shading"), [["", t("plain")], ...S.shaders.map(s => [s.url, s.name])], S.shader, url => { try { localStorage.setItem(SHADER, url); } catch {} shade(url); }));
  $("lens").replaceChildren(slider(t("fov"), FOVS, eye.fov, v => (eye.fov = v), v => `${v}°`));
  ($("shaderNote").textContent = S.shaderNote?.() ?? ""), $("shaderNote").classList.toggle("bad", !!S.shaderNote);
  $("garments").replaceChildren(...S.garments.list.flatMap(g => [check(g.name, g.on, v => (g.wear(v), panel())), ...(g.on ? (g.controls ?? []).map(control) : [])]));
  $("controls").replaceChildren(...(S.shading?.controls ?? []).map(control));
  radios("contact", ["none", "wall", "touch"], S.tool, pick, n => n !== "none" && !actor?.contact);
  ($("hint").textContent = S.character ? t("hint") : ""), depth(), press(), limbs();
  if (actor) {
    const { pkg } = actor.breast, { lifts } = pkg.man.bra, any = !!pkg.man.shape, holds = ["hold", "press"].map(k => slider(t(k), [0, 30, 1], bra[k], v => (bra[k] = v), v => `${v} kPa/m`));
    const worn = () => holds.forEach(l => (l.querySelector("input").disabled = !bra.on)); // a lift of 0: no bra, so nothing holds or presses
    const most = () => (any ? carries(pkg, share(pkg, bra.shape)) : Infinity); // a small cup carries less
    const lift = choice(t("lift"), [0, ...lifts], bra.on ? bra.lift : 0, v => ((bra.on = v > 0), v && (bra.lift = S.lift = v), worn()), v => `${v} %`, v => v <= most());
    const fit = () => ((bra.lift = Math.max(...lifts.filter(v => v <= Math.min(S.lift, most())))), lift.renew(bra.on ? bra.lift : 0)); // the lift set by hand comes back with a larger cup
    worn();
    $("breast").replaceChildren(check(t("on"), S.on, v => ((S.on = v), pick("none"), actor.enable(v), panel())),
      ...(S.on ? [lift, ...holds, ...(any ? cups(fit) : []), ...(S.brush ? painted() : []),
        ...feel(), check(t("lag"), lag.on, v => ((lag.on = v), delay(true), panel())), ...(lag.on ? delays() : []), check(t("net"), S.net, v => (S.net = v))] : []));
  }
  const license = actor?.about.license;
  $("license").textContent = license ? (license === "private" ? t("unshared") : t("license", license)) : "";
}
const clock = v => `${v.toFixed(2)} / ${S.retarget.length.toFixed(2)} s`;
function timeline() { // the time in the clip, and a frame back and on
  const { retarget: r, clip } = S, keys = Math.max(...clip.clip.tracks.map(k => k.times.length)), own = r.length / (keys - 1), one = own > 0.008 && own < 0.1 ? own : 1 / 30; // a clip of few keys: 30 frames a second
  const box = document.createElement("div"), bar = slider(t("time"), [0, r.length, 0.001], S.time, v => (halt(), (S.time = v), stand(v), S.actor?.breast.reset(), S.actor?.update(0)), clock), i = bar.querySelector("input");
  const go = by => { halt(), (S.time = Math.min(Math.max((Math.round(S.time / one) + by) * one, 0), r.length)), by < 0 ? arrive() : (stand(S.time), S.actor?.update(one)), tick(); };
  i.addEventListener("change", arrive);
  const row = Object.assign(document.createElement("div"), { className: "row frames" });
  return row.append(button("back", () => go(-1)), button("next", () => go(1))), box.append(bar, row), (S.bar = { i, o: bar.querySelector("output") }), box;
}
const stand = time => (S.retarget.pose(time), S.garments.pose());
function halt() { (S.playing = false), (S.held = true), ($("play").querySelector(".check input").checked = false); }
function arrive() { // the breasts as they get to this time: the second before it once more
  const { retarget: r, actor, time } = S, n = 60, dt = 1 / 60, at = k => time - (n - k) * dt;
  if (!r) return;
  if (actor) { actor.breast.reset(); for (let k = 0; k < n; k++) { const s = at(k); if (s < 0 && r.jumps) continue; stand(((s % r.length) + r.length) % r.length), actor.update(dt); } }
  stand(time), actor?.update(dt);
}
function tick() { const { bar, time } = S; if (bar?.i.isConnected && S.retarget) (bar.i.value = time), (bar.o.textContent = clock(time)); }
for (const k of ["breast", "contact", "arms"]) $(k).addEventListener("input", () => (S.held = false)); // a change is to be seen
function cups(lift) { // the shape of the bra, where the model takes any. Each slider goes as far as the others let it (runtime/shape.js)
  const { bra } = S, { pkg } = S.actor.breast, units = { angle: "°", tilt: "°" }, steps = { up: 0.5, gather: 0.5 };
  const all = Object.entries({ ...pkg.man.shape.range, lining: LINING }).map(([k, [lo, hi]]) => slider(t(`cup_${k}`), [lo, hi, steps[k] ?? 1], bra.shape[k], v => {
    (bra.shape = { ...bra.shape, [k]: v }), all.forEach(l => l.renew()), lift();
  }, v => `${v}${units[k] ?? " mm"}`, k === "lining" ? () => true : v => fits(pkg, { ...bra.shape, [k]: v })));
  const box = Object.assign(document.createElement("details"), { open: S.cupOpen });
  box.append(Object.assign(document.createElement("summary"), { textContent: t("cup") }), ...all), box.addEventListener("toggle", () => (S.cupOpen = box.open));
  return [box, check(t("cup_view"), S.cupView, v => (S.cupView = v))];
}
function painted() { // where it is painted the skin moves less (runtime/steady.js)
  const { steady } = S;
  return [...(S.actor.steady.any ? [slider(t("steady"), [0, 1, 0.05], steady.scale, v => (steady.scale = v), v => `${v.toFixed(2)}×`)] : []), button("ink", () => paint(true))];
}
function button(k, run, off = false) { const b = Object.assign(document.createElement("button"), { type: "button", textContent: t(k), disabled: off }); return b.addEventListener("click", run), b; }
function inks() { // what is to move less, by hand (src/brush.js)
  const { ink, brush } = S, row = (...l) => { const e = Object.assign(document.createElement("div"), { className: "row" }); return e.append(...l), e; };
  const modes = Object.assign(document.createElement("div"), { className: "tools" });
  radiosOf(modes, "inkMode", ["more", "less"].map(k => [k, t(`ink_${k}`)]), ink.mode, k => (ink.mode = k));
  return [modes, slider(t("ink_size"), [0.005, 0.06, 0.001], ink.radius, v => (ink.radius = v), mm), slider(t("ink_strength"), [0.1, 1, 0.05], ink.strength, v => (ink.strength = v), v => `${Math.round(100 * v)} %`),
    row(check(t("ink_both"), ink.both, v => (ink.both = v)), check(t("ink_look"), ink.look, v => (ink.look = v))),
    row(button("ink_undo", () => (brush.undo(), panel()), !brush.past.length), button("ink_cup", () => (brush.cup(), panel())), button("ink_clear", () => (brush.clear(), panel())), button("ink_save", save)), Object.assign(button("ink_done", () => paint(false)), { className: "main" })];
}
function save() { // the file as it was opened, with what is painted
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([S.actor.painted(S.buffer)], { type: "model/gltf-binary" })), download: S.name });
  a.click(), setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
}
function feel() { // how the breasts take the motion: the inertia's scale, their own time, the playback rate as the motion's own
  const { feel: f } = S, times = v => `${v.toFixed(2)}×`;
  return [slider(t("feel_gain"), [0, 1.5, 0.05], f.gain, v => (f.gain = v), times), slider(t("feel_slow"), [0.3, 1, 0.05], f.slow, v => (f.slow = v), times),
    check(t("feel_real"), f.real, v => ((f.real = v), S.actor.breast.reset()))];
}
function delay(again) { Object.assign(S.actor.breast.lag.p, S.lag), again && S.actor.breast.reset(); } // again: from rest, after a change of the filter
function delays() { // everything the delay layer can be set to, folded until opened
  const { lag, lagView: view } = S, two = v => v.toFixed(2), one = (k, range, show) => slider(t(`lag_${k}`), range, lag[k], v => ((lag[k] = v), delay(true)), show);
  const box = Object.assign(document.createElement("details"), { open: view.open }), head = Object.assign(document.createElement("summary"), { textContent: t("lag_set") });
  const axis = (list, i, name) => slider(t(`lag_${name}`), [0, 1.5, 0.05], lag[list][i], v => ((lag[list] = lag[list].with(i, v)), delay(false)), two);
  box.append(head, one("hz", [1, 6, 0.1], v => `${v.toFixed(1)} Hz`), one("zeta", [0.2, 1.5, 0.05], two), one("trav", [0, 2, 0.05], v => `${v.toFixed(2)} Hz`), one("mix", [0, 1, 0.05], two),
    axis("axes", 0, "up"), axis("axes", 1, "front"), axis("axes", 2, "side"), axis("rotAxes", 2, "nod"), axis("rotAxes", 0, "twist"), axis("rotAxes", 1, "roll"),
    check(t("lag_view"), view.on, v => ((view.on = v), panel())), ...(view.on ? [slider(t("lag_times"), [1, 10, 0.5], view.times, v => (view.times = v), v => `${v.toFixed(1)}×`)] : []));
  return box.addEventListener("toggle", () => (view.open = box.open)), [box];
}
function options(label, list, now, set) { // [[value, text]]
  const s = Object.assign(document.createElement("select"), { ariaLabel: label });
  s.append(...list.map(([v, text]) => new Option(text, v, false, v === now))), s.addEventListener("change", () => set(s.value));
  return s;
}
function control(c) { // a setting of the shader
  const set = v => ((c.value = v), c.set(v));
  if (c.color) { // "#rrggbb"
    const l = document.createElement("label"), i = Object.assign(document.createElement("input"), { type: "color", value: c.value });
    return i.addEventListener("input", () => set(i.value)), (l.className = "check"), l.append(i, c.label), l;
  }
  return c.range ? slider(c.label, c.range, c.value, set, c.show ?? (v => `${+v.toFixed(3)}`)) : c.options ? options(c.label, c.options, c.value, set) : check(c.label, c.value, set);
}
function picker() { // the set, the search, the file; the clip where a file has more than one
  const { sets, set, at } = S, rows = [], find = $("pick").querySelector("input") ?? Object.assign(document.createElement("input"), { type: "search" });
  if (sets.length > 1) rows.push(options(t("sets"), sets.map((s, i) => [`${i}`, `${s.name || t("noFolder")} (${s.files.length})`]), `${sets.indexOf(set)}`, i => ((S.set = sets[i]), panel())));
  if (sets.length) (find.placeholder = find.ariaLabel = t("find")), (find.oninput = () => ((S.find = find.value), panel())), rows.push(find);
  if (sets.length || S.mine) {
    const word = S.find.trim().toLowerCase(), found = set?.files.filter(f => f.url === at || f.name.toLowerCase().includes(word)) ?? [], shown = found.some(f => f.url === at);
    const own = at && at !== "mine" && !shown ? [[at, name(at)]] : []; // playing, but of another set
    rows.push(options(t("motion"), [["", t("still")], ...(S.mine ? [["mine", t("mine", S.mine.name)]] : []), ...own, ...found.map(f => [f.url, f.name])], at, play));
  }
  if (S.clips.length > 1) rows.push(options(t("motion"), S.clips.map((c, i) => [`${i}`, c.name]), `${S.clips.indexOf(S.clip)}`, i => use(S.clips[i])));
  const typing = document.activeElement === find;
  if (rows.length !== $("pick").children.length || rows.some(r => r !== find)) $("pick").replaceChildren(...rows);
  if (typing) find.focus();
}
function words() { panel(); }

// ---- a frame ----
let before = performance.now();
function frame(now) {
  const dt = Math.min(Math.max(now - before, 0) / 1000, 0.1) * S.rate, { clientWidth: w, clientHeight: h } = canvas.parentElement, size = renderer.getSize(new THREE.Vector2());
  before = now;
  if (size.x !== w || size.y !== h) renderer.setSize(w, h, false), (camera.aspect = w / h), camera.updateProjectionMatrix();
  const { actor } = S;
  if (S.character) step(dt);
  if (actor) {
    if (S.tool === "wall") plate.move(dt);
    if (S.tool === "touch") S.hand.move(dt);
    S.steady.off = inking(); // it stands still
    actor.breast.watched = S.net && S.on && !inking();
    Object.assign(actor.breast, { gain: S.feel.gain, slow: S.feel.slow, speed: S.feel.real ? S.rate : 1 });
    if (!S.held) actor.update(dt);
    netView.draw(actor.breast.seen, actor.breast.pkg, dt);
    const heat = inking() && S.ink.look;
    if ((heat || (S.cupView && S.on && actor.breast.pkg.man.shape)) && !waiting) S.cups ??= new CupView(actor.parts, actor.breast.pkg);
    if (heat) S.cups?.show(actor.steady.parts); else S.cups?.update(actor.breast.worn, S.cupView && S.on);
    if ((lagView.lines.visible = S.on && S.lag.on && S.lagView.on && !inking())) lagView.update(actor.breast, S.lagView.times);
  }
  S.garments.update(), netView.show(!!S.actor && S.net && S.on && !inking()), eye.follow(chest()), orbit.update(), shaded(dt);
}
function step(dt) { // the character's motion
  const { retarget: r } = S;
  if (!r) return S.garments.pose();
  if (S.playing) (S.time += dt), tick();
  if (S.time > r.length) { if (r.jumps) restart(); else S.time %= r.length; }
  stand(S.time);
}
L.write(), panel(), renderer.setAnimationLoop(frame);
window.mlbd = { S, open, mine, play, shade, frame, renderer, scene, camera, orbit, eye, plate, lagView, netView };
readSets("characters", /\.(glb|vrm)$/i).then(sets => ((S.meshes = sets), panel()));
readSets("animations", /\.(vrma|glb)$/i).then(sets => { // the last one played, or the first that sounds like standing
  Object.assign(S, { sets, set: sets[0] ?? null });
  const files = sets.flatMap(s => s.files), last = localStorage.getItem(KEY), f = last === "" ? null : files.find(f => f.url === last) ?? files.find(f => /idle_?loop/i.test(f.name)) ?? files.find(f => /idle|stand/i.test(f.name)) ?? files[0];
  if (f && !S.at) (S.set = sets.find(s => s.files.includes(f))), play(f.url); else panel();
});
models.then(list => ((S.torsos = list.filter(m => m.torso?.baked && !m.trial)), panel())).catch(e => console.error(e));
S.shaders = await readShaders();
if (S.shaders.some(s => s.url === localStorage.getItem(SHADER))) S.shader = localStorage.getItem(SHADER);
panel();
const sent = new URLSearchParams(location.search).get("from") === "baker" ? await take("viewer").catch(() => null) : null;
if (sent) open(await sent.blob.arrayBuffer(), sent.name);
