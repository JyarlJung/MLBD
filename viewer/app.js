import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { check, choice, language, slider } from "../page/ui.js";
import { Actor, openCharacter } from "../runtime/actor.js";
import { braSettings } from "../runtime/breast.js";
import { readSkin } from "../runtime/gpu.js";
import { modelOf, readModels } from "../runtime/models.js";
import { put, take } from "../runtime/handoff.js";
import { readPackage } from "../runtime/package.js";
import { Touch } from "../runtime/touch.js";
import { readClips } from "./src/clips.js";
import { MAIN, readHumanoid } from "./src/humanoid.js";
import { LagView } from "./src/lagview.js";
import { nearestLayers } from "./src/layers.js";
import { NetView } from "./src/netview.js";
import { DEEPEST, Plate } from "./src/plate.js";
import { Retarget } from "./src/retarget.js";
import { readSets } from "./src/sets.js";
import { Shading, readShaders } from "./src/shading.js";
import { TEXT } from "./text.js";

const $ = id => document.getElementById(id), L = language(TEXT, words), { t } = L;
const LAG = { on: true, hz: 2.5, zeta: 0.5, trav: 1, mix: 0.5, axes: [1, 0, 0], rotAxes: [0, 0, 0] }, KEY = "mlbd-animation", SHADER = "mlbd-shader"; // LAG: DelayLayer.p
const S = { torsos: [], torso: null, playing: true, time: 0, rate: 1, tool: "none", bra: braSettings(), lag: { ...LAG }, lagView: { on: false, times: 3, open: false }, finger: { sizeMm: 25, depthMm: 30, stiff: 5e5 }, on: true, net: true, note: null,
  sets: [], set: null, find: "", at: "", mine: null, clips: [], clip: null, clipNote: null, fixes: new Map(),
  shaders: [], shader: "", shading: null, shaderNote: null }; // at: the playing file's address, "mine" (the opened file) or "" (the pose at rest)

// ---- scene ----
const renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true, alpha: true, stencil: true }), canvas = renderer.domElement;
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(28, 1, 0.01, 50), orbit = new OrbitControls(camera, canvas), plate = new Plate(), lagView = new LagView(), netView = new NetView($("net"));
const sun = new THREE.DirectionalLight(0xffffff, 2.4); // goes with the camera
sun.position.set(-0.7, 0.9, 1), camera.add(sun, sun.target), scene.add(camera, new THREE.HemisphereLight(0xffffff, 0x8a929c, 1.3));
orbit.enableDamping = true;

const get = async (url, type = "arrayBuffer") => { const r = await fetch(url); if (!r.ok) throw new Error(`${url} ${r.status}`); return r[type](); };
const models = readModels(), loaded = new Map();
async function builtin(about) { // the built-in model the file was baked with, else the usual one -> { pkg, skin }, each read once
  const list = await models, { url } = modelOf(list, about) ?? list[0];
  if (!loaded.has(url)) loaded.set(url, { pkg: get(url).then(readPackage), skin: readSkin(url).catch(e => (console.error(e), null)) });
  const { pkg, skin } = loaded.get(url);
  try { return { pkg: await pkg, skin: await skin }; } catch (e) { loaded.delete(url); throw e; }
}

// ---- a file ----
let turn = 0; // which opening is the last one
async function open(buffer, name, pkg = null, torso = null) { // torso: of S.torsos, where it is that one's
  const own = ++turn;
  close(), Object.assign(S, { name, buffer, torso, time: 0 }), say(() => t("opening"));
  try {
    const opened = await openCharacter(buffer), { character, about } = opened;
    if (own !== turn) return;
    S.character = character;
    try { S.frame = character.frame(character.guess); } catch { S.frame = new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0)); }
    scene.add(character.root), (S.layers = nearestLayers(character.root)), look(true);
    S.body = await readHumanoid(character.root, character.parser);
    if (own !== turn) return;
    act();
    if (!about) return say(() => t("bare")), ($("bake").hidden = false), void shade();
    const known = await builtin(about).catch(e => { if (pkg) return { skin: null }; throw e; });
    pkg ??= known.pkg;
    const actor = await Actor.create(opened, pkg, known.skin, S.bra);
    if (own !== turn) return actor.dispose();
    Object.assign(S, { actor, frame: actor.frame }), Object.assign(S.bra, pkg.man.bra.worn), Object.assign(actor.breast.lag.p, S.lag);
    S.hand = new Touch(actor.parts.map((p, i) => ({ position: Float32Array.from(p.p), normal: chestNormals(p), index: p.triangles, share: actor.share[i] })), S.finger);
    lagView.on(S.hand.parts), actor.chest.add(S.hand.mesh, plate.mesh, lagView.lines), scene.add(actor.chest), actor.enable(S.on);
    actor.breast.colliders = () => { if (S.tool === "wall") plate.collide(actor.breast, actor.turn, S.finger.stiff); if (S.tool === "touch") S.hand.collide(actor.breast); };
    await shade();
    if (own !== turn) return;
    look(false), say(() => [t("moving", actor.vertices), actor.host?.missed > 0.1 * actor.host?.skin.N ? t("missed") : "", actor.contact || actor.fault ? "" : t("noGpu"), actor.fault ? trouble(actor.fault) : ""].filter(Boolean).join(" "), !!actor.fault);
  } catch (e) {
    if (own !== turn) return;
    console.error(e), say(() => (TEXT.en[`bad_${e.kind}`] ? t(`bad_${e.kind}`, e.about?.model) : `${name}: ${e.message}`), true);
    if (e.kind === "model") $("weights").hidden = false;
  }
}
function close() {
  unshade();
  S.hand?.dispose(), plate.stop(), S.retarget?.dispose();
  if (S.actor) S.actor.dispose(); else S.character?.root.removeFromParent();
  Object.assign(S, { actor: null, character: null, hand: null, body: null, retarget: null }), ($("bake").hidden = $("weights").hidden = true);
}
function chestNormals({ source: { geometry: { attributes: { normal: n } } }, back }) { // with the inverse transpose, which is back's transpose
  const out = new Float32Array(3 * n.count), v = new THREE.Vector3();
  for (let i = 0; i < n.count; i++) { const M = back(i), x = n.getX(i), y = n.getY(i), z = n.getZ(i); v.set(...[0, 1, 2].map(c => M[0][c] * x + M[1][c] * y + M[2][c] * z)).normalize().toArray(out, 3 * i); }
  return out;
}
async function torso(m) { // the baked body that comes with a model, to look at without a file of one's own
  const own = turn, { baked } = m.torso;
  try { const b = await get(`../models/${baked}`); if (own === turn) await open(b, baked, null, m); } catch (e) { console.error(e), own === turn && say(() => `${baked}: ${e.message}`, true); }
}
const file = (id, then) => $(id).addEventListener("change", async () => { const f = $(id).files[0]; if (f) await then(f); $(id).value = ""; });
file("file", async f => open(await f.arrayBuffer(), f.name));
file("pkg", async f => { try { open(S.buffer, S.name, readPackage(await f.arrayBuffer()), S.torso); } catch (e) { say(() => `${f.name}: ${e.message}`, true); } });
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
function act() { // the clip on the character; without one it stands as it is in its file
  S.retarget?.dispose(), Object.assign(S, { retarget: null, clipNote: null }), restart();
  if (!S.clip || !S.body) return;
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
function unshade() { shades++, S.shading?.stop(), (S.shading = S.shaderNote = null), (waiting = false); }
async function shade(url = S.shader) { // "": the materials of the file
  unshade(), (S.shader = url), (waiting = true);
  const own = shades, { character } = S, before = making;
  let done;
  (making = new Promise(r => (done = r))), await before;
  if (own === shades && url && character) try {
    const made = await Shading.start(url, { root: character.root, parser: character.parser, scene, camera, renderer, layers: S.layers });
    if (own === shades) S.shading = made; else made.stop();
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
  let far = 1.37;
  if (whole) {
    const box = new THREE.Box3().setFromObject(S.character.root, true), size = box.getSize(new THREE.Vector3()), { clientWidth: w, clientHeight: h } = canvas.parentElement;
    (far = (Math.max(size.y, (Math.max(size.x, size.z) * h) / w) * 0.58) / Math.tan((camera.fov * Math.PI) / 360) + Math.min(size.x, size.z) / 2), box.getCenter(to);
  }
  camera.position.copy(to).addScaledVector(front, 0.915 * far).addScaledVector(left, 0.4 * far).addScaledVector(up, 0.09 * far), orbit.target.copy(to), orbit.update();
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
function onSkin(e) { // the breasts' skin, at rest in the chest's frame
  if (S.tool !== "touch" || !S.hand) return false;
  point(e);
  const own = new THREE.Raycaster();
  own.ray.copy(ray.ray).applyMatrix4(S.actor.chest.matrixWorld.clone().invert());
  return own.intersectObjects(S.hand.parts.map(p => p.mesh), false).length > 0 || ray.intersectObject(S.hand.mesh, true).length > 0;
}
canvas.addEventListener("pointerdown", e => {
  if (onPlate(e)) (pull = { at: [e.clientX, e.clientY], from: plate.depthMm, per: plate.perPixel(S.actor.chest, camera, canvas.clientWidth, canvas.clientHeight) }), (canvas.style.cursor = "grabbing");
  else if (onSkin(e)) S.hand.aim(ray.ray, S.actor.chest.matrixWorld), (S.hand.held = true);
  else return;
  (orbit.enabled = false), canvas.setPointerCapture(e.pointerId);
}, true);
canvas.addEventListener("pointermove", e => {
  if (pull) return (plate.depthMm = Math.round(Math.min(Math.max(pull.from + (e.clientX - pull.at[0]) * pull.per[0] + (e.clientY - pull.at[1]) * pull.per[1], 0), DEEPEST))), void depth();
  if (S.tool === "touch" && S.hand && (S.hand.held || !e.buttons)) point(e), S.hand.aim(ray.ray, S.actor.chest.matrixWorld);
  if (!e.buttons) canvas.style.cursor = onPlate(e) ? "grab" : "";
});
for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, () => ((pull = null), S.hand && (S.hand.held = false), (canvas.style.cursor = ""), (orbit.enabled = true)));

// ---- the panel ----
const trouble = e => (e.kind === "gpu" ? t("wrongGpu", `${e.gpu} / ${e.stage}`) : t("lostGpu", e.message)); // why the contact is off
function say(note, bad = false) { (S.note = note), (S.bad = bad), panel(); }
function radios(id, names, now, set, off = () => false) {
  $(id).replaceChildren(...names.map(n => {
    const l = document.createElement("label"), i = Object.assign(document.createElement("input"), { type: "radio", name: id, value: n, checked: n === now, disabled: off(n) });
    i.addEventListener("change", () => set(n));
    return l.append(i, Object.assign(document.createElement("span"), { textContent: t(`${id}_${n}`) })), l;
  }));
}
function restart() { (S.time = 0), S.actor?.breast.reset(); }
function pick(tool) { (S.tool = tool), plate.stop(), S.hand?.stop(), panel(); }
function depth() { $("depth").replaceChildren(...(S.tool === "wall" ? [slider(t("depth"), [0, DEEPEST, 1], plate.depthMm, v => (plate.depthMm = v), v => `${v} mm`)] : [])); }
const thick = v => (v < 1e6 ? `${Math.round(v / 1e3)} kPa/m` : `${(v / 1e6).toFixed(1)} MPa/m`);
function press() { // on a log scale: the slider holds the power of ten
  $("press").replaceChildren(...(S.tool === "none" ? [] : [slider(t("stiff"), [4.6, 6.7, 0.02], Math.log10(S.finger.stiff), v => (S.finger.stiff = 10 ** v), v => thick(10 ** v))]));
}
function panel() {
  const { actor, bra, lag } = S, there = { file: !!S.character, breast: !!actor };
  if (S.tool !== "none" && actor && !actor.contact) S.tool = "none";
  document.querySelectorAll("[data-on]").forEach(e => (e.hidden = !there[e.dataset.on])), ($("empty").hidden = !!S.name);
  const own = S.torso ? null : S.name;
  $("fileName").textContent = own || t("open"), $("fileName").parentElement.classList.toggle("on", !!own);
  $("torsos").replaceChildren(...S.torsos.map(m => {
    const b = Object.assign(document.createElement("button"), { type: "button", textContent: m.size ? `${t("torso")} (${t(m.size)})` : t("torso"), ariaPressed: `${S.torso === m}` });
    return b.addEventListener("click", () => torso(m)), b;
  }));
  ($("note").textContent = S.note?.() ?? ""), $("note").classList.toggle("bad", S.bad);
  ["whole", "near"].forEach(k => ($(k).hidden = !S.character));
  picker();
  ($("clipName").textContent = S.at === "mine" ? S.mine.name : t("openClip")), $("clipName").parentElement.classList.toggle("on", S.at === "mine");
  ($("clipNote").textContent = S.clipNote?.() ?? ""), $("clipNote").classList.toggle("bad", !!S.clipNote);
  $("rigs").replaceChildren(...(S.clip && S.body ? [rig("rig_clip", S.clip.rig.body, (b, k, name) => ((S.clip.rig.body = b), fixes().set(k, name))), rig("rig_mesh", S.body, b => (S.body = b))] : []));
  $("play").replaceChildren(...(S.clip ? [check(t("playing"), S.playing, v => (S.playing = v)), slider(t("rate"), [0.1, 1, 0.05], S.rate, v => (S.rate = v), v => `${v.toFixed(2)}×`)] : []));
  $("shaders").replaceChildren(options(t("shading"), [["", t("plain")], ...S.shaders.map(s => [s.url, s.name])], S.shader, url => { try { localStorage.setItem(SHADER, url); } catch {} shade(url); }));
  ($("shaderNote").textContent = S.shaderNote?.() ?? ""), $("shaderNote").classList.toggle("bad", !!S.shaderNote);
  $("controls").replaceChildren(...(S.shading?.controls ?? []).map(control));
  radios("contact", ["none", "wall", "touch"], S.tool, pick, n => n !== "none" && !actor?.contact);
  ($("hint").textContent = S.character ? t("hint") : ""), depth(), press();
  if (actor) {
    const { lifts } = actor.breast.pkg.man.bra, holds = ["hold", "press"].map(k => slider(t(k), [0, 30, 1], bra[k], v => (bra[k] = v), v => `${v} kPa/m`));
    const worn = () => holds.forEach(l => (l.querySelector("input").disabled = !bra.on)); // a lift of 0: no bra, so nothing holds or presses
    worn();
    $("breast").replaceChildren(check(t("on"), S.on, v => ((S.on = v), pick("none"), actor.enable(v), panel())),
      ...(S.on ? [choice(t("lift"), [0, ...lifts], bra.on ? bra.lift : 0, v => ((bra.on = v > 0), v && (bra.lift = v), worn()), v => `${v} %`), ...holds,
        check(t("lag"), lag.on, v => ((lag.on = v), delay(true), panel())), ...(lag.on ? delays() : []), check(t("net"), S.net, v => (S.net = v))] : []));
  }
  const license = actor?.about.license;
  $("license").textContent = license ? (license === "private" ? t("unshared") : t("license", license)) : "";
}
function delay(again) { Object.assign(S.actor.breast.lag.p, S.lag), again && S.actor.breast.reset(); } // again: from rest, after a change of the filter
function delays() { // everything the delay layer can be set to
  const { lag, lagView: view } = S, two = v => v.toFixed(2), one = (k, range, show) => slider(t(`lag_${k}`), range, lag[k], v => ((lag[k] = v), delay(true)), show);
  const axes = Object.assign(document.createElement("details"), { open: view.open }), head = Object.assign(document.createElement("summary"), { textContent: t("lag_axes") });
  const axis = (list, i, name) => slider(t(`lag_${name}`), [0, 1.5, 0.05], lag[list][i], v => ((lag[list] = lag[list].with(i, v)), delay(false)), two);
  axes.append(head, axis("axes", 0, "up"), axis("axes", 1, "front"), axis("axes", 2, "side"), axis("rotAxes", 2, "nod"), axis("rotAxes", 0, "twist"), axis("rotAxes", 1, "roll")), axes.addEventListener("toggle", () => (view.open = axes.open));
  return [one("hz", [1, 6, 0.1], v => `${v.toFixed(1)} Hz`), one("zeta", [0.2, 1.5, 0.05], two), one("trav", [0, 2, 0.05], v => `${v.toFixed(2)} Hz`), one("mix", [0, 1, 0.05], two), axes,
    check(t("lag_view"), view.on, v => ((view.on = v), panel())), ...(view.on ? [slider(t("lag_times"), [1, 10, 0.5], view.times, v => (view.times = v), v => `${v.toFixed(1)}×`)] : [])];
}
function options(label, list, now, set) { // [[value, text]]
  const s = Object.assign(document.createElement("select"), { ariaLabel: label });
  s.append(...list.map(([v, text]) => new Option(text, v, false, v === now))), s.addEventListener("change", () => set(s.value));
  return s;
}
function control(c) { // a setting of the shader
  const set = v => ((c.value = v), c.set(v));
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
let before = performance.now(), running = null; // one at a time: the GPU's answer may take longer than the screen's
const frame = now => (running ??= draw(now).catch(e => { console.error(e); if (S.actor?.breast.gpu) S.actor.breast.useGpu(null), S.actor.breast.reset(), pick("none"), say(() => trouble(e), true); }).finally(() => (running = null)));
async function draw(now) {
  const dt = Math.min(Math.max(now - before, 0) / 1000, 0.1) * S.rate, { clientWidth: w, clientHeight: h } = canvas.parentElement, size = renderer.getSize(new THREE.Vector2());
  before = now;
  if (size.x !== w || size.y !== h) renderer.setSize(w, h, false), (camera.aspect = w / h), camera.updateProjectionMatrix();
  const { actor } = S;
  if (S.character) step(dt);
  if (actor) {
    if (S.tool === "wall") plate.move(dt);
    if (S.tool === "touch") S.hand.move(dt);
    actor.breast.watched = S.net && S.on;
    await actor.update(dt), netView.draw(actor.breast.seen, actor.breast.pkg, dt);
    if ((lagView.lines.visible = S.on && S.lag.on && S.lagView.on)) lagView.update(actor.breast, S.lagView.times);
  }
  netView.show(!!S.actor && S.net && S.on), orbit.update(), shaded(dt);
}
function step(dt) { // the character's motion
  const { retarget: r } = S;
  if (!r) return;
  if (S.playing) S.time += dt;
  if (S.time > r.length) { if (r.jumps) restart(); else S.time %= r.length; }
  r.pose(S.time);
}
L.write(), panel(), renderer.setAnimationLoop(frame);
window.mlbd = { S, open, mine, play, shade, frame, draw, renderer, scene, camera, orbit, plate, lagView, netView };
readSets().then(sets => { // the last one played, or the first that sounds like standing
  Object.assign(S, { sets, set: sets[0] ?? null });
  const files = sets.flatMap(s => s.files), last = localStorage.getItem(KEY), f = last === "" ? null : files.find(f => f.url === last) ?? files.find(f => /idle_?loop/i.test(f.name)) ?? files.find(f => /idle|stand/i.test(f.name)) ?? files[0];
  if (f && !S.at) (S.set = sets.find(s => s.files.includes(f))), play(f.url); else panel();
});
models.then(list => ((S.torsos = list.filter(m => m.torso?.baked)), panel())).catch(e => console.error(e));
S.shaders = await readShaders();
if (S.shaders.some(s => s.url === localStorage.getItem(SHADER))) S.shader = localStorage.getItem(SHADER);
panel();
const sent = new URLSearchParams(location.search).get("from") === "baker" ? await take("viewer").catch(() => null) : null;
if (sent) open(await sent.blob.arrayBuffer(), sent.name);
