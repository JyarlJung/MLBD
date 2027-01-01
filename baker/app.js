import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { check, language, mm, radios, slider } from "../page/ui.js";
import { Breast, braSettings, usualBra } from "../runtime/breast.js";
import { BLEND, links, placement, upright } from "../runtime/carrier.js";
import { readCharacter } from "../runtime/character.js";
import { space } from "../runtime/contact.js";
import { Feedback, twins } from "../runtime/feedback.js";
import { put, take } from "../runtime/handoff.js";
import { readModels } from "../runtime/models.js";
import { readPackage } from "../runtime/package.js";
import { Baker, FIT, autoFit, toFit } from "./src/bake.js";
import { exported } from "./src/export.js";
import { readFit, writeFit } from "./src/fit.js";
import { Flat } from "./src/flat.js";
import { Ribs } from "./src/ribs.js";
import { Skeleton } from "./src/skeleton.js";
import { TEXT } from "./text.js";

const MODELS = await readModels(); // the first is the usual one
const BONES = ["chest", "left", "right"], $ = id => document.getElementById(id);
const I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]], COLOR = { chest: "#e09a2b", left: "#3b8de0", right: "#35a565" };
const S = { step: 1, fit: { ...FIT }, blend: { ...BLEND }, bra: braSettings(), body: { model: MODELS[0], poly: "high" }, show: { ribs: true, tissue: true, bones: true } };
const L = language(TEXT, words), { t } = L;

// ---- scene ----
const renderer = new THREE.WebGLRenderer({ canvas: $("view"), antialias: true, alpha: true }), canvas = renderer.domElement;
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene(), camera = new THREE.PerspectiveCamera(28, 1, 0.01, 20), orbit = new OrbitControls(camera, canvas);
orbit.enableDamping = true;
const sun = new THREE.DirectionalLight(0xffffff, 2.4);
sun.position.set(-0.7, 0.9, 1), camera.add(sun, sun.target), scene.add(camera, new THREE.HemisphereLight(0xffffff, 0x8a929c, 1.3));
const body = new THREE.Group(); // the chest frame
body.matrixAutoUpdate = false;
const cloud = new THREE.Points(new THREE.BufferGeometry(), new THREE.PointsMaterial({ color: 0xe2574c, size: 2, sizeAttenuation: false, transparent: true, opacity: 0.55, depthTest: false }));
(cloud.visible = false), (cloud.renderOrder = 3), (cloud.matrixAutoUpdate = false);
const ribs = new Ribs();
const flat = new Flat(), slide = new OrbitControls(flat.camera, canvas); // straight from the front or the side: moved and zoomed, not turned
(slide.enableRotate = slide.enabled = false), (slide.mouseButtons.LEFT = THREE.MOUSE.PAN), (slide.touches.ONE = THREE.TOUCH.PAN), scene.add(flat.camera);
const eye = () => (flat.kind ? flat.camera : camera), steer = on => ((orbit.enabled = on && !flat.kind), (slide.enabled = on && !!flat.kind));
body.add(cloud, ribs, flat.group), scene.add(body);
function watch(kind) { // null (in perspective), "front", "side"
  if (!S.parts) return;
  flat.look(kind, body.matrixWorld, slide.target), eye().add(sun, sun.target), steer(true);
  document.querySelectorAll("#eye button").forEach(b => b.setAttribute("aria-pressed", (b.dataset.view || null) === flat.kind));
  test();
}

function material({ source: { material: own } }) {
  const heat = S.step === 4 && !!S.placed && !!S.pkg, map = heat ? null : (own.map ?? null);
  const o = { color: heat || map ? 0xffffff : 0xc9ccd1, map, vertexColors: heat, side: THREE.DoubleSide, alphaTest: own.alphaTest ?? 0 };
  return new THREE.MeshStandardMaterial({ ...o, roughness: 0.75 });
}

// ---- 1 mesh ----
async function openMesh(buffer, name, torso = null) {
  if (!torso) S.body = { ...S.body }; // a torso still on its way does not take its place
  const char = await readCharacter(buffer), kept = torso && S.torso?.model === torso.model && S.tuned ? { fit: { ...S.fit }, exact: S.exact } : null; // the two torsos are the same body
  stop();
  Object.assign(S, { char, bones: { ...char.guess }, fit: { ...FIT }, exact: null, blend: kept ? S.blend : { ...BLEND }, torso });
  pick();
  (S.name = name), ($("meshNote").textContent = "");
  for (const k of BONES) {
    $(k).replaceChildren(new Option("–", ""), ...char.bones.map((b, i) => new Option(b.name, i)));
    $(k).value = S.bones[k] ? char.bones.indexOf(S.bones[k]) : "";
  }
  pose0(), fitted();
  if (kept) Object.assign(S, kept, { tuned: true }), sliders(), refresh();
  go(1), look(false);
  await suit();
}

function pick() { // the meshes that hang on the three bones get the shape keys: a vertex carried by them for half or more
  const { char, bones } = S, three = new Set(BONES.map(k => bones[k]));
  S.used = new Set(char.meshes.filter(({ geometry: { attributes: { skinIndex: J, skinWeight: W } }, skeleton }) => {
    for (let i = 0; i < J.count; i++) { let w = 0; for (let k = 0; k < 4; k++) if (three.has(skeleton.bones[J.getComponent(i, k)])) w += W.getComponent(i, k); if (w >= 0.5) return true; }
    return false;
  }));
}
function targets() { // the list of them, to change by hand
  const { char, used } = S, title = ({ name, material: { name: own } }) => [name || "mesh", own && own !== name ? `(${own})` : ""].join(" ");
  $("used").hidden = char.meshes.length < 2, ($("usedOf").textContent = t("used", used.size, char.meshes.length));
  $("meshes").replaceChildren(...[...char.meshes].sort((a, b) => used.has(b) - used.has(a)).map(m => check(title(m), used.has(m), on => (on ? used.add(m) : used.delete(m), pose0()))));
}

function pose0() { // the rest pose in the chest frame, again after another choice of meshes or bones
  stop();
  for (const p of shown()) p.mesh.removeFromParent(), p.geometry.dispose();
  S.skeleton?.dispose();
  const { char, bones, used } = S;
  let why = "noMesh";
  try { (S.frame = char.frame(bones)), (S.placed = used.size > 0); } catch { // not chosen yet: a frame to look at it
    const middle = char.bones.reduce((v, b) => v.add(new THREE.Vector3().setFromMatrixPosition(b.matrixWorld)), new THREE.Vector3()).divideScalar(char.bones.length);
    (S.frame = new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1), new THREE.Vector3(1, 0, 0)).setPosition(middle)), (S.placed = false), (why = "needBones");
  }
  S.home = new THREE.Vector3().setFromMatrixPosition(S.frame);
  [S.parts, S.rest] = [true, false].map(on => char.meshes.filter(m => used.has(m) === on).map(m => char.mesh(m, S.frame))); // rest: only to look at
  for (const p of shown()) {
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
  say(2, S.placed ? "" : () => t(why), true), say(4, ""), targets(), refresh();
}

function look(smooth = true) { // the first page shows the whole character, the others its chest
  if (!S.parts) return;
  const e = S.frame.elements, front = new THREE.Vector3(e[4], e[5], e[6]), left = new THREE.Vector3(e[8], e[9], e[10]), to = S.home.clone().addScaledVector(front, 0.04), v = new THREE.Vector3();
  let far = 1.37;
  if (S.step === 1 || !S.placed) {
    const box = new THREE.Box3();
    for (const { p } of shown()) for (let i = 0; i < p.length; i += 3) box.expandByPoint(v.fromArray(p, i).applyMatrix4(S.frame));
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
for (const k of BONES) $(k).addEventListener("change", () => { if (S.char) (S.bones[k] = S.char.bones[$(k).value] ?? null), pick(), pose0(), fitted(), suit(); });
function fitted(auto = false) { // the model's own body's placement, on every mesh; auto: one from the mesh's own shape
  (S.tuned = auto), (S.exact = null);
  if (!S.placed || !S.baker) return;
  const r = auto || (S.torso && S.torso.model !== S.model) ? autoFit(S.baker, S.parts) : { fit: { ...FIT, ...S.pkg.man.torso } };
  if (r) S.fit = r.fit;
  sliders(), say(4, ""), say(2, r ? "" : () => t("fitFail"), true), refresh();
}
$("default").addEventListener("click", () => (stop(), fitted())), $("auto").addEventListener("click", () => (stop(), fitted(true)));
const RANGE = { up: [-0.3, 0.3, 0.001], front: [-0.1, 0.3, 0.001], scale: [0.5, 2, 0.01], width: [0.6, 1.6, 0.01], height: [0.6, 1.6, 0.01], depth: [0.6, 1.6, 0.01], tilt: [-30, 30, 0.5] };
function sliders() {
  const show = { up: mm, front: mm, tilt: v => `${v.toFixed(1)}°` };
  $("fit").replaceChildren(...Object.entries(RANGE).map(([k, r]) => slider(t(`fit_${k}`), r, S.fit[k], v => ((S.fit[k] = v), (S.tuned = true), (S.exact = null), stop(), say(2, ""), say(4, ""), refresh()), show[k] ?? (v => v.toFixed(2)))));
  blendSliders();
}
const shown = () => [...(S.parts ?? []), ...(S.rest ?? [])];
const placed = () => S.exact ?? placement(S.pkg, S.fit); // exact: a file's, until a slider is moved
$("fitSave").addEventListener("click", () => download(JSON.stringify(writeFit({ ...placed(), blend: S.blend }, S.bones.chest, S.frame), null, 1), "fit.json"));
function openFit(buffer, name) {
  try {
    const at = readFit(new TextDecoder().decode(buffer), S.bones.chest, S.frame);
    stop(), Object.assign(S, { exact: at, fit: toFit(S.pkg, at), tuned: true, blend: at.blend ?? { ...BLEND } });
    sliders(), say(4, ""), say(2, () => t("fitOpened", name)), refresh();
  } catch (e) { say(2, () => (e.message === "bone" ? t("fitBone", name, e.bone) : `${name}: ${e.message === "file" ? t("fitBad") : e.message}`), true); }
}
// ---- 3 weights ----
function openPackage(buffer, name, model = null) { // model: of MODELS, or a file's name
  const pkg = readPackage(buffer);
  stop();
  (S.file = name), (S.model = model), (S.pkg = pkg), (S.baker = new Baker(pkg)), Object.assign(S.bra, usualBra(pkg));
  $("pkgNote").textContent = "", info(buffer.byteLength);
  const o = S.baker.outline, few = [];
  for (let i = 0; i < o.length; i++) few.push(o[i]);
  ribs.set(pkg);
  cloud.geometry.setAttribute("position", new THREE.Float32BufferAttribute(few, 3));
  refresh();
  if (!S.tuned) fitted(); // a placement set by hand stays
}
function info(bytes = S.bytes) {
  S.bytes = bytes;
  if (!S.pkg) return;
  const { man } = S.pkg, rows = [["pkgModel", man.name], ["pkgSize", `${(bytes / 1e6).toFixed(1)} MB`], ["pkgKeys", t("pkgKeysOf", man.modes)], ["pkgLicense", man.license]];
  ["foot_code", "foot_weights"].forEach(k => ($(k).textContent = man.license === "private" ? (k === "foot_code" ? t("foot_private") : "") : t(k, man.license)));
  $("pkgInfo").replaceChildren(...rows.flatMap(([k, v]) => [Object.assign(document.createElement("dt"), { textContent: t(k) }), Object.assign(document.createElement("dd"), { textContent: v })]));
}

// ---- 4 bake ----
const SPAN = [0, 0.1, 0.002]; // m
function blendSliders() { // how far the moves go, seen on the mesh until it is baked
  $("blend").replaceChildren(...Object.keys(BLEND).map(k => slider(t(`blend_${k}`), SPAN, S.blend[k], v => ((S.blend = { ...S.blend, [k]: v }), (S.repaint = true)), mm)));
}
$("blendDefault").addEventListener("click", () => ((S.blend = { ...BLEND }), blendSliders(), (S.repaint = true)));
$("again").addEventListener("click", () => (stop(), say(4, ""), refresh()));
const heat = v => [0.6 - 0.58 * v, 0.7, 0.55]; // hue, saturation, lightness. blue: stays, red: goes with the breasts
$("scale").firstElementChild.style.background = `linear-gradient(to top, ${Array.from({ length: 13 }, (_, i) => heat(i / 12)).map(([h, s, l]) => `hsl(${360 * h} ${100 * s}% ${100 * l}%)`)})`;
function paint(shares) {
  const c = new THREE.Color();
  S.parts.forEach((p, i) => { const a = p.geometry.attributes.color; shares[i].forEach((v, k) => (c.setHSL(...heat(v)), a.setXYZ(k, c.r, c.g, c.b))), (a.needsUpdate = true); });
}
function preview() {
  S.repaint = false;
  if (S.step === 4 && S.placed && S.baker && !S.breast) paint(S.baker.shares(S.parts, placed(), S.blend));
}
$("bake").addEventListener("click", async () => {
  stop(), say(4, () => t("baking")), ($("bake").disabled = $("range").inert = true);
  await new Promise(r => setTimeout(r, 30)); // let the note show
  try {
    const t0 = performance.now(), at = placed(), r = S.baker.bake(S.parts.map(p => ({ ...p, back: null })), at, upright(S.pkg, at, at.A0), S.blend), moved = r.meshes.map(m => new Set([...m.L.idx, ...m.R.idx])), n = moved.reduce((s, m, k) => s + [...new Set(S.parts[k].triangles)].filter(v => m.has(v)).length, 0); // meshes may share their vertices: only the ones each draws
    if (!n) return say(4, () => t("nothing"), true);
    S.breast = new Breast(S.pkg, r, S.bra);
    S.breast.page = new Feedback(renderer, S.breast.nodes, null, S.parts.map((p, i) => { // on the shapes this page shows, in the chest frame
      const { attributes: { position: { array: rest }, normal: { array: own } } } = p.geometry, l = links(r.meshes[i].where), n = rest.length / 3;
      return { geometry: p.geometry, rest, own, triangles: p.triangles, twin: twins(rest), ...l, M: space({ back: () => I3 }, l.idx, r), out: null, joints: new Uint16Array(4 * n), weights: new Float32Array(4 * n) };
    }), []);
    paint(r.meshes.map(m => m.share)), (S.baked = r);
    const seconds = ((performance.now() - t0) / 1000).toFixed(1);
    say(4, () => t("baked", n, seconds)), refresh();
  } catch (e) { console.error(e), say(4, () => `${t("failed")}: ${e.message}`, true); } finally { $("bake").disabled = $("range").inert = false; }
});

function stop() { // back to the rest pose, without a model
  if (!S.breast) return;
  S.breast.page.dispose(), (S.breast = S.baked = null);
}

const kind = () => (/\.vrm$/i.test(S.name ?? "") ? ".vrm" : ".glb");
const keyed = () => exported(S.char, S.parts, S.baked, S.pkg, Object.fromEntries(BONES.map(k => [k, S.bones[k]])));
const called = ending => `${(S.name ?? S.torso.file).replace(/\.\w+$/, "")}_${ending}`; // after the mesh
function download(data, ending) {
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(data instanceof Blob ? data : new Blob([data])), download: called(ending) });
  a.click(), setTimeout(() => URL.revokeObjectURL(a.href), 1e4);
}
document.querySelectorAll(".save").forEach(b => b.addEventListener("click", () => {
  try { download(keyed(), `mlbd${kind()}`), say(S.step, ""); } catch (e) { console.error(e), say(S.step, () => `${t("exportFailed")}: ${e.message}`, true); }
}));
$("view3d").addEventListener("click", async () => { // the same file as the saved one, through the browser's own storage
  $("view3d").disabled = true;
  try {
    await put("viewer", called(`mlbd${kind()}`), keyed());
    say(5, open3d() ? "" : () => t("popup"), true);
  } catch (e) { console.error(e), say(5, () => `${t("exportFailed")}: ${e.message}`, true); } finally { $("view3d").disabled = false; }
});
const open3d = () => window.open("../viewer/?from=baker", "_blank");

// ---- 5 test ----
const drag = { on: false, goal: [0, 0, 0, 0], x: [0, 0, 0, 0], v: [0, 0, 0, 0] }; // up (m), turn, tilt forward, lean to the side
const PIVOT = 0.25, ray = new THREE.Raycaster(); // m under the chest bone: the body turns over the hips
const onBody = e => (point(e), ray.intersectObjects(shown().map(p => p.mesh), false).length > 0);
function point(e) {
  const r = canvas.getBoundingClientRect();
  ray.setFromCamera(new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, 1 - ((e.clientY - r.top) / r.height) * 2), eye());
}
canvas.addEventListener("pointerdown", e => {
  if (!S.breast || S.step !== 5 || !onBody(e)) return;
  steer(false);
  Object.assign(drag, { on: true, lean: e.button === 2 || e.shiftKey, at: [e.clientX, e.clientY] }), canvas.setPointerCapture(e.pointerId);
}, true);
canvas.addEventListener("pointermove", e => {
  if (!drag.on) return;
  const [x, y] = [e.clientX - drag.at[0], e.clientY - drag.at[1]].map(v => v / canvas.clientHeight), lim = (v, m) => Math.min(Math.max(v, -m), m);
  drag.goal = drag.lean ? [0, 0, lim(1.5 * y, 0.7), lim(1.5 * x, 0.6)] : [lim(-0.7 * y, 0.25), lim(3 * x, 1.2), 0, 0];
});
for (const n of ["pointerup", "pointercancel"]) canvas.addEventListener(n, () => ((drag.on = false), steer(true), drag.goal.fill(0)));
canvas.addEventListener("contextmenu", e => e.preventDefault());

function pose(dt) { // the torso follows the pointer through a critically damped spring, and goes back when let go
  const w = 2 * Math.PI * (drag.on ? 4 : 2.2), n = 8, h = dt / n;
  for (let k = 0; k < n; k++) drag.goal.forEach((g, i) => { (drag.v[i] += h * (w * w * (g - drag.x[i]) - 2 * w * drag.v[i])), (drag.x[i] += h * drag.v[i]); });
  return place(drag.x);
}

function place([y, turn, tilt, lean]) { // the torso there -> the chest's pose
  const e = S.frame.elements, axis = c => new THREE.Vector3(e[4 * c], e[4 * c + 1], e[4 * c + 2]);
  const by = (c, a) => new THREE.Quaternion().setFromAxisAngle(axis(c), a), q = by(0, turn).multiply(by(2, tilt)).multiply(by(1, lean)), hip = S.home.clone();
  hip.y -= PIVOT;
  const p = S.home.clone().sub(hip).applyQuaternion(q).add(hip);
  p.y += y;
  body.matrix.makeRotationFromQuaternion(q).multiply(new THREE.Matrix4().extractRotation(S.frame)).setPosition(p);
  body.updateMatrixWorld(true);
  const m = body.matrix.elements;
  return { R: [0, 1, 2].map(r => [m[r], m[4 + r], m[8 + r]]), p: [m[12], m[13], m[14]] };
}

function test() { $("hint").textContent = t(flat.kind ? "hint_flat" : S.step === 5 ? "hint_test" : "hint"); }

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
  if (n !== 5) (drag.on = false), drag.goal.fill(0);
  if ((before === 1) !== (n === 1)) look();
  refresh();
}
$("back").addEventListener("click", () => go(S.step - 1)), $("next").addEventListener("click", () => go(S.step + 1));

function pickOne([title, note], on, choose) { // one of a list of buttons
  const b = Object.assign(document.createElement("button"), { type: "button" }), text = (tag, textContent) => Object.assign(document.createElement(tag), { textContent });
  b.append(...(note ? [text("b", title), text("span", note)] : [title])), b.setAttribute("aria-pressed", on), b.addEventListener("click", choose);
  return b;
}
function refresh() {
  const n = S.step, ready = !!S.placed && !!S.pkg;
  ($("fitSave").disabled = $("fitOpen").disabled = !ready), $("fitOpen").parentElement.classList.toggle("off", !ready);
  ($("bake").disabled = !ready), ($("bake").hidden = n !== 4 || !!S.breast), ($("next").hidden = !$("bake").hidden || n === 5), ($("after").hidden = !S.breast), ($("range").hidden = !!S.breast), document.querySelectorAll(".save").forEach(b => (b.textContent = t("save", kind()))), ($("view3d").hidden = n !== 5);
  ($("back").style.visibility = n > 1 ? "" : "hidden"), ($("next").disabled = !S.parts || !open(n + 1));
  document.querySelectorAll("#steps button").forEach((b, i) => { (b.disabled = !S.parts || !open(i + 1)), i + 1 === n ? b.setAttribute("aria-current", "step") : b.removeAttribute("aria-current"); });
  const { model: m, poly } = S.body;
  $("torsos").replaceChildren(pickOne([t("torso_own"), t(`${poly}_note`)], !!S.torso, () => torso(m, poly))), ($("kinds").hidden = !!S.name);
  radios($("size"), "size", MODELS.filter(x => !x.trial).map(x => [x.file, t(x.size ?? "large")]), m.file, f => torso(MODELS.find(x => x.file === f), S.body.poly)), ($("size").parentElement.hidden = MODELS.length < 2);
  radios($("poly"), "poly", ["high", "low"].map(k => [k, t(k)]), poly, k => torso(S.body.model, k));
  $("glb").parentElement.classList.toggle("on", !!S.name), ($("glbName").textContent = S.name || t("open"));
  $("models").replaceChildren(...MODELS.map(m => pickOne([m.name], S.model === m, () => builtin(m)))), $("pkg").parentElement.classList.toggle("on", !!S.file), ($("pkgFile").textContent = S.file || t("openWeights"));
  const fitting = ready && (n === 2 || n === 3); // the model's shape
  (cloud.visible = fitting && S.show.tissue), (ribs.visible = fitting && S.show.ribs && ribs.known);
  $("show").replaceChildren(...Object.keys(S.show).filter(k => k !== "ribs" || ribs.known).map(k => check(t(`show_${k}`), S.show[k], v => ((S.show[k] = v), refresh()))));
  ($("scale").hidden = !(n === 4 && ready)), $("scale").setAttribute("aria-label", t("scale"));
  if (ready) { const { A, b } = placed(); cloud.matrix.set(...A[0], b[0], ...A[1], b[1], ...A[2], b[2], 0, 0, 0, 1).invert(), ribs.matrix.copy(cloud.matrix), (ribs.matrixWorldNeedsUpdate = true); }
  if (S.skeleton) ($("labels").hidden = !(S.skeleton.visible = n === 1 || (n === 2 && S.show.bones))), S.skeleton.mark(n === 2 ? Object.fromEntries(BONES.map(k => [COLOR[k], S.bones[k]])) : {});
  S.repaint = true;
  for (const p of shown()) p.mesh.material.dispose(), (p.mesh.material = material(p));
  for (const p of S.rest ?? []) p.mesh.visible = !S.placed || n === 1 || n === 5; // out of the way while the breasts are placed
  test();
}
$("reset").addEventListener("click", () => { if (S.parts) drag.x.fill(0), drag.v.fill(0), S.breast?.reset(), look(), flat.kind && watch(flat.kind); });
document.querySelectorAll("#eye button").forEach(b => b.addEventListener("click", () => watch(b.dataset.view || null)));
$("steps").replaceChildren(...[1, 2, 3, 4, 5].map(n => { const b = Object.assign(document.createElement("button"), { type: "button" }); b.addEventListener("click", () => go(n)); return b; }));
function words() {
  document.querySelectorAll("#steps button").forEach((b, i) => (b.innerHTML = `<b>${i + 1}</b>${t(["mesh", "bonesShort", "weights", "bake", "test"][i])}`));
  sliders(), info(), refresh();
  if (S.char) targets();
  for (const n in noted) say(n, noted[n], document.querySelector(`[data-note="${n}"]`).classList.contains("bad"));
}

const get = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${url} ${r.status}`); return r.arrayBuffer(); };
const attempt = async (note, name, open) => { try { await open(); } catch (e) { console.error(e), ($(note).textContent = `${name}: ${e.message}`); } };
const file = (id, note, open) => $(id).addEventListener("change", async () => {
  const f = $(id).files[0];
  if (f) await attempt(note, f.name, async () => open(await f.arrayBuffer(), f.name));
  $(id).value = "";
});
const files = new Map(), weights = m => files.get(m) ?? (files.set(m, get(m.url).catch(e => (files.delete(m), Promise.reject(e)))), files.get(m)); // each model read once
const builtin = m => attempt("pkgNote", m.url, async () => openPackage(await weights(m), null, m));
async function suit() { // for a mesh of one's own: the built-in model whose body needs the least reshaping to lie on it
  const { parts, model } = S;
  if (S.torso || S.file || !S.placed || MODELS.length < 2) return;
  const off = await Promise.all(MODELS.map(async m => (m.trial ? Infinity : autoFit(new Baker(readPackage(await weights(m))), parts)?.reshaped ?? Infinity))).catch(e => (console.error(e), [])), best = Math.min(...off);
  if (S.parts === parts && S.model === model && !S.file && best < Infinity && model !== MODELS[off.indexOf(best)]) await builtin(MODELS[off.indexOf(best)]);
}
const torso = async (model, k) => { // a body, and with it its own model, unless one was opened
  const file = model.torso[k], was = S.body, own = (S.body = { model, poly: k });
  await attempt("meshNote", file, async () => { const b = await get(`../models/${file}`); if (S.body === own) await openMesh(b, null, { model, file }); });
  if (S.body !== own) return; // another one was chosen meanwhile
  if (S.torso?.file !== file) (S.body = was), refresh();
  if (S.torso?.file === file && !S.file && S.model !== model) await builtin(model);
};
file("glb", "meshNote", (b, name) => openMesh(b, name)), file("pkg", "pkgNote", openPackage), file("fitOpen", "meshNote", openFit);

let before = performance.now();
function frame(now) {
  const dt = Math.min(Math.max(now - before, 0) / 1000, 0.1), { clientWidth: w, clientHeight: h } = canvas.parentElement, size = renderer.getSize(new THREE.Vector2());
  before = now;
  if (size.x !== w || size.y !== h) renderer.setSize(w, h, false), (camera.aspect = w / h), camera.updateProjectionMatrix();
  if (S.parts) {
    const p = pose(dt);
    S.breast?.update(dt, p);
  }
  if (flat.kind) flat.fit(w / h), flat.follow(body.matrixWorld, slide.target), slide.update(), eye().updateMatrixWorld();
  else glide(dt), orbit.update();
  if (S.repaint) preview();
  renderer.render(scene, eye());
  if (S.skeleton?.visible) S.skeleton.write(eye(), w, h);
}
L.write(), words(), renderer.setAnimationLoop(frame);
window.mlbd = { flat, watch, exported: keyed, place, S, drag, frame, renderer, camera };
const sent = new URLSearchParams(location.search).get("from") === "viewer" ? await take("baker").catch(() => null) : null; // a mesh the viewer had no breasts for
sent ? builtin(MODELS[0]).then(() => attempt("meshNote", sent.name, async () => openMesh(await sent.blob.arrayBuffer(), sent.name))) : torso(MODELS[0], "high");
