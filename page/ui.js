// The small parts all pages are made of.
import { nearest, track } from "../runtime/limits.js";

const LANGS = ["en", "ko", "ja"], KEY = "mlbd-language";
const kept = () => { try { return localStorage.getItem(KEY); } catch { return null; } };

// text: { en: { key: text or a function }, ko, ja }. The language stays the same from page to page. changed() after a switch
export function language(text, changed) {
  const l = { now: LANGS.find(l => l === kept()) ?? ["ko", "ja"].find(l => navigator.language.startsWith(l)) ?? "en" }, bar = document.getElementById("lang");
  l.t = (k, ...a) => { const v = text[l.now][k] ?? k; return typeof v === "function" ? v(...a) : v; };
  l.write = () => { // onto the page
    document.documentElement.lang = l.now;
    document.querySelectorAll("[data-t]").forEach(e => (e.textContent = l.t(e.dataset.t)));
    bar.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.lang === l.now));
  };
  bar.replaceChildren(...[["en", "English"], ["ko", "한국어"], ["ja", "日本語"]].map(([lang, textContent]) => Object.assign(document.createElement("button"), { type: "button", lang, textContent })));
  bar.addEventListener("click", e => { if (!LANGS.includes(e.target.lang)) return; l.now = e.target.lang; try { localStorage.setItem(KEY, l.now); } catch {} l.write(), changed(); });
  return l;
}

// ok(value): may it be that now? The thumb goes as far as it may, the rest of the track is dim; renew(value) when what it depends on changed
export function slider(label, [min, max, step], value, set, show = String, ok = null) {
  const l = document.createElement("label"), s = document.createElement("span"), o = document.createElement("output"), i = Object.assign(document.createElement("input"), { type: "range", min, max, step, value }), rail = Object.assign(document.createElement("span"), { className: "rail" });
  (l.className = "slide"), (s.textContent = label), (o.textContent = show(+value));
  i.addEventListener("input", () => {
    const v = ok ? nearest(ok, +i.value, [min, max, step]) : +i.value;
    if (v !== +i.value) i.value = v;
    (o.textContent = show(v)), set(v);
  });
  if (ok) (l.renew = (v = +i.value) => ((i.value = v), (o.textContent = show(v)), (rail.style.background = track(ok, [min, max, step], "var(--closed)", 8)))), l.renew();
  l.append(s, ok ? (rail.append(i), rail) : i, o);
  return l;
}
export function choice(label, values, value, set, show, ok = null) { // a slider over baked values
  const l = slider(label, [0, values.length - 1, 1], values.indexOf(value), i => set(values[i]), i => show(values[i]), ok && (i => ok(values[i]))), { renew } = l;
  if (ok) l.renew = v => renew(values.indexOf(v));
  return l;
}
export function check(label, on, set) {
  const l = document.createElement("label"), i = Object.assign(document.createElement("input"), { type: "checkbox", checked: on });
  (l.className = "check"), i.addEventListener("change", () => set(i.checked)), l.append(i, label);
  return l;
}
// one of a few, side by side. items: [[value, label, off?]]
export function radios(e, name, items, now, set) {
  const had = e.contains(document.activeElement) && e.querySelector(":checked") === document.activeElement; // the arrow keys keep working
  e.replaceChildren(...items.map(([value, label, off = false]) => {
    const l = document.createElement("label"), i = Object.assign(document.createElement("input"), { type: "radio", name, value, checked: value === now, disabled: off });
    i.addEventListener("change", () => set(value));
    return l.append(i, Object.assign(document.createElement("span"), { textContent: label })), l;
  }));
  if (had) e.querySelector(":checked")?.focus();
}
export const mm = v => `${(v * 1000).toFixed(0)} mm`;
