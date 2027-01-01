// The small parts all pages are made of.
import { nearest, track } from "../runtime/limits.js";

const LANGS = ["en", "ko", "ja"], KEY = "mlbd-language";
const REPO = "https://github.com/JyarlJung/MLBD"; // beside the languages on every page, as GitHub's mark (Octicons mark-github, MIT, GitHub Inc.)
const MARK = "M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.012 8.012 0 0 0 16 8c0-4.42-3.58-8-8-8z";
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
  bar.insertAdjacentHTML("afterend", `<a id="repo" href="${REPO}" target="_blank" rel="noopener" title="GitHub" aria-label="GitHub"><svg viewBox="0 0 16 16" aria-hidden="true"><path d="${MARK}"/></svg></a>`);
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
