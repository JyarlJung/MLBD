// The user's own animations: the files in animations/ beside this page's folder, one level of folders in it counting as sets. They are
// found through the list of files the server shows for a folder (python -m http.server does); without such a list there are none.
const ROOT = new URL("../../animations/", import.meta.url), CLIP = /\.(vrma|glb)$/i;

export async function list(url) { // -> [{ name, url, folder }]
  const r = await fetch(url).catch(() => null);
  if (!r?.ok || !/html/.test(r.headers.get("content-type") ?? "")) return [];
  const links = [...new DOMParser().parseFromString(await r.text(), "text/html").querySelectorAll("a[href]")].map(a => new URL(a.getAttribute("href"), url));
  return links.filter(l => l.href.startsWith(url.href) && !l.search && /^[^/]+\/?$/.test(l.pathname.slice(url.pathname.length)))
    .map(l => ({ name: decodeURIComponent(l.pathname.slice(url.pathname.length)).replace(/\/$/, ""), url: l, folder: l.pathname.endsWith("/") }));
}

export async function readSets() { // -> [{ name ("" for the files not in a folder), files: [{ name, url }] }]
  const top = await list(ROOT), clips = l => l.filter(f => !f.folder && CLIP.test(f.name)).map(f => ({ name: f.name, url: f.url.href }));
  const inside = await Promise.all(top.filter(f => f.folder).map(async f => ({ name: f.name, files: clips(await list(f.url)) })));
  return [{ name: "", files: clips(top) }, ...inside].filter(s => s.files.length);
}
