// The user's own files, animations/ and characters/: what lies in such a folder beside this page's, one level of folders in it counting as sets. They are
// found through the list of files the server shows for a folder (python -m http.server does); without such a list, as on GitHub Pages, they are the ones
// named in the folder's list.json.
const HOME = new URL("../../", import.meta.url);

export async function list(url) { // -> [{ name, url, folder }]
  const r = await fetch(url).catch(() => null);
  if (!r?.ok || !/html/.test(r.headers.get("content-type") ?? "")) return [];
  const links = [...new DOMParser().parseFromString(await r.text(), "text/html").querySelectorAll("a[href]")].map(a => new URL(a.getAttribute("href"), url));
  return links.filter(l => l.href.startsWith(url.href) && !l.search && /^[^/]+\/?$/.test(l.pathname.slice(url.pathname.length)))
    .map(l => ({ name: decodeURIComponent(l.pathname.slice(url.pathname.length)).replace(/\/$/, ""), url: l, folder: l.pathname.endsWith("/") }));
}

const noted = url => fetch(new URL("list.json", url)).then(r => (r.ok ? r.json() : [])).catch(() => []).then(names => names.map(name => ({ name, url: new URL(encodeURIComponent(name), url), folder: false })));

export async function readSets(folder, kind) { // kind: a pattern of their names -> [{ name ("" for the files not in a folder), files: [{ name, url }] }]
  const at = new URL(`${folder}/`, HOME), shown = await list(at), top = shown.length ? shown : await noted(at), own = l => l.filter(f => !f.folder && kind.test(f.name)).map(f => ({ name: f.name, url: f.url.href }));
  const inside = await Promise.all(top.filter(f => f.folder).map(async f => ({ name: f.name, files: own(await list(f.url)) })));
  return [{ name: "", files: own(top) }, ...inside].filter(s => s.files.length);
}
