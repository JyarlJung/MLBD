// A file from one page to another in the same browser: it stays on this computer, under the name of the page it is for, until the next.
const open = () => new Promise((ok, no) => { const r = indexedDB.open("mlbd", 1); (r.onupgradeneeded = () => r.result.createObjectStore("files")), (r.onsuccess = () => ok(r.result)), (r.onerror = () => no(r.error)); });
async function run(mode, job) {
  const db = await open();
  try { return await new Promise((ok, no) => { const t = db.transaction("files", mode), r = job(t.objectStore("files")); (t.oncomplete = () => ok(r.result)), (t.onerror = t.onabort = () => no(t.error)); }); } finally { db.close(); }
}
export const put = (to, name, blob) => run("readwrite", s => s.put({ name, blob }, to));
export const take = to => run("readonly", s => s.get(to)); // { name, blob } or undefined
