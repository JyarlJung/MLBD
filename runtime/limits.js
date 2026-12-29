// Sliders whose values depend on one another. range: [min, max, step], ok(value): may it be that, as the others stand?
export function nearest(ok, value, [min, max, step]) { // the nearest one that may be: the thumb goes no further
  for (let d = 0; d <= max - min; d += step) for (const v of [value - d, value + d]) if (v >= min && v <= max && ok(v)) return v;
  return value;
}
export function track(ok, [min, max, step], color, end = 0) { // -> CSS background: colored where it cannot go. end: px from the track's end to the thumb's middle there
  const n = Math.round((max - min) / step), on = Array.from({ length: n + 1 }, (_, i) => ok(min + i * step)), at = x => `calc(${end}px + (100% - ${2 * end}px) * ${(Math.min(Math.max(x, 0), n) / n).toFixed(4)})`, stops = [];
  for (let i = 0; i <= n; i++) if (!on[i]) { const from = i; while (i < n && !on[i + 1]) i++; stops.push(`transparent ${from ? at(from - 0.5) : 0}, ${color} ${from ? at(from - 0.5) : 0}, ${color} ${i < n ? at(i + 0.5) : "100%"}, transparent ${i < n ? at(i + 0.5) : "100%"}`); }
  return stops.length ? `linear-gradient(to right, ${stops.join(", ")})` : "none";
}
