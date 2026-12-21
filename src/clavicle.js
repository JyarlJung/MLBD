// The clavicle's direction (joint -> shoulder point, chest frame: x up, y front, z out to its own side) held within
// limit = [down, up, front, back] deg of the standing pose stand = [up, front] by one gentle curve; the twist is kept.
// Only the networks see the limited rotation.
const D = Math.PI / 180, BEND = 3;
const soft = (x, lo, hi) => x / (1 + Math.abs(x / (x < 0 ? lo : hi)) ** BEND) ** (1 / BEND);

// R: 3x3 rows, off the rest, left convention; d0: the unit rest direction
export function limit(R, { d0, stand, limit: [down, up, front, back] }) {
  const d = R.map(r => r[0] * d0[0] + r[1] * d0[1] + r[2] * d0[2]);
  const u = Math.asin(Math.min(Math.max(d[0], -1), 1)) / D, f = Math.atan2(d[1], d[2]) / D;
  const df = ((((f - stand[1] + 180) % 360) + 360) % 360) - 180;
  const u1 = D * (stand[0] + soft(u - stand[0], down, up)), f1 = D * (stand[1] + soft(df, back, front));
  const e = [Math.sin(u1), Math.cos(u1) * Math.sin(f1), Math.cos(u1) * Math.cos(f1)];
  const x = d[1] * e[2] - d[2] * e[1], y = d[2] * e[0] - d[0] * e[2], z = d[0] * e[1] - d[1] * e[0];
  const k = 1 / (1 + d[0] * e[0] + d[1] * e[1] + d[2] * e[2]); // the smallest turn taking d to e
  const S = [[1 - k * (y * y + z * z), k * x * y - z, k * x * z + y], [k * x * y + z, 1 - k * (x * x + z * z), k * y * z - x], [k * x * z - y, k * y * z + x, 1 - k * (x * x + y * y)]];
  return S.map(s => [0, 1, 2].map(j => s[0] * R[0][j] + s[1] * R[1][j] + s[2] * R[2][j]));
}

const mirror = R => R.map((r, i) => r.map((v, j) => ((i === 2) !== (j === 2) ? -v : v)));
export const limitSide = (R, clav, right) => (right ? mirror(limit(mirror(R), clav)) : limit(R, clav));
