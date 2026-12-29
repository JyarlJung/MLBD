// Two small matrix kernels in WebAssembly SIMD, assembled here by hand (no build step):
//   SimdMLP  y = W x + b, 16 columns at a time, with ELU between layers
//   Axpy     y = sum over a few columns of A f: only the points that are pressed cost anything
const leb = n => { const o = []; do { const b = n & 127; n >>>= 7; o.push(n ? b | 128 : b); } while (n); return o; };
const sec = (id, b) => [id, ...leb(b.length), ...b], name = s => [...leb(s.length), ...new TextEncoder().encode(s)];
function mlpModule() {
  const get = i => [0x20, i], set = i => [0x21, i], c = n => [0x41, n], load = (p, o) => [...get(p), 0xfd, 0, 0, ...leb(o)], bump = (i, n) => [...get(i), ...(n < 0 ? [0x41, n & 127] : [0x41, ...(n < 64 ? [n] : [n | 128, 0])]), 0x6a, ...set(i)];
  const add = [0xfd, 0xe4, 1], mul = [0xfd, 0xe6, 1], A = i => 8 + i; // params: 0 W, 1 x, 2 y, 3 b, 4 rows, 5 blocks of 16 columns; locals: 6 p, 7 n, 8..11 sums
  const lane = i => [...get(8), 0xfd, 0x1f, i];
  const body = [
    0x03, 0x40, // per row
    ...[0, 1, 2, 3].flatMap(i => [0xfd, 0x0c, ...Array(16).fill(0), ...set(A(i))]), ...get(1), ...set(6), ...get(5), ...set(7),
    0x03, 0x40,
    ...[0, 1, 2, 3].flatMap(i => [...get(A(i)), ...load(0, 16 * i), ...load(6, 16 * i), ...mul, ...add, ...set(A(i))]),
    ...bump(0, 64), ...bump(6, 64), ...get(7), ...c(1), 0x6b, 0x22, 7, 0x0d, 0, 0x0b,
    ...get(8), ...get(9), ...add, ...get(10), ...get(11), ...add, ...add, ...set(8),
    ...get(2), ...lane(0), ...lane(1), 0x92, ...lane(2), 0x92, ...lane(3), 0x92, ...get(3), 0x2a, 2, 0, 0x92, 0x38, 2, 0,
    ...bump(2, 4), ...bump(3, 4), ...get(4), ...c(1), 0x6b, 0x22, 4, 0x0d, 0, 0x0b, 0x0b,
  ];
  const fn = [2, 2, 0x7f, 4, 0x7b, ...body];
  return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, ...sec(1, [1, 0x60, 6, ...Array(6).fill(0x7f), 0]), ...sec(2, [1, ...name("e"), ...name("m"), 2, 0, 1]), ...sec(3, [1, 0]), ...sec(7, [1, ...name("f"), 0, 0]), ...sec(10, [1, ...leb(fn.length), ...fn])]);
}

export class SimdMLP {
  constructor(layers) { // [{ W (rows x m), b, m }]
    let at = 0;
    const put = n => { const a = at; at += Math.ceil(n / 16) * 64; return a; };
    this.L = layers.map(({ b, m }) => ({ n: b.length, m, c: Math.ceil(m / 16), W: put(b.length * Math.ceil(m / 16) * 16), b: put(b.length), x: put(m) }));
    this.out = put(layers.at(-1).b.length);
    const mem = new WebAssembly.Memory({ initial: Math.ceil(at / 65536) + 1 }), F = (a, n) => new Float32Array(mem.buffer, a, n);
    layers.forEach(({ W, b, m }, i) => {
      const l = this.L[i], d = F(l.W, l.n * l.c * 16);
      for (let r = 0; r < l.n; r++) d.set(W.subarray(r * m, r * m + m), r * l.c * 16);
      F(l.b, l.n).set(b);
    });
    this.x = F(this.L[0].x, this.L[0].m);
    this.y = this.L.map((l, i) => F(this.L[i + 1]?.x ?? this.out, l.n));
    this.f = new WebAssembly.Instance(new WebAssembly.Module(mlpModule()), { e: { m: mem } }).exports.f;
  }

  run(x) { // the returned array is overwritten by the next call
    this.x.set(x);
    const n = this.L.length;
    for (let i = 0; i < n; i++) {
      const l = this.L[i], y = this.y[i];
      this.f(l.W, l.x, y.byteOffset, l.b, l.n, l.c);
      if (i < n - 1) for (let k = 0; k < y.length; k++) if (y[k] < 0) y[k] = Math.exp(y[k]) - 1; // ELU
    }
    return this.y[n - 1];
  }

  W(i) { const { W, n, c } = this.L[i]; return new Float32Array(this.x.buffer, W, 16 * n * c); } // a layer's matrix: its rows, each filled up to a multiple of 16
  part(x, rows, c) { const { L: [l], y: [y] } = this; this.x.set(x), this.f(l.W, l.x, y.byteOffset, l.b, rows, c); return y; } // W filled anew as rows of only c x 16 columns: the first rows times x
}

export const matrix = (W, m) => new SimdMLP([{ W, b: new Float32Array(W.length / m), m }]); // m columns; .run(x) -> W x, overwritten by the next call

function axpyModule() { // params: 0 y, 1 a, 2 b, 3 c, 4 n, 5 f, 6 g, 7 h (f32); locals 8..10 splats
  const get = i => [0x20, i], set = i => [0x21, i], load = p => [...get(p), 0xfd, 0, 0, 0], bump = i => [...get(i), 0x41, 16, 0x6a, ...set(i)], add = [0xfd, 0xe4, 1], mul = [0xfd, 0xe6, 1];
  const body = [...[0, 1, 2].flatMap(i => [...get(5 + i), 0xfd, 0x13, ...set(8 + i)]), 0x03, 0x40, ...get(0), ...load(0), ...[0, 1, 2].flatMap(i => [...load(1 + i), ...get(8 + i), ...mul, ...add]), 0xfd, 0x0b, 0, 0,
    ...[0, 1, 2, 3].flatMap(bump), ...get(4), 0x41, 1, 0x6b, 0x22, 4, 0x0d, 0, 0x0b, 0x0b];
  const fn = [1, 3, 0x7b, ...body];
  return new Uint8Array([0, 0x61, 0x73, 0x6d, 1, 0, 0, 0, ...sec(1, [1, 0x60, 8, 0x7f, 0x7f, 0x7f, 0x7f, 0x7f, 0x7d, 0x7d, 0x7d, 0]), ...sec(2, [1, ...name("e"), ...name("m"), 2, 0, 1]), ...sec(3, [1, 0]), ...sec(7, [1, ...name("f"), 0, 0]), ...sec(10, [1, ...leb(fn.length), ...fn])]);
}
// columns: K blocks of 3 columns of 3 x V floats (x.. y.. z..); sum(k list, F) -> the 3 x P floats
export class Axpy {
  constructor(V, K) {
    this.P = Math.ceil(V / 4) * 4; this.stride = 3 * this.P; this.n = this.stride / 4;
    const bytes = 4 * this.stride * (3 * K + 1), mem = new WebAssembly.Memory({ initial: Math.ceil(bytes / 65536) });
    this.A = new Float32Array(mem.buffer); this.y = new Float32Array(mem.buffer, 4 * this.stride * 3 * K, this.stride); this.K = K;
    this.f = new WebAssembly.Instance(new WebAssembly.Module(axpyModule()), { e: { m: mem } }).exports.f;
  }
  set(v, k, r, c, x) { this.A[(3 * k + c) * this.stride + r * this.P + v] = x; }
  sum(list, F) { const s = 4 * this.stride, y = this.y.byteOffset; this.y.fill(0); for (const k of list) { const a = 3 * k * s; this.f(y, a, a + s, a + 2 * s, this.n, F[3 * k], F[3 * k + 1], F[3 * k + 2]); } return this.y; }
}
