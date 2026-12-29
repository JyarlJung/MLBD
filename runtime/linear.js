// Small dense matrices, row by row.
export function inverse(M, n) { // Gauss-Jordan with pivoting
  const A = Array.from({ length: n }, (_, i) => Float64Array.from({ length: 2 * n }, (_, j) => (j < n ? M[i * n + j] : j - n === i ? 1 : 0)));
  for (let k = 0; k < n; k++) {
    let p = k;
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i][k]) > Math.abs(A[p][k])) p = i;
    [A[k], A[p]] = [A[p], A[k]];
    const d = A[k][k];
    for (let j = 0; j < 2 * n; j++) A[k][j] /= d;
    for (let i = 0; i < n; i++) if (i !== k && A[i][k]) { const f = A[i][k]; for (let j = 0; j < 2 * n; j++) A[i][j] -= f * A[k][j]; }
  }
  return Float64Array.from({ length: n * n }, (_, e) => A[(e / n) | 0][n + (e % n)]);
}
export const mul = (A, B, n) => { const C = new Float64Array(n * n); for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) { const a = A[i * n + k]; if (a) for (let j = 0; j < n; j++) C[i * n + j] += a * B[k * n + j]; } return C; };
