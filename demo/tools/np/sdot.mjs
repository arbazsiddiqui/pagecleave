// Candidate emulations of OpenBLAS sdot for n = 224 (x86_64 kernels), exact float32 FMA via round-to-odd.
const f = Math.fround;
const buf = new Float64Array(1), bits = new BigInt64Array(buf.buffer);
function toOdd(s, err) {
  if (err === 0) return s;
  buf[0] = s;
  if ((bits[0] & 1n) === 1n) return s;
  // move one ulp toward the exact value (s + err)
  const up = (err > 0) === (s > 0);
  bits[0] += up ? 1n : -1n;
  return buf[0];
}
export function fma32(a, b, c) {
  const p = a * b;              // exact in float64
  const s = p + c;
  const bb = s - p, err = (p - (s - bb)) + (c - bb);
  return f(toOdd(s, err));
}
// Haswell asm kernel: 4 ymm accumulators of 8 lanes, FMA, 32 floats per step; then
// lanes j and j+4 of each accumulator, (acc4+acc5)+(acc6+acc7), then two hadds
export function sdotHaswell(x, y, fma = true) {
  const acc = [new Float32Array(8), new Float32Array(8), new Float32Array(8), new Float32Array(8)];
  const n1 = x.length & -32;
  for (let i = 0; i < n1; i += 32)
    for (let k = 0; k < 4; k++) for (let l = 0; l < 8; l++) {
      const j = i + k * 8 + l;
      acc[k][l] = fma ? fma32(x[j], y[j], acc[k][l]) : f(acc[k][l] + f(x[j] * y[j]));
    }
  const h = acc.map((a) => [0, 1, 2, 3].map((j) => f(a[j] + a[j + 4])));
  const s01 = h[0].map((v, j) => f(v + h[1][j])), s23 = h[2].map((v, j) => f(v + h[3][j]));
  const a = s01.map((v, j) => f(v + s23[j]));
  let dot = f(f(a[0] + a[1]) + f(a[2] + a[3]));
  for (let i = n1; i < x.length; i++) dot = f(dot + f(y[i] * x[i]));
  return dot;
}
// C intrinsics style (sdot_microk_*: accum_0 + accum_1 + accum_2 + accum_3 left to right)
export function sdotIntrin(x, y, fma = true) {
  const acc = [new Float32Array(8), new Float32Array(8), new Float32Array(8), new Float32Array(8)];
  for (let i = 0; i < x.length; i += 32)
    for (let k = 0; k < 4; k++) for (let l = 0; l < 8; l++) {
      const j = i + k * 8 + l;
      acc[k][l] = fma ? fma32(x[j], y[j], acc[k][l]) : f(acc[k][l] + f(x[j] * y[j]));
    }
  const a = new Float32Array(8);
  for (let l = 0; l < 8; l++) a[l] = f(f(f(acc[0][l] + acc[1][l]) + acc[2][l]) + acc[3][l]);
  const q = [0, 1, 2, 3].map((j) => f(a[j] + a[j + 4]));
  return f(f(q[0] + q[1]) + f(q[2] + q[3]));
}
