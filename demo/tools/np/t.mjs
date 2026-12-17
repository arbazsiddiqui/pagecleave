import fs from "fs";
const f = Math.fround;
function pw(a, off, n, st) {
  if (n < 8) { let r = f(0); for (let i = 0; i < n; i++) r = f(r + a[off + i * st]); return r; }
  if (n <= 128) {
    const r = []; for (let j = 0; j < 8; j++) r[j] = a[off + j * st];
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let j = 0; j < 8; j++) r[j] = f(r[j] + a[off + (i + j) * st]);
    let res = f(f(f(r[0] + r[1]) + f(r[2] + r[3])) + f(f(r[4] + r[5]) + f(r[6] + r[7])));
    for (; i < n; i++) res = f(res + a[off + i * st]);
    return res;
  }
  let n2 = Math.floor(n / 2); n2 -= n2 % 8;
  return f(pw(a, off, n2, st) + pw(a, off + n2 * st, n - n2, st));
}
const cases = JSON.parse(fs.readFileSync("cases.json"));
const red = { A: (a, o, n) => f(0 + pw(a, o, n, 1)), B: (a, o, n) => f(a[o] + pw(a, o + 1, n - 1, 1)) };
const chunked = (mode, bs) => (a, o, n) => { // buffered: chunks of bs
  let acc = mode === "B" ? a[o] : 0, s = mode === "B" ? 1 : 0;
  while (s < n) { const m = Math.min(bs, n - s); acc = f(acc + pw(a, o + s, m, 1)); s += m; } return acc; };
const C1 = chunked("A", 8192), C2 = chunked("B", 8192);
let bad = {};
const chk = (k, got, want) => { if (got !== want) bad[k] = (bad[k] || 0) + 1; };
for (const c of cases) {
  const x = Float32Array.from(c.x);
  for (const m of ["A", "B"]) for (let r = 0; r < 224; r++) chk("rows" + m, f(red[m](x, r * 224, 224) / 224), c.rows[r]);
  const cols = []; for (let j = 0; j < 224; j++) { let s = x[j]; for (let i = 1; i < 224; i++) s = f(s + x[i * 224 + j]); cols.push(f(s / 224)); chk("cols", cols[j], c.cols[j]); }
  const rows = Float32Array.from(c.rows);
  for (const m of ["A", "B"]) for (let r = 0; r < 16; r++) chk("rb" + m, f(red[m](rows, r * 14, 14) / 14), c.rb[r]);
  for (const m of ["A", "B"]) for (let r = 0; r < 8; r++) chk("cb" + m, f(red[m](Float32Array.from(cols), r * 28, 28) / 28), c.cb[r]);
  for (const [nm, F] of [["A", red.A], ["B", red.B], ["C1", C1], ["C2", C2]]) {
    chk("all" + nm, f(F(x, 0, 50176) / 50176), c.all);
    chk("top" + nm, f(F(x, 0, 26 * 224) / (26 * 224)), c.top);
    chk("bot" + nm, f(F(x, 197 * 224, 27 * 224) / (27 * 224)), c.bot);
    chk("bandink" + nm, f(F(x, 0, 32 * 224) / (32 * 224)), c.bandink);
  }
  // band: x[:32].reshape(8,4,28,8).mean((1,3)) candidates
  for (let a = 0; a < 8; a++) for (let cc = 0; cc < 28; cc++) {
    const el = (b, d) => x[(a * 4 + b) * 224 + cc * 8 + d];
    // V1: init 0, per b pairwise over 8 d
    let v1 = 0; for (let b = 0; b < 4; b++) { const t = []; for (let d = 0; d < 8; d++) t.push(el(b, d)); v1 = f(v1 + pw(t, 0, 8, 1)); }
    // V2: init first, then per b
    let v2 = el(0, 0); for (let b = 0; b < 4; b++) { const t = []; for (let d = (b ? 0 : 1); d < 8; d++) t.push(el(b, d)); v2 = f(v2 + pw(t, 0, t.length, 1)); }
    // V3: sequential b-major
    let v3 = 0; for (let b = 0; b < 4; b++) for (let d = 0; d < 8; d++) v3 = f(v3 + el(b, d));
    // V4: d outer, b inner sequential
    let v4 = 0; for (let d = 0; d < 8; d++) for (let b = 0; b < 4; b++) v4 = f(v4 + el(b, d));
    const want = c.band[a * 28 + cc];
    chk("bandV1", f(v1 / 32), want); chk("bandV2", f(v2 / 32), want); chk("bandV3", f(v3 / 32), want); chk("bandV4", f(v4 / 32), want);
  }
  const band = Float32Array.from(c.band);
  for (const m of ["A", "B"]) chk("vmean" + m, f(red[m](band, 0, 224) / 224), c.vmean);
}
console.log(bad);
