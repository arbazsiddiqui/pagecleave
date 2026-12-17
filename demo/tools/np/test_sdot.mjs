import fs from "fs";
import readline from "readline";
import { PNG } from "pngjs";
import { rgbaToGray, decode, band } from "../../js/image.js";
import { sdotHaswell, sdotIntrin } from "./sdot.mjs";
const f = Math.fround;
const cands = { seq64: (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return f(s); },
  haswell: (a, b) => sdotHaswell(a, b, true), haswellNoFma: (a, b) => sdotHaswell(a, b, false),
  intrin: (a, b) => sdotIntrin(a, b, true), intrinNoFma: (a, b) => sdotIntrin(a, b, false) };
const cos = (dot) => (a, b) => { const d = f(f(Math.sqrt(dot(a, a))) * f(Math.sqrt(dot(b, b)))); return d > 1e-9 ? f(dot(a, b) / d) : 0; };
const rl = readline.createInterface({ input: fs.createReadStream(process.argv[2]) });
const bad = Object.fromEntries(Object.keys(cands).map((k) => [k, 0]));
let n = 0, piles = 0;
for await (const line of rl) {
  if (!line.includes('"corpus": "tabme"') && !line.includes('"corpus": "eu"')) continue;
  const p = JSON.parse(line);
  const bands = p.images.map((b) => { const png = PNG.sync.read(Buffer.from(b, "base64")); return band(decode(rgbaToGray(png.data, png.width, png.height), png.width, png.height)); });
  const xb = Buffer.from(p.X, "base64"), RX = new Float32Array(xb.buffer.slice(xb.byteOffset, xb.byteOffset + xb.length));
  for (let j = 1; j < bands.length; j++) {
    n++;
    for (const [k, dot] of Object.entries(cands)) if (cos(dot)(bands[j], bands[j - 1]) !== RX[(j - 1) * 369 + 339]) bad[k]++;
  }
  if (++piles >= 40) break;
}
console.log({ joins: n, mismatches: bad });
