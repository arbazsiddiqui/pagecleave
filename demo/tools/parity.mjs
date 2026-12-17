// Parity runner: the JavaScript port against the Python reference, pile by pile.
// node parity.mjs PILES.jsonl REPORT.json [MODEL2.json]
// MODEL2 (the fix round 2 trees, 401 columns) checks the extended rows (X2) and their probabilities (prob2).
import fs from "fs";
import readline from "readline";
import crypto from "crypto";
import { PNG } from "pngjs";
import { Tiny } from "../js/model.js";
import { rgbaToGray, decode, paperWhite } from "../js/image.js";
import { pileFeatures } from "../js/features.js";
import { extend } from "../js/fix2.js";

const [, , inp, outp, m2path] = process.argv;
const load = (p) => new Tiny(JSON.parse(fs.readFileSync(p)));
const model = load(new URL("../../model/tiny.json", import.meta.url));  // Tiny v2 (369 columns), release/model
const model2 = m2path ? load(m2path) : null;
const rl = readline.createInterface({ input: fs.createReadStream(inp), crlfDelay: Infinity });
const f32 = (b64) => { const b = Buffer.from(b64, "base64"); return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const f64 = (b64) => { const b = Buffer.from(b64, "base64"); return new Float64Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length)); };
const sha = (u8) => crypto.createHash("sha256").update(u8).digest("hex");
const blank = () => ({ joins: 0, values: 0, exact: 0, max_feat_diff: 0, by_col: {}, max_prob_diff: 0, flips: 0, by_lang: {} });
const R = { piles: 0, pages: 0, gray_mismatch: 0, paper: { cases: 0, changed: 0, mismatch: 0 }, v2: blank(), fix2: m2path ? blank() : null,
  ms: { decode: 0, features: 0, fix2: 0, trees: 0 } };
function compare(S, lang, key, X, RX, prob, RP, cut, width) {
  const L = (S.by_lang[lang] ||= { piles: 0, joins: 0, max_prob_diff: 0, feat_mismatch: 0 });
  L.piles++;
  for (let j = 0; j < X.length; j++) {
    S.joins++; L.joins++;
    for (let k = 0; k < width; k++) {
      const a = X[j][k], b = RX[j * width + k];
      S.values++;
      if (Object.is(a, b) || a === b) { S.exact++; continue; }
      L.feat_mismatch++;
      const d = Math.abs(a - b), c = (S.by_col[k] ||= { n: 0, max: 0, ex: null });
      c.n++; if (!(d <= c.max)) { c.max = d; c.ex = { key, join: j + 1, js: a, py: b }; }
      S.max_feat_diff = Math.max(S.max_feat_diff, d);
    }
    const d = Math.abs(prob[j] - RP[j]);
    S.max_prob_diff = Math.max(S.max_prob_diff, d); L.max_prob_diff = Math.max(L.max_prob_diff, d);
    if ((prob[j] >= cut) !== (RP[j] >= cut)) S.flips++;
  }
}
let env = null;
for await (const line of rl) {
  const p = JSON.parse(line);
  if (p.env) { env = p.env; continue; }
  if (p.paper) {
    const q = p.paper, out = paperWhite(Uint8Array.from(Buffer.from(q.gray, "base64")));
    R.paper.cases++; R.paper.changed += q.changed;
    if (sha(out) !== q.out_sha256) R.paper.mismatch++;
    continue;
  }
  let t = performance.now();
  const grays = p.images.map((b64, i) => {
    const png = PNG.sync.read(Buffer.from(b64, "base64"));
    const g = decode(rgbaToGray(png.data, png.width, png.height), png.width, png.height);
    if (sha(g) !== p.gray_sha256[i]) R.gray_mismatch++;
    return g;
  });
  R.ms.decode += performance.now() - t; t = performance.now();
  const texts = p.texts.map((x) => x || "");
  const X = pileFeatures(texts, grays);
  R.ms.features += performance.now() - t; t = performance.now();
  const prob = X.map((x) => model.prob(x));
  R.ms.trees += performance.now() - t;
  R.piles++; R.pages += texts.length;
  compare(R.v2, p.lang, p.key, X, f32(p.X), prob, f64(p.prob), model.cut, 369);
  if (model2) {
    t = performance.now();
    const X2 = extend(X, texts);
    R.ms.fix2 += performance.now() - t;
    compare(R.fix2, p.lang, p.key, X2, f32(p.X2), X2.map((x) => model2.prob(x)), f64(p.prob2), model2.cut, 401);
  }
  if (R.piles % 25 === 0) console.error(`[${new Date().toTimeString().slice(0, 8)}] parity ${R.piles} piles, max prob diff ${R.v2.max_prob_diff} / ${R.fix2 ? R.fix2.max_prob_diff : "-"}`);
}
R.env = env;
fs.writeFileSync(outp, JSON.stringify(R, null, 1));
console.log(JSON.stringify({ piles: R.piles, pages: R.pages, gray_mismatch: R.gray_mismatch, paper: R.paper,
  v2: { ...R.v2, by_lang: undefined }, fix2: R.fix2 && { ...R.fix2, by_lang: undefined } }, null, 1));
