// The JavaScript port on the page texts and 224 squares the Python package's reading path produced for each sample
// (tools/parity_modal.py samples2): its probabilities must equal Python's.
// node samples_check.mjs SAMPLES2_REF.json
import fs from "fs";
import { Tiny } from "../js/model.js";
const ref = JSON.parse(fs.readFileSync(process.argv[2]));
const m = new Tiny(JSON.parse(fs.readFileSync(new URL("../model/tiny_fix2.json", import.meta.url))));
const out = { tesseract: ref.tesseract };
for (const [name, r] of Object.entries(ref)) {
  if (name === "tesseract") continue;
  const grays = r.grays.map((h) => Uint8Array.from(Buffer.from(h, "hex")));
  const { prob, start } = m.split(r.texts, grays);
  out[name] = { max_prob_diff: Math.max(...prob.map((p, i) => Math.abs(p - r.probs[i]))),
    js_starts: start.map((s, i) => (s ? i + 1 : 0)).filter(Boolean), py_starts: r.starts };
}
console.log(JSON.stringify(out, null, 1));
