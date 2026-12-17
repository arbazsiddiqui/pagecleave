import fs from "fs";
import { Tiny } from "../js/model.js";
const m = new Tiny(JSON.parse(fs.readFileSync(new URL("../model/tiny.json", import.meta.url))));
const g = new Uint8Array(224*224).fill(255);
const texts = ["Page 1 of 2\nDear Sir,\nhello world", "Page 2 of 2\nSincerely", "第1页 共3页 合同", "ΟΔΟΣ test 12/3"];
const t0 = performance.now();
console.log(m.split(texts, texts.map(() => g)).prob, performance.now() - t0, "ms");
