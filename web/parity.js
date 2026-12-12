// Node half of web/parity.py: runs reference positions through pawn-model.js.
// Usage: node web/parity.js <checkpoint path without extension> <reference.json>
const fs = require("fs");
const path = require("path");
const { createPawn } = require(path.join(__dirname, "pawn-model.js"));

const [ckpt, refPath] = process.argv.slice(2);
const buf = fs.readFileSync(ckpt + ".safetensors");
const cfg = JSON.parse(fs.readFileSync(ckpt + ".json", "utf8"));
const model = createPawn(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.length), cfg);
const ref = JSON.parse(fs.readFileSync(refPath, "utf8"));

let agree = 0, maxLogit = 0, maxValue = 0;
const gaps = [];
const t0 = Date.now();
for (const r of ref) {
  const out = model.evaluate(r.fen);
  let best = -1, bestScore = -Infinity;
  r.legal.forEach((idx, k) => {
    if (out.policy[idx] > bestScore) { bestScore = out.policy[idx]; best = idx; }
    maxLogit = Math.max(maxLogit, Math.abs(out.policy[idx] - r.logits[k]));
  });
  maxValue = Math.max(maxValue, Math.abs(out.value - r.value));
  if (best === r.best) agree++;
  else {
    const s = [...r.logits].sort((a, b) => b - a);
    gaps.push(s[0] - s[1]);
  }
}
const n = ref.length;
console.log(`positions:            ${n}`);
console.log(`same best move:       ${agree} (${(100 * agree / n).toFixed(1)}%)`);
console.log(`max logit difference: ${maxLogit.toFixed(3)}`);
console.log(`max value difference: ${maxValue.toFixed(4)}`);
if (gaps.length) console.log(`MLX top-2 logit gap where they disagree: max ${Math.max(...gaps).toFixed(2)}`);
console.log(`JS time per position: ${((Date.now() - t0) / n).toFixed(0)} ms`);
