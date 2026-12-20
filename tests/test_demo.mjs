// Checks that the browser demo (docs/har.js) gives the same decisions as the Python
// pipeline. Reference values are written by scripts/export_demo.py.
//
//   npm install --no-save onnxruntime-node && node tests/test_demo.mjs

import { readFile } from "node:fs/promises";
import assert from "node:assert/strict";
import ort from "onnxruntime-node";
import { softmax, HMMSmoother, StreamBuffer, decodeStream, Resampler } from "../docs/har.js";

const root = new URL("../docs/", import.meta.url);
const meta = JSON.parse(await readFile(new URL("data/meta.json", root), "utf8"));
const C = meta.channels.length;
let worst = 0;

for (const fold of meta.folds) {
  const sess = await ort.InferenceSession.create(new URL(fold.model, root).pathname);
  for (const s of fold.test_subjects) {
    const info = meta.subjects.find((x) => x.subject === s);
    const buf = await readFile(new URL(`data/sub_${s}.bin`, root));
    const sig = decodeStream(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength), meta.scale);
    assert.equal(sig.length, info.n_samples * C);

    const sb = new StreamBuffer(meta.window, meta.hop, C);
    const hmm = new HMMSmoother(meta.classes.length, meta.stay);
    let d = 0;
    for (let i = 0; d < info.ref_probs.length; i++) {
      if (!sb.push(sig.subarray(i * C, i * C + C))) continue;
      const x = new ort.Tensor("float32", sb.tensorData(), [1, C, meta.window]);
      const p = softmax((await sess.run({ imu_window: x })).logits.data);
      const b = hmm.update(p);
      for (let k = 0; k < p.length; k++) {
        worst = Math.max(worst, Math.abs(p[k] - info.ref_probs[d][k]), Math.abs(b[k] - info.ref_hmm[d][k]));
      }
      d++;
    }
  }
}
assert.ok(worst < 1e-4, `max difference to the Python reference ${worst}`);

// resampler: 100 Hz ramp over 1 s -> 51 samples at 50 Hz (both ends included)
const r = new Resampler(50);
const out = [];
for (let t = 0; t <= 1000; t += 10) out.push(...r.add(t, [t / 1000]));
assert.equal(out.length, 51);
out.forEach((v, i) => assert.ok(Math.abs(v[0] - i * 0.02) < 1e-9));

console.log(`demo pipeline matches Python (max diff ${worst.toExponential(1)})`);
