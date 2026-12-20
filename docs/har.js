// Streaming pieces shared by the demo page and tests/test_demo.mjs.
// They mirror src/wearhar/stream.py (OnlinePredictor) and smoothing.py (HMM filter).

export function softmax(logits) {
  let m = -Infinity;
  for (const v of logits) m = Math.max(m, v);
  const e = Array.from(logits, (v) => Math.exp(v - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / s);
}

// Forward filter with a sticky transition matrix and a uniform prior.
export class HMMSmoother {
  constructor(nClasses, stay = 0.97) {
    this.n = nClasses;
    this.stay = stay;
    this.move = (1 - stay) / (nClasses - 1);
    this.state = null;
  }
  reset() { this.state = null; }
  update(probs) {
    const n = this.n;
    const prior = 1 / n;
    const b = new Array(n);
    let sum = 0;
    for (let j = 0; j < n; j++) {
      let pred = prior;
      if (this.state) {
        pred = 0;
        for (let i = 0; i < n; i++) pred += this.state[i] * (i === j ? this.stay : this.move);
      }
      b[j] = pred * (probs[j] / prior);
      sum += b[j];
    }
    for (let j = 0; j < n; j++) b[j] /= sum;
    this.state = b;
    return b;
  }
}

// Ring buffer of the last `window` samples; asks for a decision every `hop` samples.
export class StreamBuffer {
  constructor(window, hop, nChannels) {
    this.window = window;
    this.hop = hop;
    this.c = nChannels;
    this.buf = new Float32Array(window * nChannels);
    this.pos = 0; // next write slot
    this.filled = 0;
    this.sinceLast = 0;
  }
  reset() {
    this.buf.fill(0);
    this.pos = 0;
    this.filled = 0;
    this.sinceLast = 0;
  }
  // sample: array-like of nChannels values. Returns true when a decision is due.
  push(sample) {
    this.buf.set(sample, this.pos * this.c);
    this.pos = (this.pos + 1) % this.window;
    this.filled = Math.min(this.filled + 1, this.window);
    this.sinceLast += 1;
    if (this.filled < this.window || this.sinceLast < this.hop) return false;
    this.sinceLast = 0;
    return true;
  }
  // Model input, channels first: (1, C, window), oldest sample first.
  tensorData() {
    const out = new Float32Array(this.c * this.window);
    for (let t = 0; t < this.window; t++) {
      const src = ((this.pos + t) % this.window) * this.c;
      for (let ch = 0; ch < this.c; ch++) out[ch * this.window + t] = this.buf[src + ch];
    }
    return out;
  }
}

// int16 little-endian stream -> Float32Array (T*C), using per-channel scales.
export function decodeStream(arrayBuffer, scale) {
  const q = new Int16Array(arrayBuffer);
  const c = scale.length;
  const out = new Float32Array(q.length);
  for (let i = 0; i < q.length; i++) out[i] = q[i] * scale[i % c];
  return out;
}

// Phone sensors -> MotionSense channel order and units.
// MotionSense (CoreMotion): userAcceleration and gravity in g, rotationRate in rad/s,
// gravity pointing down. DeviceMotionEvent: m/s^2 and deg/s, and
// accelerationIncludingGravity reads +9.81 on z when the phone lies face up.
const G = 9.80665;
const DEG = Math.PI / 180;
export function fromDeviceMotion(e) {
  const a = e.acceleration || {};
  const ag = e.accelerationIncludingGravity || {};
  const r = e.rotationRate || {};
  const ax = a.x ?? 0, ay = a.y ?? 0, az = a.z ?? 0;
  return [
    ax / G, ay / G, az / G,
    (r.beta ?? 0) * DEG, (r.gamma ?? 0) * DEG, (r.alpha ?? 0) * DEG,
    -((ag.x ?? 0) - ax) / G, -((ag.y ?? 0) - ay) / G, -((ag.z ?? 0) - az) / G,
  ];
}

// Turns irregular sensor events into a fixed-rate stream by linear interpolation.
export class Resampler {
  constructor(fs) {
    this.dt = 1000 / fs;
    this.prev = null; // [t, sample]
    this.next = null; // time of the next output sample
  }
  // Returns the output samples (possibly none) up to time t (ms).
  add(t, sample) {
    const out = [];
    if (!this.prev || t - this.prev[0] > 500) {
      this.prev = [t, sample];
      this.next = t;
      return out;
    }
    const [t0, s0] = this.prev;
    while (this.next <= t) {
      const w = t > t0 ? (this.next - t0) / (t - t0) : 1;
      out.push(s0.map((v, i) => v + w * (sample[i] - v)));
      this.next += this.dt;
    }
    this.prev = [t, sample];
    return out;
  }
}
