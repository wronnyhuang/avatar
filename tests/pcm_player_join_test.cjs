// the Gemini PcmPlayer worklet (voice.js) — chunk joins. A 24 kHz tone split into Gemini-sized chunks is played
// at 48 kHz; the output is compared with the ideal (linearly interpolated continuous) signal. join:true must match it everywhere
// (no dropped sample at a join, no click train), join:false is the old path (one sample dropped per chunk). Also the playback
// stats (queue depth ahead of playback, gaps inside a reply).
//   node tests/pcm_player_join_test.cjs
'use strict';
const fs = require('fs'), path = require('path'), assert = require('assert');
const src = fs.readFileSync(path.join(__dirname, '..', 'app', 'voice.js'), 'utf8');
const W = src.slice(src.indexOf('const WORKLET = `') + 17, src.indexOf('`;', src.indexOf('const WORKLET = `')));
function player(join, sr) {
  const reg = {}; const G = {currentTime: 0};
  class AWP { constructor() { this.port = {postMessage: m => { if (m && m.st) G.st = m.st; }, onmessage: null}; } }
  new Function('AudioWorkletProcessor', 'registerProcessor', 'sampleRate', 'G', W.replace(/currentTime/g, 'G.currentTime') + '\n;')(AWP, (n, c) => { reg[n] = c; }, sr, G);
  const p = new reg['avatar-pcm-player']({processorOptions: {join}}); p.G = G; return p;
}
function play(join, chunks, n, sr, feedAt) {
  const p = player(join, sr), out = new Float32Array(n), o = new Float32Array(128); let ci = 0;
  for (let q = 0; q * 128 < n; q++) {
    p.G.currentTime = q * 128 / sr;
    while (ci < chunks.length && feedAt(ci) <= p.G.currentTime) p.port.onmessage({data: chunks[ci++]});
    p.process([], [[o]]); out.set(o.subarray(0, Math.min(128, n - q * 128)), q * 128);
  }
  return {out, st: p.G.st};
}
const SR = 48000, F = 523, N24 = 24000 * 2, x = new Int16Array(N24);
for (let i = 0; i < N24; i++) x[i] = Math.round(12000 * Math.sin(2 * Math.PI * F * i / 24000));
const CH = 960, chunks = []; for (let i = 0; i < N24; i += CH) chunks.push(x.slice(i, i + CH));
const n = Math.floor((N24 - 2 * CH) * SR / 24000);
const ideal = i => { const p = i * 24000 / SR, k = Math.floor(p), f = p - k; return (x[k] * (1 - f) + x[k + 1] * f) / 32768; };
function score(out) { let maxErr = 0, maxErrJoin = 0; for (let i = 0; i < n; i++) { const e = Math.abs(out[i] - ideal(i)); maxErr = Math.max(maxErr, e); } return maxErr; }
const ahead = ci => (ci - 10) * CH / 24000;            // a burst: chunks arrive 10 chunks (400 ms) ahead of playback
const A = play(true, chunks, n, SR, ahead), B = play(false, chunks, n, SR, ahead);
const eA = score(A.out), eB = score(B.out);
// click: the largest second difference anywhere vs the tone's own (a dropped sample at a join is a kink in the waveform)
const d2 = out => { let m = 0; for (let i = 1; i < n - 1; i++) m = Math.max(m, Math.abs(out[i + 1] - 2 * out[i] + out[i - 1])); return m; };
const ref = (() => { let m = 0; for (let i = 1; i < n - 1; i++) m = Math.max(m, Math.abs(ideal(i + 1) - 2 * ideal(i) + ideal(i - 1))); return m; })();
const kA = d2(A.out) / ref, kB = d2(B.out) / ref;
assert(kA < 1.01, 'join:true has a kink ' + kA.toFixed(2) + 'x the tone'); assert(kB > 1.5, 'old path kink sanity ' + kB.toFixed(2));
const db = e => (20 * Math.log10(e / (12000 / 32768))).toFixed(1);
assert(eA < 1e-6, 'join:true deviates from the ideal signal by ' + eA);
assert(eB > 1e-3, 'join:false should show the old dropped-sample error (sanity), got ' + eB);
// stats: depth ahead ~400 ms; a 200 ms gap inside the reply is one underrun
assert(A.st && A.st.depth_ms.p50 >= 300 && A.st.depth_ms.p50 <= 460, 'depth ' + JSON.stringify(A.st));
const gapAt = ci => ci < 20 ? ci * CH / 24000 - 0.4 : ci * CH / 24000 - 0.4 + 0.2 + 0.4 + (ci === 20 ? 0 : 0);
const G2 = play(true, chunks.slice(0, 30), Math.floor(1.6 * SR), SR, ci => ci < 20 ? 0 : 0.8 + 0.2);
assert.strictEqual(G2.st.under, 1, 'one gap inside the reply: ' + JSON.stringify(G2.st));
console.log('pcm_player_join_test: OK  largest 2nd difference / tone own: join ' + kA.toFixed(2) + 'x, old ' + kB.toFixed(2) + 'x | max error vs ideal: join ' + eA.toExponential(1) + ' (' + (eA ? db(eA) : '-inf') + ' dB re tone), old ' + eB.toExponential(2) + ' (' + db(eB) + ' dB re tone)',
  '| stats', JSON.stringify(A.st.depth_ms), 'gap test under', G2.st.under, G2.st.under_ms + ' ms');
