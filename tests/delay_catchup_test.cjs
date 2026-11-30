// the voice delay steps inside SHORT pauses (voice.js createPlayout {catchup:true}).
// A synthetic reply (voiced phrases, 60-400 ms pauses, turn gaps) runs through the playout with a need that steps up mid-reply and
// back down; the DelayNode's automation is reconstructed and the output y(tau) = x(tau - N(tau)) is checked:
//  1) every switch of the node's delay repeats / skips ONLY digital silence (no audible artefact possible),
//  2) delayAtMs(t) is the delay every voiced sample is actually heard with (the page's frame slots use it: lips stay in sync),
//  3) the delay reaches the new need within the reply (not only at the next long silence), and the old rule is untouched when off.
//   node tests/delay_catchup_test.cjs
'use strict';
const fs = require('fs'), path = require('path'), assert = require('assert');
const src = fs.readFileSync(path.join(__dirname, '..', 'app', 'voice.js'), 'utf8');
const SR = 48000, TSR = 24000, SIL = 24 / 32768;
function load() {
  const nodes = [];
  class Port { constructor() { this.onmessage = null; } postMessage() {} }
  class FakeNode { constructor() { this.port = new Port(); nodes.push(this); this.gain = {value: 0, cancelScheduledValues() {}, setValueAtTime() {}, linearRampToValueAtTime() {}}; }
    connect(x) { return x || this; } disconnect() {} }
  const ctx = {sampleRate: SR, currentTime: 0, destination: new FakeNode(), audioWorklet: {addModule: async () => {}}, createGain: () => new FakeNode(),
    createDelay: () => { const n = new FakeNode(); const ev = n.ev = []; let v = 0;
      n.delayTime = {get value() { return v; }, set value(x) { v = x; ev.push([ctx.currentTime, x]); }, setValueAtTime(x, t) { ev.push([t, x]); }};
      ctx.delayNode = n; return n; }};
  const win = {};
  new Function('window', 'performance', 'AudioWorkletNode', 'URL', 'Blob', 'document', 'navigator', 'console', 'localStorage', src)(win, {now: () => ctx.currentTime * 1000}, FakeNode, {createObjectURL: () => 'b'}, class {}, {}, {}, console, {getItem: () => null, setItem() {}});
  return {AV: win.AvatarVoice, ctx, nodes};
}
// a reply-like signal on the 24 kHz tap timeline: phrases 0.4-1.6 s with 60-400 ms pauses, turn gaps of 2 s
function makeSignal(seed, secs) {
  let r = seed; const rnd = () => (r = (r * 1103515245 + 12345) % 2147483648) / 2147483648;
  const x = new Float32Array(Math.round(secs * TSR)); let i = Math.round(1.0 * TSR), ph = 0;
  while (i < x.length) {
    const turnEnd = i + Math.round((14 + 4 * rnd()) * TSR);   // long replies: the need steps land mid-reply
    while (i < turnEnd && i < x.length) {
      const n = Math.round((0.4 + 1.2 * rnd()) * TSR), f = 120 + 200 * rnd();
      for (let k = 0; k < n && i < x.length; k++, i++) { ph += 2 * Math.PI * f / TSR; x[i] = 0.3 * Math.sin(ph) * Math.min(1, k / 240, (n - k) / 240) + 0.002 * Math.sin(ph * 7.3); }
      i += Math.round((0.06 + 0.34 * rnd()) * TSR);
    }
    i += Math.round(2.0 * TSR);
  }
  return x;
}
async function run(catchup, needAt, secs) {
  const {AV, ctx, nodes} = load();
  const play = await AV.createPlayout(ctx, {connect() {}}, {delayMs: 300, maxMs: 1000, aecOut: false, catchup});
  const tap = nodes.find(n => n.port.onmessage);
  const x = makeSignal(7, secs);
  tap.port.onmessage({data: {t: 'started', ct: 0}});
  const nCh = Math.floor(x.length / 480);
  for (let k = 0; k < nCh; k++) {
    const t1 = (k + 1) * 480 / TSR; ctx.currentTime = t1 + 0.003;
    let pk = 0; for (let j = k * 480; j < (k + 1) * 480; j++) pk = Math.max(pk, Math.abs(x[j]));
    const silent = Math.round(pk * 32767) < 24;
    if (k % 2 === 0) play.setNeed(needAt(t1));      // a frame every 40 ms
    tap.port.onmessage({data: {t: 'c', s0: k * 480, silent, rms: 0, first: -1, ct: ctx.currentTime, pcm: null}});
  }
  return {play, ctx, x, ev: ctx.delayNode.ev.slice().sort((a, b) => a[0] - b[0])};
}
function N(ev, tau) { let v = ev.length ? ev[0][1] : 0; for (const [t, x] of ev) { if (t <= tau + 1e-9) v = x; else break; } return v; }
(async () => {
  const secs = 60;
  // need: 280 ms, steps to 520 ms at 12 s (mid-reply), down to 330 ms at 35 s
  const needAt = t => t < 12 ? 280 : t < 35 ? 520 : 330;
  const on = await run(true, needAt, secs);
  const x = on.x, ev = on.ev;
  // 1) each switch: the samples the read point jumps over (or repeats) are silent
  let sw = 0, bad = 0;
  for (let i = 1; i < ev.length; i++) {
    const [tau, n1] = ev[i], n0 = N(ev.slice(0, i), tau - 1e-6);
    if (Math.abs(n1 - n0) < 1e-9) continue; sw++;
    const a = tau - Math.max(n0, n1), b = tau - Math.min(n0, n1);   // input span (tap time) jumped / repeated
    for (let j = Math.floor(a * TSR) - 2; j <= Math.ceil(b * TSR) + 2; j++) if (j >= 0 && j < x.length && Math.abs(x[j]) >= SIL) { bad++; break; }
  }
  assert(sw >= 3, 'expected several in-pause steps, got ' + sw);
  assert.strictEqual(bad, 0, bad + ' of ' + sw + ' switches touched voiced samples');
  // 2) every voiced sample is heard at t + delayAtMs(t)
  let worst = 0, nv = 0;
  for (let j = 0; j < x.length; j += 7) {
    if (Math.abs(x[j]) < SIL) continue; nv++;
    const t = j / TSR, d = on.play.delayAtMs(t) / 1000, heard = t + d;
    const err = Math.abs(N(ev, heard) - d) * 1000;   // the node delay in force when it is heard (aec off: node = D, sample-rounded)
    worst = Math.max(worst, err);
  }
  assert(worst < 0.05, 'heard-delay mismatch ' + worst.toFixed(3) + ' ms');
  // 3) the delay followed the rise INSIDE the reply that started before 12 s (old rule: only after the reply)
  const st = on.play.stats();
  const riseAt = ev.find(([t, v]) => t > 12 && v > 0.45);
  assert(riseAt && riseAt[0] < 14.5, 'rise to the new need too late: ' + JSON.stringify(riseAt));
  assert(Math.abs(st.delay_ms - (330 * 1.0 + 30)) <= 40, 'final delay ' + st.delay_ms);
  // the old rule (off) on the same input: the rise waits for a whole-line silence
  const off = await run(false, needAt, secs);
  const riseOff = off.ev.find(([t, v]) => t > 12 && v > 0.45);
  assert(riseOff && riseOff[0] > 15, 'old rule rose mid-reply? ' + JSON.stringify(riseOff)); assert.strictEqual(off.play.catchup, false); assert.strictEqual(off.play.delayAtMs(5), off.play.delayMs());
  console.log('delay_catchup_test: OK  switches', sw, 'voiced samples checked', nv, 'worst heard-delay err', worst.toFixed(3), 'ms',
    '| rise reached at', riseAt[0].toFixed(2), 's (catch-up) vs', riseOff ? riseOff[0].toFixed(2) : '-', 's (old rule) | stats', JSON.stringify(st.catchup && {ups: st.catchup.ups, downs: st.catchup.downs}));
})().catch(e => { console.error('FAIL', e && e.stack || e); process.exit(1); });
