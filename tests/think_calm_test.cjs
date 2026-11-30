// thinking poses must not read as a held negative face. Three synthetic cases modelled on a real session's audit
// (a worried face 11.5 s after a backflip while both people laughed; a sad face 8 s while Muse drew and talked):
//   A. a thinking pose asked for while a library move plays (the wait is already over) -> refused, nothing after it lands
//   B. a thinking pose on while his mirrored smile is on Muse's face -> the knit gives way
//   C. a thinking pose on while Muse talks -> the knit gives way
// Metric per case: seconds of a NEGATIVE-READING face (brow_knit > 0.15) in the window.
//   node tests/think_calm_test.cjs [--json]      (?thinkcalm=0 / config thinkCalm:false = the old behaviour)
'use strict';
globalThis.AvatarAffectLib = require('./load.cjs')('app/affect.js');   // the page loads affect.js beside motion.js (m.affect needs it)
const {makeMuse} = require('./muse_lib.cjs');
const DT = 1 / 30, OFF = process.env.THINKCALM === '0';
const neg = o => o.brow_knit > 0.15;   // a knit brow reads worried / sad / confused (with or without a smile under it)
function run(c) {
  const X = makeMuse(5, OFF ? {config: {thinkCalm: false}} : {});
  const m = X.m, face = {present: true, x: 0.05, y: 0.02, z: 0.45, yaw: 0, pitch: 0, roll: 0, blend: {}};
  let n = 0, longest = 0, run = 0, think = null;
  for (let i = 0; i < 14 * 30; i++) {
    const t = i * DT, spk = c === 'C' && t >= 2 && t < 10;
    if (i === 15) { if (c === 'A') m.command({action: 'move', name: 'backflip'}, {src: 'tool'}); else think = m.think({variant: c === 'B' ? 'chin' : 'away'}); }
    if (c === 'A' && i === 21) think = m.think({variant: 'chin'});
    if (c === 'B' && t >= 2 && t < 10 && i % 18 === 0) m.affect({label: 'warm smile', v: 0.6, a: 0.3, d: 0.15, intensity: 0.92, hold_s: 2.5, source: 'mirror', stage: 'mirror'});
    const o = m.step(DT, {features: {t: m.now(), face, attending: true, hands: []}, avatarVoice: spk ? {rms: 0.1, voiced: true, pitch: 190} : {rms: 0, voiced: false}, speaking: spk});
    const inWin = c === 'A' ? t >= 1 : t >= 2 && t < 10;
    if (inWin && neg(o)) { n++; run++; longest = Math.max(longest, run); } else run = 0;
  }
  return {case: c, think_ok: !!(think && think.ok), negative_s: +(n * DT).toFixed(2), longest_negative_s: +(longest * DT).toFixed(2)};
}
const R = ['A', 'B', 'C'].map(run);
if (process.argv.includes('--json')) { console.log(JSON.stringify(R)); process.exit(0); }
let fail = 0; const ok = (name, c, d) => { console.log((c ? 'PASS ' : 'FAIL ') + name + (d ? '  — ' + d : '')); if (!c) fail++; };
const [A, B, C] = R;
if (OFF) { console.log(JSON.stringify(R)); process.exit(0); }
ok('A: no thinking pose once a library move plays', !A.think_ok && A.negative_s < 0.5, JSON.stringify(A));
ok('B: his smile on the face takes the thinking knit away (once it is on: ~1 s rise)', B.negative_s < 1.5, JSON.stringify(B));
ok('C: Muse talking takes the thinking knit away', C.negative_s < 1.0, JSON.stringify(C));
process.exit(fail ? 1 : 0);
