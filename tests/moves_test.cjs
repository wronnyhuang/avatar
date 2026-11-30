// node tests/moves_test.cjs — (1) dance styles read as whole words (no "/cha/ in charleston"), (2) a style
// with no routine goes to the planner (moves.js styleKnown / matcherDefer, its twin app/planner.py style_known: parity), (3) a
// pose / arm or head gesture under a whole-body move that drives those parts waits for the move (motion.js seqParts), and every
// switch off = the old behaviour.
'use strict';
const fs = require('fs'), path = require('path'), {execFileSync} = require('child_process');
const ROOT = path.join(__dirname, '..');
const loadSrc = rel => { const mod = {exports: {}}; new Function('module', 'exports', fs.readFileSync(path.join(ROOT, rel), 'utf8'))(mod, mod.exports); return mod.exports; };
const L = loadSrc('app/moves.js'); globalThis.AvatarMovesLib = L;
const MO = loadSrc('app/motion.js');
let fails = 0, passes = 0;
const check = (n, ok, d) => { console.log((ok ? 'PASS ' : 'FAIL ') + n + (d ? '  — ' + d : '')); if (ok) passes++; else fails++; };
// 1. whole words
const R = {charleston: null, 'cha cha slide': null, wrap: null, funeral: null, mechanic: null, breakfast: null, slowpoke: null, flapper: null,
  joystick: null, cheerleader: null, '1970s': 'disco', 'funky chicken': 'disco', android: 'robot', groovy: 'disco', 'hip hop': 'hiphop', hip_hop: 'hiphop',
  celebration: 'happy', bird: 'chicken', robot: 'robot', salsa: 'salsa', 'slow waltz': null, tango: null, '': null};
const bad = Object.entries(R).filter(([s, w]) => L.danceStyle(s) !== w);
check('dance styles read as whole words (substring traps -> no routine)', !bad.length, bad.map(([s]) => `${s}->${L.danceStyle(s)}`).join(', '));
L.setKwBound(false);
check('?kwbound=0: the old substring table (charleston -> salsa)', L.danceStyle('charleston') === 'salsa');
L.setKwBound(true);
// 2. unknown style -> planner, + parity with planner.py
const ST = [['dance', 'charleston'], ['dance', 'bhangra'], ['dance', 'sad'], ['dance', 'circle'], ['dance', 'crazy'], ['dance', 'robot'], ['walk', 'penguin'], ['walk', 'march'],
  ['spin', 'ballerina'], ['bow', 'curtsy'], ['lie_down', 'back'], ['hop', 'rabbit'], ['dance', ''], ['boogie', 'tango'], ['dance', 'hip_hop'], ['jump', 'frog']];
const js = ST.map(([n, s]) => L.styleKnown(n, s));
const py = JSON.parse(execFileSync(process.env.PYTHON || 'python3', ['-I', '-c',
  'import sys,json; sys.path.insert(0, sys.argv[1]); import planner; print(json.dumps([planner.style_known(n, s) for n, s in json.loads(sys.argv[2])]))', path.join(ROOT, 'app'), JSON.stringify(ST)], {encoding: 'utf8'}));
check('styleKnown: named dances / manners with no routine are unknown', JSON.stringify(js) === JSON.stringify([false, false, false, true, true, true, false, true, false, true, true, false, true, false, true, false]), JSON.stringify(js));
check('planner.py style_known == moves.js styleKnown', JSON.stringify(js) === JSON.stringify(py), JSON.stringify(py));
check('matcherDefer: only the unknown-style move', JSON.stringify(L.matcherDefer([{action: 'move', name: 'dance', style: 'bhangra'}, {action: 'pose', name: 'cover_eyes'}, {action: 'move', name: 'spin'}]).map(c => c.style)) === '["bhangra"]');
L.setUnkStyle(false);
check('?unkstyle=0: every style known (the old generic fallback)', L.styleKnown('dance', 'bhangra') && !L.matcherDefer([{action: 'move', name: 'dance', style: 'bhangra'}]).length);
L.setUnkStyle(true);
// 3. a pose under a dance waits for the dance
const props = JSON.parse(fs.readFileSync(path.join(ROOT, 'renderer/animals/muse.props.json'), 'utf8'));
const body = JSON.parse(fs.readFileSync(path.join(ROOT, 'renderer/animals/muse.body.json'), 'utf8'));
const COVER = {action: 'pose', name: 'cover_eyes', side: 'both', targets: {hand_l_x: -0.35, hand_l_y: 1, hand_l_z: 0.45, hand_l_open: 1, hand_r_x: -0.35, hand_r_y: 1, hand_r_z: 0.45, hand_r_open: 1}, parts: ['hand_l', 'hand_r'], hold: true, ease_ms: 400};
function run(cmds, seqParts, secs = 14) {
  const m = MO.createMotion({seed: 5049, preset: 'default', idle2: false, seqParts}); m.setProps(JSON.parse(JSON.stringify(props)), JSON.parse(JSON.stringify(body)), 'muse');
  const face = {present: true, x: 0.05, y: 0.02, z: 0.45, yaw: 0, pitch: 0, roll: 0, blend: {}}, ev = [];
  if (m.onEvent) m.onEvent(e => ev.push(e));
  let o; const st = () => { o = m.step(1 / 30, {features: {t: m.now(), face, attending: true, hands: []}}); };
  for (let i = 0; i < 30; i++) st();
  const res = cmds.map(c => m.command(JSON.parse(JSON.stringify(c)), {src: 'matcher'}));
  const tr = []; for (let i = 0; i < secs * 30; i++) { st(); tr.push({ly: o.hand_l_y, ry: o.hand_r_y, lz: o.hand_l_z, rz: o.hand_r_z}); }
  return {res, tr};
}
const covered = tr => { let n = 0, best = 0; for (const f of tr) { n = f.ly > 0.85 && f.ry > 0.85 && f.lz > 0.7 && f.rz > 0.7 ? n + 1 : 0; best = Math.max(best, n); } return best / 30; };
const on = run([{action: 'move', name: 'dance'}, COVER], undefined), off = run([{action: 'move', name: 'dance'}, COVER], false);
check('dance + cover eyes: the eyes are covered after the dance (>= 1 s held)', covered(on.tr.slice(150)) >= 1, `${covered(on.tr.slice(150)).toFixed(2)} s; queued=${!!on.res[1].queued}`);
check('dance + cover eyes: the pose answer says it waits for the move', !!on.res[1].queued && /once the move/.test(on.res[1].did || ''), on.res[1].did);
check('seqParts:false = the old behaviour (played at once, masked)', !off.res[1].queued && covered(off.tr.slice(150)) < 0.5, `${covered(off.tr.slice(150)).toFixed(2)} s`);
const alone = run([COVER], undefined, 4);
check('a pose with no move plays at once (not queued)', !alone.res[0].queued && covered(alone.tr) >= 1);
const walk = run([{action: 'move', name: 'walk'}, {action: 'gesture', name: 'wave', side: 'l', parts: ['hand_l'], repeat: 3, duration_ms: 2200}], undefined, 4);
check('walk + wave: the walk leaves the paws free -> the wave plays at once', !walk.res[1].queued);
const stop = (() => { const m = MO.createMotion({seed: 1, preset: 'default', idle2: false}); m.setProps(JSON.parse(JSON.stringify(props)), JSON.parse(JSON.stringify(body)), 'muse');
  const face = {present: true, x: 0, y: 0, z: 0.45, yaw: 0, pitch: 0, roll: 0, blend: {}}; const st = () => m.step(1 / 30, {features: {t: m.now(), face, attending: true, hands: []}});
  for (let i = 0; i < 10; i++) st(); m.command({action: 'move', name: 'dance'}, {src: 'matcher'}); const r = m.command(COVER, {src: 'matcher'}); for (let i = 0; i < 15; i++) st(); m.command({action: 'stop'}, {src: 'voice'});   // (a stop in the same frame as the dance crashes the engine on the base too: reported)
  let o; for (let i = 0; i < 300; i++) o = st(); return {q: r.queued, ly: o.hand_l_y}; })();
check('stop drops a waiting pose', stop.q && stop.ly < 0.6, JSON.stringify(stop));
{ // one request's parts on the same paws / head play one after the other
  const ns = run([{action: 'gesture', name: 'nod', parts: ['head'], repeat: 2, duration_ms: 1200}, {action: 'gesture', name: 'shake_head', parts: ['head'], repeat: 2, duration_ms: 1300}], undefined, 4);
  check('nod then shake: the shake waits for the nod', !ns.res[0].queued && !!ns.res[1].queued && /shaking its head/.test(ns.res[1].did || ''), ns.res[1].did);
  const cd = run([COVER, {action: 'move', name: 'dance'}], undefined, 12);
  check('cover eyes then dance: the eyes are covered first (>= 1 s), then the dance', covered(cd.tr.slice(0, 60)) >= 1 && !!cd.res[1].queued && covered(cd.tr.slice(90)) < 0.3, `${covered(cd.tr.slice(0, 60)).toFixed(2)} s / after ${covered(cd.tr.slice(90)).toFixed(2)} s`);
  const ca = run([{action: 'pose', name: 'cross_arms', side: 'both', targets: {hand_l_x: -0.4, hand_l_y: 0.25, hand_l_z: 0.3, hand_l_open: 0.2, hand_r_x: -0.4, hand_r_y: 0.22, hand_r_z: 0.35, hand_r_open: 0.2}, parts: ['hand_l', 'hand_r'], hold: true, ease_ms: 450}, {action: 'expression', name: 'angry', intensity: 0.8, hold: true}], undefined, 3);
  const ca0 = run([{action: 'pose', name: 'cross_arms', side: 'both', targets: {hand_l_x: -0.4, hand_l_y: 0.25, hand_l_z: 0.3, hand_l_open: 0.2, hand_r_x: -0.4, hand_r_y: 0.22, hand_r_z: 0.35, hand_r_open: 0.2}, parts: ['hand_l', 'hand_r'], hold: true, ease_ms: 450}], undefined, 3);
  const d = Math.max(...ca.tr.map((f, i) => Math.abs(f.ly - ca0.tr[i].ly) + Math.abs(f.ry - ca0.tr[i].ry)));
  check('cross arms and look angry: the angry body phrase leaves the held arms alone', d < 0.05, d.toFixed(3));
  const sp = run([{action: 'move', name: 'spin'}, {action: 'gesture', name: 'wink', side: 'l', parts: ['eyes'], repeat: 1, duration_ms: 600}], undefined, 2);
  check('spin and wink: a face gesture is not held back', !sp.res[1].queued);
}
{ // the pending-move table (moves.js PAWS_FREE) never calls a move's paws free when the started move drives them
  const wrong = [];
  for (const n of L.MOVE_NAMES) {
    const m = MO.createMotion({seed: 2, preset: 'default', idle2: false}); m.setProps(JSON.parse(JSON.stringify(props)), JSON.parse(JSON.stringify(body)), 'muse');
    const face = {present: true, x: 0, y: 0, z: 0.45, yaw: 0, pitch: 0, roll: 0, blend: {}}; const st = () => m.step(1 / 30, {features: {t: m.now(), face, attending: true, hands: []}});
    for (let i = 0; i < 10; i++) st(); m.command({action: 'move', name: n}, {src: 'voice'});
    const pre = m.engine.armsDriven(); for (let i = 0; i < 3; i++) st(); const now = m.engine.armsDriven();
    for (const k of ['l', 'r', 'head']) if (now[k] && !pre[k]) wrong.push(n + ':' + k);
  }
  check('pending-move paw table agrees with every started move', !wrong.length, wrong.join(' '));
}
console.log(`\n${passes}/${passes + fails} passed`);
process.exit(fails ? 1 : 0);
