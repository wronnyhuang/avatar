// node tests/reflex_live_page_test.cjs — page.html's own rigMsg / reflexLive (sliced, stubbed) + the hub's
// app/wire.py on the bytes it makes: the 'R' layout with and without the live list, the quiet rule, the off switches.
'use strict';
const fs = require('fs'), path = require('path'), {execFileSync} = require('child_process');
const ROOT = path.join(__dirname, '..');
const src = fs.readFileSync(path.join(ROOT, 'app/page.html'), 'utf8');
const code = src.slice(src.indexOf('function rigMsg('), src.indexOf('// learned-reaction mode'));
let fails = 0;
const check = (n, ok, d) => { console.log((ok ? 'PASS ' : 'FAIL ') + n + (d ? '  — ' + d : '')); if (!ok) fails++; };
const mk = (search, cfg) => {
  const Q = new URLSearchParams(search), S = {cfg};
  return new Function('Q', 'S', code + '\nreturn {rigMsg, reflexLive, RL};')(Q, S);
};
const names = ['smile', 'head_yaw', 'gaze_x', 'jaw_x_not_live', 'hand_r_y', 'brow_l'];
const a = [0.1, -0.25, 0.5, 0.3, 1.2, -0.05];

// layout: no live = the old bytes exactly; live = flags bit1 + [k][k x u16]
const P = mk('', {reflex_live: true});   // opt-in since avlat2
const old = P.rigMsg(12.345, a), withNull = P.rigMsg(12.345, a, null);
check('no live list: flags 0, 12 + 2n bytes (the old message)', old[1] === 0 && old.length === 12 + 2 * a.length && Buffer.compare(Buffer.from(old), Buffer.from(withNull)) === 0);
const lm = P.rigMsg(12.345, a, [1, 2, 4]);
check('live list: flags bit1, + 1 + 2k bytes', lm[1] === 2 && lm.length === 12 + 2 * a.length + 1 + 6 && lm[12 + 2 * a.length] === 3);

// the quiet rule: live only after RL.QUIET s without voice; positions = RL.COLS in names
let r = P.reflexLive(names, 1.0, true);
check('talking: no live list', r === null);
r = P.reflexLive(names, 1.2, false);
check('0.2 s after the voice: still none', r === null);
r = P.reflexLive(names, 1.31, false);
check('0.31 s after the voice: head_yaw, gaze_x, hand_r_y', JSON.stringify(r) === '[1,2,4]', JSON.stringify(r));
r = P.reflexLive(names, 0.2, false);
check('timeline restarted (rt jumps back): none until quiet again', r === null);
check('?reflexlive=0: none', mk('reflexlive=0', {}).reflexLive(names, 50, false) === null);
check('config reflex_live:false: none', mk('', {reflex_live: false}).reflexLive(names, 50, false) === null);
check('default (no flag, no config): none', mk('', {}).reflexLive(names, 50, false) === null);
check('?reflexlive=1: on', JSON.stringify(mk('reflexlive=1', {}).reflexLive(names, 50, false)) === '[1,2,4]');
check('?reflexlive=0 beats config true: none', mk('reflexlive=0', {reflex_live: true}).reflexLive(names, 50, false) === null);

// the hub's parser on these bytes
const PY = process.env.PYTHON || 'python3';
const hex = b => Buffer.from(b).toString('hex');
const out = execFileSync(PY, ['-I', '-c', `
import sys, json; sys.path.insert(0, ${JSON.stringify(path.join(ROOT, 'app'))})
import wire
res = []
for h in sys.argv[1:]:
    m = bytes.fromhex(h); t, v = wire.unpack_rig(m); res.append([t, v, wire.unpack_rig_live(m)])
print(json.dumps(res))`, hex(old), hex(lm)], {encoding: 'utf8'});
const [po, pl] = JSON.parse(out);
check('hub: old message -> no live', po[2] === null && po[0] === 12.345);
check('hub: live message -> same t and values (an old hub reads the same), live [1,2,4]',
  pl[0] === po[0] && JSON.stringify(pl[1]) === JSON.stringify(po[1]) && JSON.stringify(pl[2]) === '[1,2,4]', JSON.stringify(pl));
console.log(fails ? `FAIL: ${fails}` : 'OK');
process.exit(fails ? 1 : 0);
