// the framing director (moves.js camDirect, the last camera stage). With the renderer's camera on config.body
// (render_camera, as app.load_char_files sends it), Muse / Juno keep the head (+ working / raised paws, the held thing) in
// frame through a walk from the gift box to the board station view, a show + put back, a jump / flip (primed like the page's
// start gate), with no camera cut; ?camdir=0 gives exactly the frames of a body without render_camera.
'use strict';
const assert = require('assert'), fs = require('fs'), path = require('path');
const load = require('./load.cjs');
const ROOT = path.join(__dirname, '..');
function filesFor(c) {
  const A = path.join(ROOT, 'renderer', 'animals');
  const body = JSON.parse(fs.readFileSync(c === 'muse' ? path.join(A, 'muse.body.json') : path.join(ROOT, 'renderer', 'humans', c, c + '.body.json')));
  const props = JSON.parse(fs.readFileSync(path.join(A, 'muse.props.json')));
  const ac = JSON.parse(fs.readFileSync(path.join(A, c + '.json')));
  return {body, props, cam: {camera: ac.camera, ground_y: (ac.set_params || {}).ground_y !== undefined ? ac.set_params.ground_y : ac.ground_y}};
}
function run(c, qs, withCam) {
  globalThis.location = {search: qs};
  const Moves = load('app/moves.js'); globalThis.AvatarMovesLib = Moves;
  const M = load('app/motion.js');
  const f = filesFor(c), body = withCam ? Object.assign({}, f.body, {render_camera: f.cam}) : f.body;
  const m = M.createMotion({seed: 9, preset: 'default'});
  m.setProps(f.props, body, c);
  const face = {present: true, x: 0.05, y: 0.02, z: 0.45, yaw: 0, pitch: 0, roll: 0, blend: {}};
  const rows = [];
  const step = n => { for (let i = 0; i < n; i++) { const o = m.step(1 / 30, {features: {t: m.now(), face, attending: true, hands: []}}); const E = m.engine.E;
    rows.push({z: o.cam_zoom, x: o.cam_x, y: o.cam_y, head: m.engine.kit.toWorld(E.body.head)}); } };
  const idle = maxS => { step(4); for (let i = 0; i < maxS * 30; i++) { step(1); const E = m.engine.E; if (!E.move && !E.chain && !E.jobs.length && !E.queue && !E.oqueue) return; } };
  const O = (verb, name) => ({action: 'object', verb, object: {name}});
  step(30);
  m.command(O('pick_up', 'gift_box'), {src: 'test'}); idle(45);
  m.setView('board'); m.command({action: 'move', name: 'walk', args: {to: 'board'}}, {src: 'test'}); m.command(O('put_down', 'gift_box'), {src: 'test'}); idle(40);
  m.setView(null); m.command({action: 'move', name: 'come_back'}, {src: 'test'}); idle(30);
  m.command(O('pick_up', 'ball'), {src: 'test'}); idle(45); m.command(O('show', 'ball'), {src: 'test'}); idle(20); step(20); m.command(O('put_back', 'ball'), {src: 'test'}); idle(45);
  m.command({action: 'move', name: 'come_back'}, {src: 'test'}); idle(30);
  for (const mv of ['jump', 'backflip']) { const cmd = {action: 'move', name: mv}; if (m.engine.camPrime) m.engine.camPrime(cmd, 6); step(30); m.command(cmd, {src: 'test'}); idle(25); step(30); }
  return {rows, E: m.engine.E};
}
const res = {};
for (const c of ['muse', 'junor']) {
  const off = run(c, '?camdir=0', true), none = run(c, '', false), on = run(c, '', true);
  // off switch / no camera on the body: the frames of the old build exactly
  assert.strictEqual(off.rows.length, none.rows.length, c + ': same timeline');
  let dOff = 0; for (let i = 0; i < off.rows.length; i++) dOff = Math.max(dOff, Math.abs(off.rows[i].z - none.rows[i].z), Math.abs(off.rows[i].x - none.rows[i].x), Math.abs(off.rows[i].y - none.rows[i].y));
  assert(dOff === 0, `${c}: ?camdir=0 = no director (max diff ${dOff})`);
  // on: the head inside the frame on every frame, no cut (per-frame focal change < 5 %, aim change small)
  const Md = on.E.camM; assert(Md, c + ': the camera model came up from render_camera');
  const rb = filesFor(c).body, hr = Math.max(...rb.head_radii_scene) / rb.H;   // the head's own radius (its crown)
  let out = 0, outOff = 0, maxLk = 0, maxPan = 0;
  const inside = (r) => { const V = Md.view(r.z, r.x, r.y); const a = Md.tan([r.head[0], r.head[1] + hr, r.head[2]]), b = Md.tan(r.head);
    return a && b && Math.abs(b[0] - V.ax) <= V.hx && Math.abs(a[1] - V.ay) <= V.hy && Math.abs(b[1] - V.ay) <= V.hy; };
  for (let i = 1; i < on.rows.length; i++) {
    const r = on.rows[i], p = on.rows[i - 1];
    if (!inside(r)) out++;
    if (!inside(off.rows[i])) outOff++;
    maxLk = Math.max(maxLk, Math.abs(Md.lkOf(r.z) - Md.lkOf(p.z))); maxPan = Math.max(maxPan, Math.abs(r.x - p.x), Math.abs(r.y - p.y));
  }
  res[c] = {frames: on.rows.length, head_out_on: out, head_out_off: outOff, max_dlogfocal: +maxLk.toFixed(4), max_dpan: +maxPan.toFixed(4)};
  assert(out === 0, `${c}: head left the frame on ${out} frames (off: ${outOff})`);
  assert(maxLk < 0.05, `${c}: a zoom cut (per-frame log focal step ${maxLk})`);
  assert(maxPan < 0.07, `${c}: a pan cut (> ~1.2 deg in one frame) (per-frame step ${maxPan})`);
}
console.log('camdir_test OK', JSON.stringify(res));
