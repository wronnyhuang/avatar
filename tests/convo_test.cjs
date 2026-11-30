// Gemini Live turn-taking on the wire (app/voice.js scripted transport, fake clock, no vendor):
// the half-turn drop (a reply arriving while he speaks again), its 2-in-a-row cap and off switch, the S3a counters, and the
// see_camera two-step (result 'looking' -> the frame -> one silent turn asking for the answer). node tests/convo_test.cjs
'use strict';
const fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, '..');
let fails = 0, passes = 0;
const check = (name, ok, d) => { if (ok) passes++; else fails++; console.log((ok ? 'PASS ' : 'FAIL ') + name + (!ok && d !== undefined ? '  — ' + JSON.stringify(d) : '')); };
function makeClock() {
  const C = {t: 1000, q: [], n: 0};
  C.now = () => C.t; C.set = (f, ms) => { const id = ++C.n; C.q.push({id, at: C.t + Math.max(0, +ms || 0), f}); return id; };
  C.clear = id => { C.q = C.q.filter(x => x.id !== id); };
  C.advance = ms => { const end = C.t + ms; for (;;) { C.q.sort((a, b) => a.at - b.at || a.id - b.id); const x = C.q[0]; if (!x || x.at > end) break; C.q.shift(); C.t = Math.max(C.t, x.at); x.f(); } C.t = end; };
  return C;
}
async function makeV(extra) {
  const clock = makeClock(), w = {};
  new Function('window', 'performance', 'setTimeout', 'clearTimeout', fs.readFileSync(path.join(ROOT, 'app/voice.js'), 'utf8'))(w, {now: clock.now}, clock.set, clock.clear);
  const ctx = {gains: [], currentTime: 0, createGain() { const g = {connect() { return g; }, disconnect() {}, gain: {value: 1}}; this.gains.push(g); return g; }};
  const X = {clock, sent: [], said: [], ints: 0, calls: []};
  X.v = w.AvatarVoice.createVoice(Object.assign({mode: 'gemini', ctx, transport: {send: ev => X.sent.push(JSON.parse(JSON.stringify(ev)))},
    onInterrupt: () => { X.ints++; },
    onCall: (name, args) => { X.calls.push(name); return X.onCall ? X.onCall(name, args) : {ok: true}; },
    onTranscript: (who, text, fin) => { if (who === 'avatar' && text && fin) X.said.push(text); }}, extra || {}));
  await X.v.start();
  return X;
}
const AUDIO = {inlineData: {mimeType: 'audio/pcm;rate=24000', data: Buffer.from(new Int16Array(480).fill(3000).buffer).toString('base64')}};
function reply(X, text) {          // one model turn: 3 audio chunks + its words, then turnComplete
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}}});
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}, outputTranscription: {text}}});
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}}});
  X.v.feed({serverContent: {turnComplete: true}});
}
const tt = X => X.v.stats().turntaking;
(async () => {

{ // a reply that arrives while he is quiet: untouched
  const X = await makeV();
  X.v.feed({serverContent: {inputTranscription: {text: 'Tell me a joke.'}}});
  reply(X, 'Why did the chicken cross the road?');
  check('quiet him: the reply plays (captioned, no interrupt, no drop)', X.said.length === 1 && X.ints === 0 && tt(X).half_drops === 0 && tt(X).replies === 1, tt(X));
}
{ // he is speaking again when the reply's first audio arrives: dropped, never captioned
  const X = await makeV();
  X.v.feed({serverContent: {inputTranscription: {text: 'Could you'}}});
  X.v.feed({type: 'test.mic_speaking', on: true});
  reply(X, 'Could you please finish your sentence?');
  check('he speaks again: the half-turn reply is dropped (no caption, playout flushed once)', X.said.length === 0 && X.ints === 1 && tt(X).half_drops === 1, {said: X.said, ints: X.ints, tt: tt(X)});
  X.v.feed({type: 'test.mic_speaking', on: false});
  X.v.feed({serverContent: {inputTranscription: {text: ' could you tell me about the moon?'}}});
  reply(X, 'The moon is about 384,000 km away.');
  check('…and his full sentence gets its reply', X.said.length === 1 && /moon/.test(X.said[0]) && tt(X).replies === 1, X.said);
  check('S3a: the short input of the dropped turn is not counted as a reply to a fragment', tt(X).short_in === 0, tt(X));
}
{ // he resumes AFTER the first chunks arrived but before the voice is audible (the playout holds it ~0.6 s): dropped too
  const X = await makeV();
  X.v.feed({serverContent: {inputTranscription: {text: 'Could you'}}});
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}, outputTranscription: {text: 'What can I help you with?'}}});
  X.clock.advance(200); X.v.feed({type: 'test.mic_speaking', on: true}); X.clock.advance(100);
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}}}); X.v.feed({serverContent: {turnComplete: true}});
  check('resumed during the playout hold: dropped (flushed), counted', tt(X).half_drops === 1 && X.ints === 1, tt(X));
}
{ // once its voice is audible, his voice is a barge-in (the gate's business), never a half-turn drop
  let aud = false; const X = await makeV({audible: () => aud});
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}}}); X.clock.advance(100); aud = true; X.clock.advance(100);
  X.v.feed({type: 'test.mic_speaking', on: true}); X.clock.advance(200);
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}, outputTranscription: {text: 'Sure thing.'}}}); X.v.feed({serverContent: {turnComplete: true}});
  check('audible first: not dropped', tt(X).half_drops === 0 && X.said.length === 1, tt(X));
}
{ // speech that never stops (background talk the meter takes for him): at most 2 drops in a row
  let aud = false; const X = await makeV({audible: () => aud});
  X.v.feed({type: 'test.mic_speaking', on: true});
  for (let i = 0; i < 4; i++) { X.v.feed({serverContent: {inputTranscription: {text: 'blah blah'}}}); reply(X, 'Reply ' + i + '.'); }
  check('cap: 2 drops, then replies play while he never goes quiet', tt(X).half_drops === 2 && X.said.length === 2 && tt(X).half_kept_cap === 1, tt(X));
  X.v.feed({type: 'test.mic_speaking', on: true}); aud = true; reply(X, 'Heard over the noise.'); aud = false;
  X.v.feed({type: 'test.mic_speaking', on: true}); reply(X, 'Still noisy.');
  check('cap holds while every reply arrives over his (background) voice', tt(X).half_drops === 2, tt(X));
  X.v.feed({type: 'test.mic_speaking', on: false}); aud = true; reply(X, 'Normal reply.'); aud = false;
  X.v.feed({type: 'test.mic_speaking', on: true}); reply(X, 'Half-turn reply.');
  check('cap lifted by a reply that was heard: the next half turn is dropped again', tt(X).half_drops === 3, tt(X));
}
{ // a fast reply while the meter has not yet closed his turn (his last sound 300 ms ago): plays
  const X = await makeV();
  X.v.feed({type: 'test.mic_speaking', on: true, agoS: 0.3});
  reply(X, 'Sure!');
  check('a fast reply 300 ms after his last sound is not a half turn (plays, no added wait)', X.said.length === 1 && tt(X).half_drops === 0, tt(X));
}
{ // a tap mid-reply: the rest of the Gemini turn is not played (it kept arriving and playing before)
  const X = await makeV();
  X.v.feed({serverContent: {inputTranscription: {text: 'Tell me a long story.'}}});
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}, outputTranscription: {text: 'Once upon a time '}}});
  X.v.openMic(2500);
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}, outputTranscription: {text: 'there was a cat.'}}});
  X.v.feed({serverContent: {turnComplete: true}});
  check('tap: the rest of the reply is dropped (its words never captioned)', !X.said.some(t => /cat/.test(t)) && tt(X).tap_drops === 1, {said: X.said, tt: tt(X)});
  X.v.feed({serverContent: {inputTranscription: {text: 'Okay, a short one then.'}}}); reply(X, 'A cat napped.');
  check('…and the next reply plays', X.said.some(t => /napped/.test(t)), X.said);
}
{ // self-echo: 1-3 words it just said, heard back while its voice was audible -> no reply to them
  const X = await makeV();
  X.v.feed({serverContent: {inputTranscription: {text: 'Tell me about Barnaby.'}}});
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}, outputTranscription: {text: 'Barnaby is a brave little mouse.'}}});
  X.v.onAvatarChunk(0, false, 0, 0, 0, 0, 0);            // its voice audible now
  X.v.feed({serverContent: {interrupted: true}});
  X.v.feed({serverContent: {inputTranscription: {text: 'Barnaby'}}}); X.v.feed({serverContent: {turnComplete: true}});
  reply(X, 'Barnaby is a great name!');
  check('self-echo: the reply to its own word is dropped', tt(X).echo_drops === 1 && !X.said.some(t => /great name/.test(t)), {tt: tt(X), said: X.said});
  X.clock.advance(3000);
  X.v.feed({serverContent: {inputTranscription: {text: 'What is a mouse?'}}}); reply(X, 'A small furry animal.');
  check('…a real question after it is answered (4 words; not all its words)', X.said.some(t => /furry/.test(t)), X.said);
  const Z = await makeV();
  Z.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}, outputTranscription: {text: 'Do you like cats or dogs?'}}}); Z.v.onAvatarChunk(0, false, 0, 0, 0, 0, 0);
  Z.v.feed({serverContent: {turnComplete: true}}); Z.clock.advance(1800);
  Z.v.feed({serverContent: {inputTranscription: {text: 'Dogs.'}}}); reply(Z, 'Dogs are wonderful!');
  check('a one-word answer to its own question (after it stopped, nothing cut) is answered', Z.said.some(t => /wonderful/.test(t)) && !tt(Z).echo_drops, tt(Z));
  const Y = await makeV({echoDrop: false});
  Y.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}, outputTranscription: {text: 'Here goes nothing.'}}}); Y.v.onAvatarChunk(0, false, 0, 0, 0, 0, 0);
  Y.v.feed({serverContent: {turnComplete: true}}); Y.v.feed({serverContent: {inputTranscription: {text: 'Here goes'}}}); reply(Y, 'Yes, here I go!');
  check('echoDrop:false = replies as before', Y.said.some(t => /here I go/.test(t)) && !tt(Y).echo_drops, tt(Y));
}
{ // off switch
  const X = await makeV({halfTurn: false});
  X.v.feed({type: 'test.mic_speaking', on: true});
  reply(X, 'Hello there.');
  check('halfTurn:false = the old path (plays)', X.said.length === 1 && tt(X).half_drops === 0, tt(X));
}
{ // S3a counters: interrupted early, reply to a <= 2-word input
  const X = await makeV();
  X.v.feed({serverContent: {inputTranscription: {text: 'Belgrade'}}});
  reply(X, 'That is a lovely city.');
  X.v.feed({serverContent: {inputTranscription: {text: 'Tell me a long story.'}}});
  X.v.feed({serverContent: {modelTurn: {parts: [AUDIO]}}}); X.clock.advance(400); X.v.feed({serverContent: {interrupted: true}});
  const T = tt(X);
  check('S3a: reply to a 1-2 word input counted; an interrupt within 1.5 s of the first audio counted', T.short_in === 1 && T.interrupted === 1 && T.interrupted_early === 1 && T.log.length >= 2, T);
}
{ // see_camera two-step
  const X = await makeV();
  X.onCall = name => { if (name === 'see_camera') { const r = X.v.sendEvent('His camera right now.', {image: 'data:image/jpeg;base64,QUJD', respond: false}); return {ok: true, status: 'sent', sent: r.sent}; } return {ok: true}; };
  X.v.feed({toolCall: {functionCalls: [{id: 'c1', name: 'see_camera', args: {about: 'him'}}]}});
  const i0 = X.sent.findIndex(e => e.toolResponse), vid = X.sent.findIndex(e => e.realtimeInput && e.realtimeInput.video);
  const res = i0 >= 0 ? X.sent[i0].toolResponse.functionResponses[0].response : null;
  check('camera: the result says looking, the frame goes AFTER the result', res && res.status === 'looking' && vid > i0, {i0, vid, res});
  const n0 = X.sent.length; X.clock.advance(350);
  const ask = X.sent.slice(n0).find(e => e.clientContent && e.clientContent.turnComplete === true);
  check('camera: then one silent turn asks for the answer', !!ask && /camera frame is in/.test(JSON.stringify(ask)), X.sent.slice(n0));
  const Y = await makeV({camTwoStep: false});
  Y.onCall = X.onCall.bind(null); Y.onCall = name => { if (name === 'see_camera') { Y.v.sendEvent('His camera right now.', {image: 'data:image/jpeg;base64,QUJD', respond: false}); return {ok: true, status: 'sent'}; } return {ok: true}; };
  Y.v.feed({toolCall: {functionCalls: [{id: 'c1', name: 'see_camera', args: {}}]}});
  const j0 = Y.sent.findIndex(e => e.toolResponse), vj = Y.sent.findIndex(e => e.realtimeInput && e.realtimeInput.video);
  check('camTwoStep:false = the old order (frame before the result, status sent)', vj >= 0 && vj < j0 && Y.sent[j0].toolResponse.functionResponses[0].response.status === 'sent', {vj, j0});
}
})().then(() => {
console.log(`convo ${passes} passed, ${fails} failed`);
process.exit(fails ? 1 : 0); });
