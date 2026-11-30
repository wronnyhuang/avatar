#!/usr/bin/env python3
"""The avatar render server (AVATAR.md): timeline audio in over a WebSocket, encoded video frames of the talking
character out, each tagged with the timeline instant it depicts.

    RENDER_KEY=... python -m avatar.render_server --host 127.0.0.1 --port 8770            # serve (key from the env)
    python -m avatar.render_server --prewarm 1280x720,960x540 --characters all [--lock gpu.lock]   # bake backgrounds

ENDPOINTS  ws://host:port/render?key=<RENDER_KEY> (one session at a time; a new connection replaces the old one) and
GET /health -> {"ok":true,"gpu":"...","busy":bool,...}.  Wire format: AVATAR.md ('A' audio in, 'V' video out, JSON
start/character/stop/ping/keyframe/rigdbg in, status/ready/stats/pong/error/rigdbg out); deviations in
avatar/PROTOCOL-NOTES.txt ("rigdbg" = opt-in rendered lip / hand values for the page's rig debug panel: note 14).

PIPELINE  'A' (contiguous int16 PCM on the 24 kHz timeline, may run ahead of real time) -> animator thread:
live.core.LiveCore (anim.lipstream.StreamingLipAnimator, lookahead from start, causal 30 -> fps "hold" resampler) ->
pending jobs (global frame F = timeline sample / (24000/fps)) -> dispatcher thread -> render worker process
(avatar/render_worker.py: backend.render on the GPU, then the encoder on its own thread) -> 'V' out.

TIMELINE CLOCK  The app server emits timeline audio on its 20 ms tick and may send queued audio early, never late, so for every
'A' message arrival - end_sample / 24000 >= T0 + network delay, with equality for messages sent on the tick.  T0 (the
local wall time of timeline sample 0) is the max of that over the last --clock-window seconds.  A job's DUE time is
T0 + (the last sample it depends on) / 24000: the moment real-time audio would have released it.

SCHEDULING  Jobs are rendered in order as soon as they exist (audio ahead of the clock = frames rendered ahead).  When
the oldest due job is more than late_ms past due, the renderer has fallen behind: every due job but the newest is
dropped (counted) and the newest is rendered -- no backlog, ever.  Frames never wait for audio beyond the lookahead,
and silence on the timeline keeps the idle life (blinks, breath, head) rendering, since the app server never stops the audio.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import hmac
import json
import multiprocessing as mp
import os
import queue
import signal
import struct
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlsplit

# A frame is a small realtime job. Large BLAS/OpenMP pools contend with the shared
# machine and can turn a millisecond operation into a hundred-millisecond stall.
for _thread_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_thread_env] = os.environ.get("AVATAR_NUMERIC_THREADS", "1")

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from anim.lipstream import StreamingLipAnimator      # noqa: E402
from anim.schema import FPS as ROW_FPS, SAMPLE_RATE as SR, IDX  # noqa: E402
from anim.rig import RigMixer, RIG_PARAMS, LIP_OWNED  # noqa: E402
from live.core import LiveCore                       # noqa: E402
try:                                                  # motion2: real-human body motion for juno / junor
    from anim import motion_layer as _m2              # noqa: E402
    if __name__ != "__mp_main__" or os.environ.get("AVATAR_WORKER_M2_PREWARM") == "1":
        # not in a render worker (a spawned worker imports this module as __mp_main__ and never uses the
        # motion layer; its MM load raced the engine's compile on every start / switch)
        _m2.prewarm()                                 # MM database + clip library loaded once, off the session path
except Exception as _e:                               # never let it stop the server
    _m2 = None
    print("motion2 unavailable:", _e, file=sys.stderr, flush=True)

mono = time.monotonic
HERE = os.path.dirname(os.path.abspath(__file__))
PROFILES = os.path.join(HERE, "profiles.json")
CHARACTERS = ["fox", "bear", "rabbit", "hippo", "monkey", "orb", "cube", "drop", "star", "pyramid", "blob", "muse", "junor"]   # + muse
from anim.mascots import MASCOTS as _MASCOTS                      # noqa: E402  : the mascots on the muse skeleton
CHARACTERS += [c for c in _MASCOTS if os.path.isfile(os.path.join(ROOT, "animals", c + ".glsl"))]
A_HDR = struct.Struct("<B3xQ")          # 'A', pad, uint64 first sample
V_HDR = struct.Struct("<BBHId")         # 'V', flags, pad, uint32 frame number, float64 t
SPFS = {20: 1200, 24: 1000, 30: 800}    # timeline samples per output frame
# rigdbg (note 14): the FINAL rendered values the page's rig debug panel shows, opt-in per session
RIGDBG_COLS = list(LIP_OWNED) + ["smile", "mouth_open", "hand_l_x", "hand_l_y", "hand_l_z", "hand_r_x", "hand_r_y",
                                 "hand_r_z", "hand_l_open", "hand_r_open"]
RIGDBG_IDX = np.array([IDX[c] for c in RIGDBG_COLS], np.intp)
RIGDBG_EVERY_S = 0.1                     # at most one message per 100 ms
RIGDBG_MAX_ROWS = 40                     # rows per message (oldest dropped)
RIGDBG_COLS_EVERY_S = 2.0                # "cols" rides the first message after each "on", then at most every 2 s
# a reply cut off (tap / vendor interrupt) -> the page sends {"type":"lipcut","t0","t1","d_ms"}: frames
# t0..t1 (+20 ms, the page's mute) were made from voice the page has just muted.  Their lips close in LIPCUT_RAMP frames from the last
# frame shown before the cut, in the jobs still to come and the ones queued, and frames already rendered whose page
# slot is still far enough ahead are rendered again (V flags bit 4 = a replacement; the page keeps the newer one).
# AVATAR_LIP_CUT=0 = off (the message is acknowledged and ignored).
LIPCUT_ON = os.environ.get("AVATAR_LIP_CUT", "1") != "0"
LIPCUT_RAMP = (0.55, 0.2)                # share of the last shown mouth on the first frames after the cut, then rest
LIPCUT_MARGIN_MS = 120.0                 # encode + downlink + decode allowance before a replacement's page slot
V_REPL = 4                               # V header flags bit: this frame replaces one already sent with the same F
from anim.lipstream import LIP_IDX as _LIP_IDX        # noqa: E402
from anim.bridge import legacy_from_lips as _legacy  # noqa: E402


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


_GL, _GR = IDX.get("gest_l"), IDX.get("gest_r")   # motion2 (no gesture net in this tree: None -> the arms are always free)
class Core(LiveCore):
    """live.core.LiveCore at any output rate in SPFS (its resampler arithmetic is general; its constructor allows
    only 24 / 30)."""

    def __init__(self, character, lookahead_ms, fps):
        super().__init__(character, lookahead_ms=lookahead_ms, fps=30, resample="hold",
                         animator=StreamingLipAnimator(character, lookahead_ms=lookahead_ms))
        self.fps = int(fps)


# ------------------------------------------------------------------------------------------------ the timeline clock
class Clock:
    def __init__(self, window_s=10.0):
        self.window = window_s
        self.obs = collections.deque()       # (arrival, arrival - end/SR), values kept decreasing (sliding max)
        self.t0 = None
        self.newest = 0                       # newest sample received

    def observe(self, arrival, end_sample):
        v = arrival - end_sample / SR
        while self.obs and self.obs[-1][1] <= v:
            self.obs.pop()
        self.obs.append((arrival, v))
        while self.obs and self.obs[0][0] < arrival - self.window and len(self.obs) > 1:
            self.obs.popleft()
        self.t0 = self.obs[0][1]
        self.newest = max(self.newest, end_sample)

    def now_t(self, now=None):
        return None if self.t0 is None else (now if now is not None else mono()) - self.t0

    def ahead_ms(self, now=None):
        n = self.now_t(now)
        return None if n is None else 1000.0 * (self.newest / SR - n)


# ------------------------------------------------------------------------------------------------ engines (workers)
_MPCTX = []


def _mp_ctx():
    """The multiprocessing context of the render workers: "spawn" (default), or with AVATAR_MP_CTX=forkserver
 a fork server that has imported the worker's modules once: a worker then starts as a fork
    of it (no interpreter start, no re-import of this module).  The fork server never touches the GPU."""
    if not _MPCTX:
        kind = os.environ.get("AVATAR_MP_CTX", "spawn")
        if kind == "forkserver":
            ctx = mp.get_context("forkserver")
            ctx.set_forkserver_preload(["__main__", "numpy", "moderngl", "avatar.render_worker", "live.backends.rt"])
        else:
            ctx = mp.get_context("spawn")
        _MPCTX.append(ctx)
    return _MPCTX[0]


class Engine:
    """One render worker process and its reader thread; messages go to whichever session owns it."""

    def __init__(self, key, character, w, h, backend, opts, rt_tree, precompile=None):
        self.key = key
        self.character, self.w, self.h = character, w, h
        self.owner = None
        self.ready = False
        self.dead = False
        self.info = {}
        self.last_used = mono()
        self.t_spawn = mono()
        ctx = _mp_ctx()
        self.conn, child = ctx.Pipe()
        from avatar import render_worker
        kw = {"precompile": precompile} if precompile else {}      # a background precompile worker
        self.proc = ctx.Process(target=render_worker.main, args=(child, character, w, h, backend, opts, rt_tree),
                                kwargs=kw, daemon=True, name=f"render-{character}")
        self.proc.start()
        child.close()
        self.send_lock = threading.Lock()
        self.status_log = []
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def send(self, msg):
        with self.send_lock:
            try:
                self.conn.send(msg)
                return True
            except (OSError, BrokenPipeError, EOFError):
                self.dead = True
                return False

    def _read(self):
        while True:
            try:
                msg = self.conn.recv()
            except (EOFError, OSError):
                self.dead = True
                o = self.owner
                if o is not None:
                    o.on_engine_msg(self, ("dead", "render worker exited"))
                return
            if msg[0] == "ready":
                self.ready, self.info = True, msg[1]
            elif msg[0] == "status":
                self.status_log.append(msg)
            o = self.owner
            if o is not None:
                o.on_engine_msg(self, msg)

    def close(self):
        self.dead = True
        self.send(("quit",))
        self.proc.join(timeout=5)
        if self.proc.is_alive():
            self.proc.kill()
            self.proc.join(timeout=2)


class EngineCache:
    """Warm engines keyed by (character, size, backend, opts); at most max_engines alive (1 on the K620: the old
    engine is closed BEFORE the new one starts, so two never share the 2 GB)."""

    def __init__(self, max_engines=1, idle_release_s=600.0, rt_tree=None):
        self.max = max(1, int(max_engines))
        self.idle = float(idle_release_s)
        self.rt_tree = rt_tree
        self.engines: dict = {}
        self.lock = threading.Lock()
        self.on_spawn = None            # called before a session's worker spawns (stops a precompile)

    @staticmethod
    def key_of(character, w, h, backend, opts):
        return json.dumps([character, w, h, backend, opts or {}], sort_keys=True)

    def get(self, character, w, h, backend, opts):
        key = self.key_of(character, w, h, backend, opts)
        with self.lock:
            e = self.engines.get(key)
            if e is not None and not e.dead:
                e.last_used = mono()
                return e
            if e is not None:
                del self.engines[key]
            while len(self.engines) >= self.max:
                free = [x for x in self.engines.values() if x.owner is None] or list(self.engines.values())
                old = min(free, key=lambda x: x.last_used)
                del self.engines[old.key]
                log(f"engine close {old.character} {old.w}x{old.h} (cache full)")
                old.owner = None
                if old.character != character and os.environ.get("AVATAR_ASYNC_CLOSE", "0") == "1":
                    # the old worker exits while the new one starts (another character = another shader
                    # cache dir; the same character waits: its worker holds that dir's cache file)
                    threading.Thread(target=old.close, daemon=True, name="engine-close").start()
                else:
                    old.close()
            if self.on_spawn is not None:
                self.on_spawn(character)
            e = Engine(key, character, w, h, backend, opts, self.rt_tree)
            self.engines[key] = e
            log(f"engine spawn {character} {w}x{h} {backend} {opts}")
            return e

    def sweep(self):
        with self.lock:
            for k, e in list(self.engines.items()):
                if e.dead or (e.owner is None and mono() - e.last_used > self.idle):
                    del self.engines[k]
                    log(f"engine release {e.character} {e.w}x{e.h} ({'dead' if e.dead else 'idle'})")
                    e.close()

    def close_all(self):
        with self.lock:
            for e in self.engines.values():
                e.close()
            self.engines.clear()


# ------------------------------------------------------------------------------------------------ profiles
def load_profiles():
    try:
        return json.load(open(PROFILES))
    except (OSError, ValueError):
        return {}


def profile_for(profile, character, height=None):
    """-> dict(width, height, backend, opts) from avatar/profiles.json, or {} when the profile does not say."""
    prof = load_profiles().get("profiles", {}).get(profile, {})
    ent = dict(prof.get("_default", {}))
    if character not in prof:      # a mascot without its own profile renders at the muse's
        from anim.mascots import base as _mbase
        character = _mbase(character)
    ent.update(prof.get(character, {}))
    if height and ent.get("alts"):
        alts = ent["alts"]
        if str(int(height)) in alts:
            ent = dict(ent, **alts[str(int(height))])
    return {k: ent[k] for k in ("width", "height", "backend", "opts") if k in ent}


def resolve_spec(a, ch, w, h, backend="auto", opts=None):
    """-> (character, w, h, backend, opts) of the engine a start / switch with these values builds (the profile fills
    what is missing).  Shared by sessions and the background precompile."""
    opts = dict(opts or {})
    if backend in ("auto", "profile") or not w or not h:
        p = profile_for(a.profile, ch, h)
        if backend in ("auto", "profile"):
            backend = p.get("backend", a.backend)
            opts = dict(p.get("opts", {}), **opts)
        if not w or not h:
            w, h = p.get("width", a.width), p.get("height", a.height)
    if backend == "auto":
        backend = a.backend
    w, h = int(w) // 2 * 2, int(h) // 2 * 2
    return ch, int(w), int(h), backend, opts


# ------------------------------------------------------------------------------------------------ one session
class Job:
    __slots__ = ("F", "t", "index", "params", "horizon", "m2", "repl")   # + m2, repl

    def __init__(self, F, t, index, params, horizon):
        self.F, self.t, self.index, self.params, self.horizon = F, t, index, params, horizon
        self.m2 = None                  # motion2: (MotionLayer, body pose (189) at t or None), or None
        self.repl = None                # a replacement = (final params, m2 job tuple or None)


class Session:
    MAX_ENCODING = 2        # rendered frames waiting for / in the encoder before the dispatcher holds back

    def __init__(self, server, ws, loop):
        self.server, self.ws, self.loop = server, ws, loop
        self.out: asyncio.Queue = asyncio.Queue()
        self.clock = Clock(server.args.clock_window)
        self.cfg = None
        self.engine = None
        self.engine_ok = False          # engine ready AND encoder opened for this session
        self.enc_info = {}
        self.cond = threading.Condition()
        self.pending: collections.deque = collections.deque()
        self.inflight = 0               # jobs sent, not yet rendered (0 or 1)
        self.encoding = 0               # rendered, not yet encoded
        self.enc_opened = None          # (engine, gen) the encoder was opened for
        self.key_req = False
        self.running = True
        self.audio_q: queue.Queue = queue.Queue()
        self.gen = 0                    # bumps on every (re)start / character switch: stale results are ignored
        self.t_switch = None
        self.stats = self._new_stats()
        self.totals = collections.Counter()
        self.sent_frames = {}
        self.repl_sent = {}             # replacements in flight, F -> meta
        self.recent = collections.deque(maxlen=96)    # (F, index, final params, m2 job tuple) dispatched
        self.cut = None                 # (F0, F1, the last shown mouth) of the latest cut-off reply
        self.cut_slack = None           # (until, extra late allowance s) after a burst of replacements
        self.rig = RigMixer()           # page rig vectors + the old pose dicts, smoothed (anim/rig.py)
        self.rigdbg = None              # rigdbg: None = off (the default); on = deque of (F, final values) rows
        self.rigdbg_task = None         # rigdbg: the 100 ms poster (an asyncio task, only while on)
        self.rigdbg_cols_at = None      # rigdbg: when "cols" last went out (None = due: the next message carries it)
        self.ml = None                  # motion2: the MotionLayer of the current character (None = off: old path)
        self.m2_on = None               # motion2: the page's on/off (None = the renderer default)
        self.m2_src = None              # motion2: mm | flow | hybrid from the hub's start message (None = env / mm)
        self.m2_g = (1.0, 1.0)          # motion2: the last dispatched frame's gest_l / gest_r (no gesture net here: arms free)
        from avatar.surfaces_rx import SurfaceMirror      # the app server's live surfaces ('S' messages)
        self.surf = SurfaceMirror()
        self.rig_lock = threading.Lock()
        self.anim_th = threading.Thread(target=self._anim_loop, daemon=True)
        self.disp_th = threading.Thread(target=self._dispatch_loop, daemon=True)
        self.anim_th.start()
        self.disp_th.start()

    # ---------------------------------------------------------------- messages out (thread-safe)
    def post(self, item):
        try:
            self.loop.call_soon_threadsafe(self.out.put_nowait, item)
        except RuntimeError:
            pass

    def post_json(self, obj):
        self.post(json.dumps(obj))

    # ---------------------------------------------------------------- control
    def start(self, msg):
        a = self.server.args
        ch = msg.get("character") or "orb"
        if ch not in CHARACTERS and ":" not in str(msg.get("backend", "")):
            raise ValueError(f"unknown character {ch!r}")
        fps = int(msg.get("fps") or a.fps)
        if fps not in SPFS:
            raise ValueError(f"fps must be one of {sorted(SPFS)}")
        self.cfg = {"character": ch, "fps": fps, "codec": msg.get("codec") or a.codec,
                    "bitrate": int(msg.get("bitrate") or a.bitrate), "lookahead_ms": float(msg.get("lookahead_ms") or 133),
                    "width": msg.get("width"), "height": msg.get("height"), "backend": msg.get("backend") or "auto",
                    "opts": dict(msg.get("opts") or {}), "late_ms": float(msg.get("late_ms") or a.late_ms),
                    "gop_s": float(msg.get("gop_s") or 2.0), "nvenc": bool(msg.get("nvenc", not a.no_nvenc)),
                    "quality": int(msg.get("jpeg_quality") or 80)}
        if msg.get("motion2_src") in ("mm", "flow", "hybrid"):   # the hub's config switch (absent = env / mm)
            self.m2_src = msg["motion2_src"]
        if "motion2" in msg:             # motion2: per-session on/off (absent = the renderer default)
            self.m2_on = bool(msg.get("motion2")) and msg.get("motion2") not in ("0", "off")
        self._switch(ch, first=True)

    def _resolve(self, ch):
        c = self.cfg
        r = resolve_spec(self.server.args, ch, c["width"], c["height"], c["backend"], c["opts"])
        if self.server.pre is not None:          # the size this character really runs at
            self.server.pre.note(r)
        return r

    def _switch(self, ch, first=False):
        ch, w, h, backend, opts = self._resolve(ch)
        self.cfg.update(character=ch)
        self.rig.set_character(ch)       # per-character legacy-column rules (anim/rig.py point_moves_hand)
        self.t_switch = mono()
        with self.cond:
            self.gen += 1
            self.pending.clear()
            self.recent.clear()          # nothing of the old character is rendered again
            self.repl_sent.clear()
            self.cut = None
            self.engine_ok = False
            old = self.engine
            if old is not None:
                old.owner = None
            self.inflight = 0
            self.encoding = 0
        ml = self._motion_layer(ch)      # motion2: juno / junor only (None for every other character)
        self.audio_q.put(("reset", ch, self.gen, None, ml))
        self.post_json({"type": "status", "stage": "init", "detail": f"{ch} {w}x{h} {backend}"})
        eng = self.server.engines.get(ch, w, h, backend, opts)
        self.res = (ch, w, h, backend, opts)
        self.surf.mark_all_dirty()       # a new / switched engine gets the whole canvases again
        with self.cond:
            self.engine = eng
            eng.owner = self
        if eng.ready:
            self._open_encoder(eng)
        elif eng.dead:
            self.post_json({"type": "error", "message": "render worker died before it was ready"})

    def _motion_layer(self, ch):
        """motion2: the real-human body layer for juno / junor (anim/motion_layer.py), else None (never built).
        An opt-in dial character (Muse) gets one only once the session asked for it (motion2 on)."""
        if _m2 is not None and self.m2_on is True and _m2.optin(ch):
            if self.ml is not None:
                self.ml.close()
            self.ml = _m2.build_optin(ch, seed=self.cfg.get("gest_seed"), src=self.m2_src)
            return self.ml
        if _m2 is None or not _m2.wanted(ch):
            if self.ml is not None:
                self.ml.close()
            self.ml = None
            return None
        old = self.ml
        if old is not None:
            old.close()                  # a flow source thread stops with its layer
        seed = self.cfg.get("gest_seed")
        ml = _m2.build(ch, seed=seed, enabled=self.m2_on is not False, src=self.m2_src)
        self.ml = ml
        return ml

    def set_motion2(self, msg):
        """motion2: {"type":"motion2","on":bool,"partner_speaking":bool,"body_busy":bool} (all optional)."""
        if "on" in msg:
            self.m2_on = bool(msg.get("on")) and msg.get("on") not in ("0", "off")
        ml = self.ml
        ch = self.res[0] if getattr(self, "res", None) else None
        if ml is None and self.m2_on is True and _m2 is not None and _m2.optin(ch):
            ml = self._motion_layer(ch)          # built on the first "on" (off = never built: the old path)
            if ml is not None:
                self.audio_q.put(("ml", ml))     # the anim thread feeds it the same PCM from now on
        if ml is not None:
            ml.control(msg)

    def play_clip(self, msg):
        """motion2: {"type":"clip","slug":s,"mirror":bool}: a library clip (anim/motion2/act) on Juno."""
        ml = self.ml
        if ml is None:
            raise ValueError("no motion layer for this character")
        ml.clip(msg)

    def _open_encoder(self, eng):
        with self.cond:                 # once per (engine, switch): the reader thread may race _switch here
            if eng is not self.engine or self.enc_opened == (eng, self.gen):
                return
            self.enc_opened = (eng, self.gen)
        c = self.cfg
        eng.send(("encoder", {"codec": c["codec"], "fps": c["fps"], "bitrate": c["bitrate"],
                                      "gop_s": c["gop_s"], "nvenc": c["nvenc"], "quality": c["quality"],
                                      "threads": self.server.args.enc_threads}))

    def on_engine_msg(self, eng, msg):
        k = msg[0]
        if k == "tier":                   # the worker's adaptive tier, sent on change (kept per engine)
            eng.tier_info = dict(msg[1]) if isinstance(msg[1], dict) else {}
            return
        if eng is not self.engine:
            return
        if k == "status":
            _, stage, detail, eta = msg
            self.post_json({"type": "status", "stage": stage, "detail": detail, "eta_s": eta})
        elif k == "ready":
            self.post_json({"type": "status", "stage": "encoder", "detail": "opening the encoder"})
            self._open_encoder(eng)
        elif k == "encoder":
            info = msg[1]
            self.enc_info = info
            if info.get("fallback"):        # mid-stream encoder change: a new "ready" (new codec_string), IDR next
                self.post_json({"type": "status", "stage": "encoder", "detail": "encoder fallback: " + info["fallback"]})
            ch, w, h, backend, opts = self.res
            ei = eng.info
            self.post_json({"type": "ready", "character": ch, "width": w, "height": h, "fps": self.cfg["fps"],
                            "codec": info["codec"], "codec_string": info["codec_string"], "encoder": info["encoder"],
                            "backend": ei.get("backend", backend), "opts": ei.get("opts", opts),
                            "preset": ei.get("preset"), "gpu": ei.get("gpu"),
                            "init_ms": round(1000 * (mono() - self.t_switch), 1), "engine_init_ms": ei.get("init_ms"),
                            "lookahead_ms": self.cfg["lookahead_ms"], "encoder_errors": info.get("errors") or None,
                            "rig_params": RIG_PARAMS,
                            **({"motion2": self.ml.info()} if self.ml is not None else
                               {"motion2": _m2.optin_info(ch)} if _m2 is not None and _m2.optin(ch) else {}),   # motion2
                            "encoder_open_ms": info.get("open_ms"), "encoder_fallback": info.get("fallback"),
                            "encoder_preset": info.get("preset")})        # libx264's preset (None: NVENC / JPEG)
            with self.cond:
                self.engine_ok = True
                self.key_req = True
                self.cond.notify_all()
        elif k == "rendered":
            with self.cond:
                self.inflight = max(0, self.inflight - 1)
                self.encoding += 1
                self.cond.notify_all()
        elif k == "frame":
            self._on_frame(msg)
        elif k in ("error", "dead"):
            self.post_json({"type": "error", "message": str(msg[1])[-800:]})
            if k == "dead":
                with self.cond:
                    self.engine_ok = False

    # ---------------------------------------------------------------- audio -> animator -> jobs
    def feed_audio(self, data, arrival):
        self.audio_at = arrival          # the precompile's "is this session live" test
        s0, = struct.unpack_from("<Q", data, 4)
        n = (len(data) - 12) // 2
        pcm = np.frombuffer(data, dtype="<i2", count=n, offset=12)
        self.clock.observe(arrival, s0 + pcm.size)
        self.audio_q.put((s0, pcm))

    def set_pose(self, msg):
        """The old reactive-pose dict ({"type":"pose","pose":{...}}): overrides the named columns for 1.5 s, the
        server's life stays on.  Audio-derived mouth columns only while the voice is quiet (anim/rig.py)."""
        raw = msg.get("pose") or {}
        if isinstance(raw, dict):
            with self.rig_lock:
                self.rig.push_pose(raw, mono())

    def set_rig(self, msg):
        """{"type":"rig","t":<playback-timeline s>,"a":[...]} in RIG_PARAMS order (the "ready" message's rig_params;
        an optional "names" list overrides the order).  While these arrive the server's life is off."""
        a = msg.get("a")
        if not isinstance(a, list):
            raise ValueError("rig: 'a' must be a list")
        names = msg.get("names")
        live = msg.get("live")          # positions in "a" of the reflex columns to take live (anim/rig.py)
        with self.rig_lock:
            self.rig.push_rig(msg.get("t"), a, mono(), names=names if isinstance(names, list) else None,
                              live=live if isinstance(live, list) and len(live) <= 512 else None)
        self.totals["rig_msgs"] += 1

    # ---------------------------------------------------------------- a reply cut off
    def _cut_lips(self, p, F):
        """In place: frame F's lip columns (and the legacy mouth columns) close from the last shown mouth."""
        F0, F1, ref = self.cut
        if not (F0 <= F <= F1):
            return
        k = F - F0
        f = LIPCUT_RAMP[k] if k < len(LIPCUT_RAMP) else 0.0
        p[_LIP_IDX] = ref * np.float32(f)
        _legacy(p)

    def lip_cut(self, msg):
        """{"type":"lipcut","t0":s,"t1":s,"ref_t":s,"ref_ms":ms,"d_ms":ms}: the page muted the avatar's voice from timeline
        t0 (the voice heard at the tap) to t1 (the newest voice it had tapped); ref_ms = how long after the message the
        frame ref_t may still leave here and reach the glass in time (the page's slot minus its measured trip); d_ms = its
        voice delay + video lag, the fallback (relative to the hub's timeline clock)."""
        if not LIPCUT_ON or self.cfg is None:
            return
        fps = self.cfg["fps"]
        t0, t1 = float(msg.get("t0")), float(msg.get("t1", msg.get("t0")))
        d_ms = float(msg.get("d_ms") or 0.0)
        ref = (float(msg["ref_t"]), float(msg["ref_ms"])) if msg.get("ref_ms") is not None else None
        F0 = int(np.ceil(t0 * fps - 1e-6))
        F1 = int(np.floor((max(t1, t0) + 0.02) * fps))    # the page mutes to t1 + 20 ms; later voice may be heard
        now = mono()
        now_t = self.clock.now_t(now)
        rms = [x for x in self.stats["render"][-24:] if x]
        r_ms = float(np.mean(rms)) if rms else 60.0
        with self.cond:
            ref = None
            for F, _, p, _ in reversed(self.recent):    # the mouth on the last frame before the cut
                if F < F0:
                    ref = p[_LIP_IDX].copy()
                    break
            if ref is None:
                ref = np.zeros(len(_LIP_IDX), np.float32)
            self.cut = (F0, F1, ref)
            for jb in self.pending:
                if jb.repl is None:
                    self._cut_lips(jb.params, jb.F)
            again = []
            if now_t is not None:
                done = sorted({F: (F, i, p, m) for F, i, p, m in self.recent if F0 <= F <= F1}.values())
                for F, index, p, m2 in done:
                    if ref is not None:   # the page's own clock: frame ref_t may leave ref_ms from now and be in time
                        slot_ms, margin = ref[1] + 1000.0 * (F / fps - ref[0]), 20.0
                    else:                 # the hub's timeline clock + the page's delay (no trip time known)
                        slot_ms, margin = 1000.0 * (F / fps - now_t) + d_ms, LIPCUT_MARGIN_MS
                    if slot_ms - (len(again) + 1) * (r_ms + 5.0) - margin < 0:
                        continue
                    q = p.copy()
                    self._cut_lips(q, F)
                    jb = Job(F, F / fps, index, q, self.clock.newest)
                    jb.repl = (q, m2, now + (slot_ms - margin - r_ms) / 1000.0)     # + the last useful start
                    again.append(jb)
            for jb in reversed(again):
                self.pending.appendleft(jb)
            if again:
                self.cut_slack = (now + 2.0, len(again) * (r_ms + 5.0) / 1000.0)
            self.totals["lipcuts"] += 1
            self.totals["lipcut_requeued"] += len(again)
            self.cond.notify_all()
        log(f"lipcut t0={t0:.3f} t1={t1:.3f} frames {F0}..{F1} again {len(again)} (render {r_ms:.0f} ms, d {d_ms:.0f} ms)")

    # ---------------------------------------------------------------- rendered values for the debug panel
    def set_rigdbg(self, msg):
        """{"type":"rigdbg","on":bool}: while on, every dispatched frame's FINAL lip / hand columns (after lipstream,
        combine()) are kept and posted at most every 100 ms (note 14).  Off drops them at once."""
        if msg.get("on"):
            self.rigdbg_cols_at = None   # every "on" (the hub re-sends it after each ready): the next message has cols
            if self.rigdbg is None:
                self.rigdbg = collections.deque(maxlen=RIGDBG_MAX_ROWS)
            if self.rigdbg_task is None or self.rigdbg_task.done():
                self.rigdbg_task = self.loop.create_task(self._rigdbg_poster())
        else:
            self.rigdbg = None
            t, self.rigdbg_task = self.rigdbg_task, None
            if t is not None:
                t.cancel()

    def rigdbg_json(self):
        """-> the next rigdbg message (every row since the last one, oldest dropped beyond 40), or None (no rows).
        "cols" only on the first message after an "on" and then at most every RIGDBG_COLS_EVERY_S (the page keeps the
        last list it saw)."""
        dbg, cfg = self.rigdbg, self.cfg
        if not dbg or cfg is None:
            return None
        fps = cfg["fps"]
        got = []
        while dbg:
            try:
                got.append(dbg.popleft())
            except IndexError:
                break
        if not got:
            return None
        vals = (np.round(np.nan_to_num(np.stack([v for _, v in got]).astype(np.float64)), 3) + 0.0).tolist()  # no -0.0
        rows = [[int(F), F / fps] + v for (F, _), v in zip(got, vals)]     # t = F / fps: the 'V' header's t exactly
        m = {"type": "rigdbg", "fps": fps}
        now = mono()
        if self.rigdbg_cols_at is None or now - self.rigdbg_cols_at >= RIGDBG_COLS_EVERY_S:
            m["cols"] = RIGDBG_COLS
            self.rigdbg_cols_at = now
        m["rows"] = rows
        return m

    async def _rigdbg_poster(self):
        try:
            while self.running and self.rigdbg is not None:
                await asyncio.sleep(RIGDBG_EVERY_S)
                m = self.rigdbg_json()
                if m is not None:
                    self.post(json.dumps(m, separators=(",", ":")))
        except asyncio.CancelledError:
            pass

    def _anim_loop(self):
        core = None
        a0 = 0
        nxt = None
        gen = 0
        ch = None
        ml = None                         # motion2: MotionLayer fed the same PCM (juno / junor)
        ring = collections.deque()        # recent (s0, pcm) for warming a new animator on a switch
        ring_n = 0
        RING = int(1.5 * SR)
        while self.running:
            item = self.audio_q.get()
            if item is None:
                return
            if item[0] == "ml":                  # an opt-in layer built mid-session
                ml = item[1]
                continue
            if item[0] == "reset":
                _, ch, gen = item[:3]
                ml = item[4] if len(item) > 4 else None
                core = None
                if nxt is not None and ring:        # a switch mid-stream: warm the new animator on the last 1.5 s
                    first = ring[0][0]
                    spf = SPFS[self.cfg["fps"]]
                    a0 = -(-first // spf) * spf
                    core = Core(ch, self.cfg["lookahead_ms"], self.cfg["fps"])
                    for s, p in list(ring):
                        if s + p.size <= a0:
                            continue
                        p = p[max(0, a0 - s):]
                        self._ml_push(ml, a0 + max(0, s - a0), p)
                        self._emit(core.push(p), a0, gen, ml)
                continue
            s0, pcm = item
            if core is None:
                spf = SPFS[self.cfg["fps"]] if self.cfg else 1000
                if ch is None:
                    continue                          # audio before start: ignored
                a0 = (s0 // spf) * spf
                core = Core(ch, self.cfg["lookahead_ms"], self.cfg["fps"])
                nxt = a0
            if s0 > nxt:
                gap = s0 - nxt
                self.totals["gap_samples"] += gap
                if gap > 10 * SR:                     # a hole this long is a new timeline: restart cleanly
                    spf = SPFS[self.cfg["fps"]]
                    a0 = (s0 // spf) * spf
                    core = Core(ch, self.cfg["lookahead_ms"], self.cfg["fps"])
                    nxt = a0
                    gap = s0 - nxt
                    if ml is not None:
                        ml.reset()                                           # motion2
                if gap:
                    z = np.zeros(gap, np.int16)
                    self._ml_push(ml, nxt, z)
                    self._emit(core.push(z), a0, gen, ml)
                    nxt = s0
            elif s0 < nxt:
                cut = nxt - s0
                self.totals["overlap_samples"] += min(cut, pcm.size)
                if cut >= pcm.size:
                    continue
                pcm, s0 = pcm[cut:], nxt
            self._ml_push(ml, s0, pcm)
            self._emit(core.push(pcm), a0, gen, ml)
            nxt = s0 + pcm.size
            ring.append((s0, pcm))
            ring_n += pcm.size
            while ring and ring_n - ring[0][1].size >= RING:
                ring_n -= ring.popleft()[1].size

    def _ml_push(self, ml, s0, pcm):
        """motion2: the same PCM the lip animator gets -> canon audio features (its own cost counter)."""
        if ml is not None:
            ml.push_audio(s0, pcm)

    def _emit(self, jobs, a0, gen, ml=None):
        if not jobs:
            return
        fps = self.cfg["fps"]
        base = a0 // SPFS[fps]
        new = [Job(base + jb.j, (base + jb.j) / fps, jb.index, jb.params, a0 + jb.horizon) for jb in jobs]
        if ml is not None:                # motion2: the body pose at each frame's instant (in order, off the dispatch path)
            for jb in new:
                jb.m2 = (ml, ml.sample(jb.t))
                if ml.rt is not None:            # a dial character's retarget, here off the dispatch path
                    jb.m2 = jb.m2 + (_m2.retarget_source(ml, jb.m2[1]),)
        with self.cond:
            if gen != self.gen:
                return
            if self.cut is not None:      # frames of muted voice close their mouth
                for jb in new:
                    self._cut_lips(jb.params, jb.F)
            self.pending.extend(new)
            cap = int(self.server.args.max_pending_s * fps)
            while len(self.pending) > cap:
                self.pending.popleft()
                self.stats["dropped"] += 1
            self.cond.notify_all()

    # ---------------------------------------------------------------- dispatch
    def _dispatch_loop(self):
        while self.running:
            with self.cond:
                while self.running and not (self.engine_ok and self.pending and self.inflight == 0
                                            and self.encoding < self.MAX_ENCODING):
                    self.cond.wait(0.1)
                if not self.running:
                    return
                now = mono()
                t0 = self.clock.t0 if self.clock.t0 is not None else now
                late_s = self.cfg["late_ms"] / 1000.0
                if self.cut_slack is not None and now < self.cut_slack[0]:
                    late_s += self.cut_slack[1]   # the jobs behind a burst of replacements are not "behind"
                while self.pending and self.pending[0].repl is not None and now > self.pending[0].repl[2]:
                    self.pending.popleft()        # a replacement past its page slot is not worth a render
                    self.totals["lipcut_expired"] += 1
                if not self.pending:
                    continue
                first = self.pending[0]
                if first.repl is not None:        # replacements keep their own deadline (above)
                    jb = self.pending.popleft()
                elif now - (t0 + first.horizon / SR) > late_s:        # behind: skip to the newest due job
                    due = [jb for jb in self.pending if t0 + jb.horizon / SR <= now and jb.repl is None]
                    jb = due[-1]
                    nd = len(due) - 1
                    for _ in range(nd + 1):
                        self.pending.popleft()
                    self.stats["dropped"] += nd
                    self.totals["dropped"] += nd
                else:
                    jb = self.pending.popleft()
                self.inflight += 1
                force = self.key_req
                self.key_req = False
                eng, gen = self.engine, self.gen
                m2 = None
                if jb.m2 is not None:     # motion2: canon body pose + weights
                    m2 = jb.m2[0].frame(jb.m2[1], jb.t, *self.m2_g)
                if jb.repl is not None:   # lips: a frame rendered again, its final values already made
                    params, m2 = jb.repl[:2]
                else:
                    with self.rig_lock:
                        params = self.rig.apply(jb.params, jb.t, now)
                    self.recent.append((jb.F, jb.index, params, None if m2 is None else m2[:3]))
                if jb.m2 is not None and _GL is not None and _GR is not None:
                    self.m2_g = (float(params[_GL]), float(params[_GR]))
                    if m2 is not None and jb.m2[0].rt is not None:   # a dial character: the dials carry it
                        _m2.retarget_blend(jb.m2[0], params, m2, jb.m2[2] if len(jb.m2) > 2 else None)
                        m2 = None
                dbg = self.rigdbg
                if dbg is not None:     # rigdbg: a copy of the final columns; off = this one check
                    dbg.append((jb.F, params[RIGDBG_IDX]))
                if jb.repl is not None:
                    self.repl_sent[jb.F] = (now, now + 1.0, gen)
                else:
                    self.sent_frames[jb.F] = (now, t0 + jb.horizon / SR, gen)
            # surface updates due at this frame's timeline instant go up before the job (bounded bytes)
            self.surf.advance(jb.t)
            if eng.info.get("surfaces"):
                for up in self.surf.take():
                    eng.send(("surf",) + up)
            job = ("job", jb.F, jb.index, params, force, now) if m2 is None else \
                ("job", jb.F, jb.index, params, force, now, m2[:3])           # motion2: (canon, canon_w, modes)
            if not eng.send(job):
                with self.cond:
                    self.inflight = max(0, self.inflight - 1)

    def _on_frame(self, msg):
        _, F, flags, payload, rms, ems, t_r0, t_done = msg
        now = mono()
        with self.cond:
            self.encoding = max(0, self.encoding - 1)
            self.cond.notify_all()
            meta = self.sent_frames.pop(F, None)
            for k in [k for k in self.sent_frames if k < F - 240]:
                del self.sent_frames[k]
            repl = False
            if meta is None and F in self.repl_sent:      # the replacement of a frame already sent
                meta, repl = self.repl_sent.pop(F), True
        if meta is None or meta[2] != self.gen or not payload:
            return
        if repl:
            self.totals["lipcut_frames"] += 1
            self.post(V_HDR.pack(0x56, flags | V_REPL, 0, F & 0xFFFFFFFF, F / self.cfg["fps"]) + payload)
            return
        t_disp, due, _ = meta
        fps = self.cfg["fps"]
        t = F / fps
        t0 = self.clock.t0 if self.clock.t0 is not None else now
        lag = 1000.0 * (now - (t0 + t))
        late = now - due > self.cfg["late_ms"] / 1000.0
        s = self.stats
        s["frames"] += 1
        s["bytes"] += len(payload)
        s["render"].append(rms)
        s["encode"].append(ems)
        s["lag"].append(lag)
        s["svc"].append(1000.0 * (now - t_disp))
        s["late"] += int(late)
        s["keys"] += flags & 1
        self.totals["frames"] += 1
        self.totals["late"] += int(late)
        self.post(V_HDR.pack(0x56, flags, 0, F & 0xFFFFFFFF, t) + payload)

    @staticmethod
    def _new_stats():
        return {"frames": 0, "bytes": 0, "render": [], "encode": [], "lag": [], "svc": [], "late": 0, "dropped": 0,
                "keys": 0, "t": mono()}

    def stats_json(self):
        s, self.stats = self.stats, self._new_stats()
        dt = max(1e-3, mono() - s["t"])
        p = lambda x, q: round(float(np.percentile(x, q)), 1) if x else None
        m = lambda x: round(float(np.mean(x)), 1) if x else None
        with self.cond:
            qn, inf = len(self.pending), self.inflight + self.encoding
        ahead = self.clock.ahead_ms()
        return {"type": "stats", "fps": round(s["frames"] / dt, 2), "render_ms": m(s["render"]),
                "render_p95": p(s["render"], 95), "encode_ms": m(s["encode"]), "encode_p95": p(s["encode"], 95),
                "late": s["late"] + s["dropped"], "late_sent": s["late"], "dropped": s["dropped"], "queue": qn,
                "inflight": inf, "lag_ms": m(s["lag"]), "lag_p95": p(s["lag"], 95), "service_ms": m(s["svc"]),
                "audio_ahead_ms": None if ahead is None else round(ahead, 1), "kbps": round(8 * s["bytes"] / dt / 1000, 1),
                "keyframes": s["keys"], "encoder": self.enc_info.get("encoder"), "out_queue": self.out.qsize(),
                "encoder_preset": self.enc_info.get("preset"),                  # libx264 preset in use (None: NVENC)
                "encoder_preset_guard": bool(self.enc_info.get("preset_guard")),  # the slow-CPU guard switched it
                "rig_active": self.rig.rig_active(mono()), "rig_msgs": int(self.totals["rig_msgs"]),
                "surfaces": dict(self.surf.stats),
                # what quality the session actually ran: render tier + switches, engine size
                "tier": (getattr(self.engine, "tier_info", None) or {}).get("tier"),
                "tier_switches": (getattr(self.engine, "tier_info", None) or {}).get("switches"),
                "render_w": (self.res[1] if getattr(self, "res", None) else None),
                "render_h": (self.res[2] if getattr(self, "res", None) else None),
                **({"motion2": self.ml.stats()} if self.ml is not None else {})}

    def request_key(self):
        with self.cond:
            self.key_req = True

    def close(self):
        self.running = False
        self.audio_q.put(None)
        self.rigdbg = None                  # rigdbg
        if self.ml is not None:             # motion2: stop a source thread
            self.ml.close()
        if self.rigdbg_task is not None:
            self.rigdbg_task.cancel()
        with self.cond:
            self.gen += 1
            self.cond.notify_all()
            eng = self.engine
            self.engine = None
        if eng is not None:
            eng.owner = None
            eng.last_used = mono()


# ------------------------------------------------------------------------------------------------ the server
class Precompiler:
    """compiles every menu character's real-time programs into its shader cache ($TA_OUT/glcache/<c>,
    render_worker.glcache_dir) in the background, so the first switch to a character is a warm start (~2 s on the
    K620) instead of a cold compile (36-75 s measured there; the cloud pays the same per character after each boot).

    One character at a time, in a worker built exactly like a session's (the same programs), at nice 19, compile only
    (no draws; "nobake" = a missing background is not baked, so the live GPU is never shared with a bake; with no
    session at all it may bake).  It never competes with what the user waits for:
      * a session's worker spawn (start / switch) kills a running precompile first (EngineCache.on_spawn), and nothing
        new starts while a session's engine is initialising;
      * during a live session (audio in the last 10 s) only when allowed (--precompile-live, default on: the work is
        one CPU core at nice 19; off = only while the server is idle);
      * not when the GPU has less than AVATAR_PRECOMPILE_MIN_FREE_MB (500) free;
      * a character whose cache is already warm for this exact source + driver is skipped (glcache/<c>/warm.json).
    The size per character: --precompile-sizes if given, else the size sessions last ran that character at, else the
    size sessions last ran ANY character at (glcache/sizes.json), else the profile's.  Off: --precompile "" /
    AVATAR_PRECOMPILE="" (or AVATAR_GLCACHE=0: no per-character cache)."""

    FIRST = ("muse", "juno")

    def __init__(self, server, chars, sizes=None, live=True):
        from avatar import render_worker
        self.server = server
        self.rw = render_worker
        self.sizes = sizes or None
        self.live = bool(live)
        self.root = os.path.join(os.environ.get("TA_OUT", ""), "glcache")
        self.lock = threading.Lock()
        self.cur = None
        self.cur_ch = None
        self.stats = {"done": 0, "warm": 0, "aborted": 0, "failed": 0, "s": 0.0, "last": None}
        self.fails = collections.Counter()
        self.seen = self._load(os.path.join(self.root, "sizes.json")) or {"last": None, "by_char": {}}
        self.chars = self.order(chars, self.seen)
        log(f"precompile order: {','.join(self.chars)}")
        self._fp_common = None
        self.th = threading.Thread(target=self._run, daemon=True, name="precompile")
        self.th.start()

    @classmethod
    def order(cls, chars, seen):
        """the queue.  The default character first (AVATAR_PRECOMPILE_FIRST's first name, "muse"), then
        the characters of the most recent sessions (glcache/sizes.json "recent", newest first), then the rest of
        AVATAR_PRECOMPILE_FIRST ("muse,juno"), then the menu order.  AVATAR_PRECOMPILE_RECENT=0: no recent step (the
        rstart order: FIRST then the menu)."""
        first = [c for c in os.environ.get("AVATAR_PRECOMPILE_FIRST", ",".join(cls.FIRST)).split(",") if c in chars]
        recent = [c for c in ((seen or {}).get("recent") or []) if c in chars] \
            if os.environ.get("AVATAR_PRECOMPILE_RECENT", "1") != "0" else []
        out = []
        for c in first[:1] + recent + first[1:] + list(chars):
            if c not in out:
                out.append(c)
        return out

    @staticmethod
    def _load(path):
        try:
            with open(path) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    @staticmethod
    def _save(path, obj):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tmp = f"{path}.tmp{os.getpid()}"
            with open(tmp, "w") as f:
                json.dump(obj, f)
            os.replace(tmp, path)
        except OSError:
            pass

    def note(self, spec):
        """A session resolved this engine: remember its size (per character and overall) for later precompiles."""
        ch, w, h = spec[0], spec[1], spec[2]
        rec = self.seen.get("recent") or []
        if self.seen.get("by_char", {}).get(ch) == [w, h] and self.seen.get("last") == [w, h] and rec[:1] == [ch]:
            return
        self.seen.setdefault("by_char", {})[ch] = [w, h]
        self.seen["last"] = [w, h]
        self.seen["recent"] = ([ch] + [c for c in rec if c != ch])[:8]     # newest first, for the order
        self._save(os.path.join(self.root, "sizes.json"), self.seen)

    def abort(self, character=None):
        """Kill the running precompile worker (exact pid, our own child) and wait for it to exit, so the session's
        worker gets the GPU, the CPU and the cache file to itself."""
        with self.lock:
            e = self.cur
            self.cur = None
        if e is None:
            return
        try:
            e.proc.kill()
            e.proc.join(3)
        except Exception:
            pass
        e.dead = True
        self.stats["aborted"] += 1
        log(f"precompile {e.character}: stopped for a session's {character} start")

    def _fingerprint(self, ch):
        """Everything that can change the programs of `ch`: the engine / mesh sources, the character's files, the
        parameter schema, the driver version."""
        import hashlib
        if self._fp_common is None:
            hs = hashlib.sha1()
            for d, exts in (("engine", (".glsl", ".py", ".json")), ("mesh", (".py", ".glsl", ".json")),
                            ("live/backends", (".py",)), ("anim", ("schema.py", "mascots.py"))):
                base = os.path.join(ROOT, d)
                for dp, dns, fns in sorted(os.walk(base)):
                    dns.sort()
                    for fn in sorted(fns):
                        if fn.endswith(exts):
                            try:
                                with open(os.path.join(dp, fn), "rb") as f:
                                    hs.update(fn.encode() + f.read())
                            except OSError:
                                pass
            try:
                r = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                                   capture_output=True, text=True, timeout=5)
                hs.update(r.stdout.encode())
            except Exception:
                pass
            self._fp_common = hs.hexdigest()
        hc = hashlib.sha1(self._fp_common.encode())
        adir = os.path.join(ROOT, "animals")
        for fn in sorted(os.listdir(adir)):
            if fn.split(".")[0] == ch:
                with open(os.path.join(adir, fn), "rb") as f:
                    hc.update(fn.encode() + f.read())
        return hc.hexdigest()[:20]

    def _spec(self, ch):
        a = self.server.args
        if self.sizes:
            whs = self.sizes
        else:
            wh = self.seen.get("by_char", {}).get(ch) or self.seen.get("last")
            whs = [tuple(wh)] if wh else [(0, 0)]
        return [resolve_spec(a, ch, w, h) for w, h in whs]

    def _gpu_free_mb(self):
        try:
            r = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=5)
            return float(r.stdout.split()[0])
        except Exception:
            return None

    def _blocked(self):
        """-> a reason not to start a precompile now, or None."""
        if getattr(self, "hold", False):  # precompile-once paused for a busy hub link
            return "held"
        s = self.server.session
        if s is not None:
            if s.engine is not None and not s.engine_ok:
                return "a session's engine is starting"
            live = mono() - getattr(s, "audio_at", -1e9) < 10.0
            if live and not self.live:
                return "a live session"
        free = self._gpu_free_mb()
        if free is not None and free < float(os.environ.get("AVATAR_PRECOMPILE_MIN_FREE_MB", "500")):
            return f"GPU free {free:.0f} MB"
        return None

    def status(self):
        return dict(self.stats, running=self.cur_ch, chars=len(self.chars))

    def _in_use(self, ch):
        """A session's engine of this character is alive: it holds that character's cache file (a second process would
        write a side file), and it fills the cache itself."""
        return any(e.character == ch and not e.dead for e in list(self.server.engines.engines.values()))

    def _run(self):
        time.sleep(float(os.environ.get("AVATAR_PRECOMPILE_DELAY_S", "15")))
        todo, later = list(self.chars), set()
        while todo:
            ch = todo.pop(0)
            if self._in_use(ch):         # once to the end of the queue, then left to the session's own engine
                if ch not in later:
                    later.add(ch)
                    todo.append(ch)
                continue
            for spec in self._spec(ch):
                self._one(spec)

    def _one(self, spec):
        ch, w, h, backend, opts = spec
        d = self.rw.glcache_dir(ch)
        if d is None:
            return
        key = json.dumps([w, h, backend, opts], sort_keys=True)
        warm_path = os.path.join(d, "warm.json")
        while self.fails[key] < 2:
            fp = self._fingerprint(ch)
            if (self._load(warm_path) or {}).get(key) == fp:
                return
            why = self._blocked()
            if why:
                time.sleep(2.0)
                continue
            if self._in_use(ch):
                return
            mode = "bake" if self.server.session is None else "nobake"
            t0 = mono()
            with self.lock:
                e = Engine(None, ch, w, h, backend, opts, self.server.engines.rt_tree, precompile=mode)
                self.cur, self.cur_ch = e, ch
            if self._blocked():          # a session started in between: it goes first
                self.abort("(late)")
            while not e.ready and not e.dead and mono() - t0 < 600:
                time.sleep(0.2)
            with self.lock:
                mine = self.cur is e
                self.cur, self.cur_ch = None, None
            ok = e.ready
            if mine:
                e.proc.join(10)
                if e.proc.is_alive():
                    e.proc.kill()
                    e.proc.join(2)
            if not mine:                  # aborted by a session: try again later
                time.sleep(2.0)
                continue
            dt = round(mono() - t0, 1)
            it = (e.info or {}).get("init_times") or {}
            if not ok:
                self.fails[key] += 1
                self.stats["failed"] += 1
                log(f"precompile {ch} {w}x{h}: failed after {dt} s")
                continue
            warm = float(it.get("compile_s", 99)) < 3.0
            self.stats["warm" if warm else "done"] += 1
            self.stats["s"] = round(self.stats["s"] + dt, 1)
            self.stats["last"] = {"character": ch, "size": f"{w}x{h}", "s": dt, "compile_s": it.get("compile_s"),
                                  "mode": mode}
            log(f"precompile {ch} {w}x{h} {opts}: {dt} s ({mode}; compile {it.get('compile_s')} s)")
            ent = self._load(warm_path) or {}
            ent[key] = fp
            self._save(warm_path, ent)
            return


class Server:
    def __init__(self, args):
        self.args = args
        self.key = os.environ.get(args.key_env, "")
        self.engines = EngineCache(args.max_engines, args.idle_release_s, args.rt_tree)
        self.session: Session | None = None
        self.gpu = None
        self.pre = None                 # the background precompile (Precompiler), None = off

    def health(self):
        if self.gpu is None:
            from avatar.render_worker import gpu_name
            self.gpu = gpu_name()
        s = self.session
        return {"ok": True, "gpu": self.gpu, "busy": s is not None,
                "engines": [{"character": e.character, "size": f"{e.w}x{e.h}", "ready": e.ready,
                             "backend": e.info.get("backend")} for e in list(self.engines.engines.values())],
                "profile": self.args.profile, "default_backend": self.args.backend, "pid": os.getpid(),
                **({"precompile": self.pre.status()} if self.pre is not None else {})}       # rstart

    def process_request(self, connection, request):
        u = urlsplit(request.path)
        if u.path == "/health":
            r = connection.respond(200, json.dumps(self.health()) + "\n")
            # websockets.Headers assignment appends; remove respond()'s text/plain
            # header so strict JSON clients see one unambiguous media type.
            del r.headers["Content-Type"]
            r.headers["Content-Type"] = "application/json"
            return r
        if u.path != "/render":
            return connection.respond(404, "not found\n")
        given = (parse_qs(u.query).get("key") or [""])[0]
        if self.key and not hmac.compare_digest(given.encode(), self.key.encode()):
            return connection.respond(403, "forbidden\n")
        return None

    async def handler(self, ws):
        loop = asyncio.get_running_loop()
        old = self.session
        if old is not None:
            log("new session replaces the old one")
            try:
                old.post_json({"type": "error", "message": "replaced by a new session"})
                old.close()
                await old.ws.close(4000, "replaced")
            except Exception:
                pass
        sess = Session(self, ws, loop)
        self.session = sess
        log(f"session open from {ws.remote_address}")

        async def sender():
            while True:
                item = await sess.out.get()
                if item is None:
                    return
                await ws.send(item)

        async def stats():
            while True:
                await asyncio.sleep(1.0)
                if sess.cfg is not None:
                    sess.post_json(sess.stats_json())
                await loop.run_in_executor(None, self.engines.sweep)

        tasks = [asyncio.create_task(sender()), asyncio.create_task(stats())]
        try:
            async for m in ws:
                now = mono()
                if isinstance(m, (bytes, bytearray)):
                    if len(m) >= 12 and m[0] == 0x41:
                        if sess.cfg is not None:
                            sess.feed_audio(m, now)
                    elif len(m) >= 24 and m[0] == 0x53:         # a live-surface update
                        sess.surf.feed(m)
                    continue
                try:
                    msg = json.loads(m)
                except ValueError:
                    sess.post_json({"type": "error", "message": "bad json"})
                    continue
                typ = msg.get("type")
                try:
                    if typ == "start" or (typ == "character" and sess.cfg is None):
                        await loop.run_in_executor(None, sess.start, msg)      # may close/spawn a worker: off-loop
                    elif typ == "character":
                        ch = msg.get("character")
                        if ch not in CHARACTERS:
                            raise ValueError(f"unknown character {ch!r}")
                        await loop.run_in_executor(None, sess._switch, ch)
                    elif typ == "ping":
                        sess.post_json({"type": "pong", "t": msg.get("t")})
                    elif typ == "keyframe":
                        sess.request_key()
                    elif typ == "pose":
                        sess.set_pose(msg)
                    elif typ == "rig":
                        sess.set_rig(msg)
                    elif typ == "rigdbg":                 # rendered lip / hand values for the rig debug panel
                        sess.set_rigdbg(msg)
                    elif typ == "lipcut":                 # a reply cut off, close the muted frames' mouths
                        sess.lip_cut(msg)
                    elif typ == "motion2":                # real-human body layer on / off + partner / body state
                        sess.set_motion2(msg)
                    elif typ == "clip":                   # a library action clip on juno / junor
                        sess.play_clip(msg)
                    elif typ == "stop":
                        break
                    else:
                        sess.post_json({"type": "error", "message": f"unknown message type {typ!r}"})
                except Exception as e:
                    sess.post_json({"type": "error", "message": f"{typ}: {e}"})
        except Exception as e:
            log(f"session error: {type(e).__name__}: {e}")
        finally:
            log(f"session end: {dict(sess.totals)}")
            sess.close()
            sess.out.put_nowait(None)
            for t in tasks:
                t.cancel()
            if self.session is sess:
                self.session = None
            try:
                await ws.close()
            except Exception:
                pass

    async def run(self):
        from websockets.asyncio.server import serve
        stop = asyncio.get_running_loop().create_future()
        for sig in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(sig, lambda: stop.done() or stop.set_result(None))
        pw = self.args.prewarm_engines or ""
        for ch in (CHARACTERS if pw == "all" else [c for c in pw.split(",") if c]):
            p = profile_for(self.args.profile, ch)
            self.engines.get(ch, int(p.get("width", self.args.width)), int(p.get("height", self.args.height)),
                             p.get("backend", self.args.backend), p.get("opts", {}))
        pc = self.args.precompile
        if pc and os.environ.get("TA_OUT") and os.environ.get("AVATAR_GLCACHE", "1") != "0":   # rstart
            chars = CHARACTERS if pc == "all" else [c for c in pc.split(",") if c in CHARACTERS]
            sizes = [tuple(int(v) for v in x.split("x")) for x in self.args.precompile_sizes.split(",") if "x" in x]
            self.pre = Precompiler(self, chars, sizes, live=self.args.precompile_live != "0")
            self.engines.on_spawn = self.pre.abort
        async with serve(self.handler, self.args.host, self.args.port, process_request=self.process_request,
                         compression=None, max_size=2 ** 22, ping_interval=20, ping_timeout=60,
                         write_limit=2 ** 22):
            log(f"render server on ws://{self.args.host}:{self.args.port}/render (profile {self.args.profile}, "
                f"backend {self.args.backend}, key {'set' if self.key else 'NOT SET'})")
            await stop
        if self.session is not None:
            self.session.close()
        if self.pre is not None:            # rstart
            self.pre.abort("shutdown")
        self.engines.close_all()


# ------------------------------------------------------------------------------------------------ one-shot precompile
def _hub_busy(urls):
    """-> the first hub link (an app /health URL) that has a session or a local render box up, or ''.
    Unreachable counts as busy (a restarting service may start a session any moment)."""
    import urllib.request
    for u in [x for x in (urls or "").split(",") if x]:
        try:
            with urllib.request.urlopen(u, timeout=3) as r:
                j = json.loads(r.read() or b"{}")
        except Exception:  # noqa: BLE001
            return u + " (unreachable)"
        if j.get("session") or (j.get("provider") == "local" and j.get("box") not in ("stopped", None)):
            return u
    return ""


def precompile_once(a):
    """fill the shader caches now (after a deploy every character is cold) without serving: the same
    Precompiler as the service's, in this process, then exit.  It stops (exit 3) the moment a hub link in
    --precompile-yield-url has a session or a local render box up (that link's own server takes the GPU and the
    character's cache dir; re-run it later); the caches already filled stay."""
    os.environ.setdefault("AVATAR_PRECOMPILE_DELAY_S", "0")
    if not os.environ.get("TA_OUT") or os.environ.get("AVATAR_GLCACHE", "1") == "0":
        sys.exit("precompile-once: needs TA_OUT and the per-character cache (AVATAR_GLCACHE)")
    srv = Server(a)
    pc = a.precompile or "all"
    chars = CHARACTERS if pc == "all" else [c for c in pc.split(",") if c in CHARACTERS]
    sizes = [tuple(int(v) for v in x.split("x")) for x in a.precompile_sizes.split(",") if "x" in x]
    t0 = time.time()
    busy = _hub_busy(a.precompile_yield_url)
    if busy:
        log(f"precompile-once: not started, {busy} is busy")
        sys.exit(3)
    pre = Precompiler(srv, chars, sizes, live=False)
    resume = float(a.precompile_resume_s or 0)
    while pre.th.is_alive():
        busy = _hub_busy(a.precompile_yield_url)
        if busy:
            pre.hold = True
            pre.abort("hub link " + busy)
            log(f"precompile-once: paused after {time.time() - t0:.0f} s, {busy} is busy; {json.dumps(pre.status())}")
            if time.time() - t0 > resume:
                sys.exit(3)
            while _hub_busy(a.precompile_yield_url) and time.time() - t0 < resume:   # wait it out
                time.sleep(15.0)
            if time.time() - t0 >= resume:
                sys.exit(3)
            log("precompile-once: resumed")
            pre.hold = False
        pre.th.join(2.0)
    log(f"precompile-once: done in {time.time() - t0:.0f} s; {json.dumps(pre.status())}")
    print(json.dumps(dict(pre.status(), s=round(time.time() - t0, 1))))


# ------------------------------------------------------------------------------------------------ prewarm (bakes)
def prewarm(args):
    """Bake every character's background at the given sizes into $TA_OUT (render.py's cache), one subprocess per
    bake so each GL context is released; with --lock each bake holds that flock (a shared GPU lock)."""
    import fcntl
    from avatar.render_worker import bg_cached
    chars = CHARACTERS if args.characters == "all" else args.characters.split(",")
    sizes = [tuple(int(v) for v in s.split("x")) for s in args.prewarm.split(",")]
    out = []
    for w, h in sizes:
        for ch in chars:
            if bg_cached(ch, w, h) and not getattr(args, "prewarm_compile", False):
                out.append({"character": ch, "size": f"{w}x{h}", "baked": False, "cached": True})
                continue
            # build the REAL-TIME engine at the profile's preset: it bakes the background AND compiles the rt
            # programs into the NVIDIA on-disk shader cache, so a session's first start of this character is warm
            preset = (profile_for(args.profile, ch, h).get("opts") or {}).get("preset", "auto")
            code = ("import sys,time; sys.path[:0]=[%r,%r]; import rt_engine; t=time.time(); "
                    "e=rt_engine.RTEngine(%r,%d,%d,%r if %r!='auto' else __import__('live.backends.rt',fromlist=['x']).default_preset(%r,%d,%d,24),'gpu'); "
                    "print(round(time.time()-t,1), e.init_times)" %
                    (ROOT, os.path.join(ROOT, "engine"), ch, w, h, preset, preset, ch, w, h))
            lockf = open(args.lock, "a") if args.lock else None
            try:
                if lockf:
                    fcntl.flock(lockf, fcntl.LOCK_EX)
                t = time.time()
                env = dict(os.environ)
                from avatar.render_worker import glcache_dir          # the cache a session's worker reads
                gd = glcache_dir(ch)
                if gd:
                    os.makedirs(gd, exist_ok=True)
                    env.update(__GL_SHADER_DISK_CACHE_PATH=gd, AVATAR_GLCACHE_SET="1")
                r = subprocess.run(["nice", "-n", "10", sys.executable, "-c", code], capture_output=True, text=True,
                                   env=env)
                ok = r.returncode == 0 and bg_cached(ch, w, h)
            finally:
                if lockf:
                    fcntl.flock(lockf, fcntl.LOCK_UN)
                    lockf.close()
            rec = {"character": ch, "size": f"{w}x{h}", "baked": ok, "s": round(time.time() - t, 1),
                   "engine": (r.stdout or "").strip()[-200:]}
            if not ok:
                rec["error"] = (r.stderr or r.stdout)[-400:]
            out.append(rec)
            log(json.dumps(rec))
    print(json.dumps(out, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8770")))
    ap.add_argument("--key-env", default="RENDER_KEY", help="environment variable holding the shared secret")
    ap.add_argument("--insecure-no-key", action="store_true", help="allow serving without a key (local tests only)")
    ap.add_argument("--profile", default=os.environ.get("AVATAR_PROFILE", "local"), help="profiles.json section")
    ap.add_argument("--backend", default=os.environ.get("AVATAR_BACKEND", "auto"),
                    help="auto (rt if it imports, else v2 spp=1) | rt | v2 | package.module:Class")
    ap.add_argument("--rt-tree", default=os.environ.get("AVATAR_RT_TREE", ""),
                    help="a checkout with live/backends/rt.py, used for 'rt' while this tree has none")
    ap.add_argument("--width", type=int, default=960)
    ap.add_argument("--height", type=int, default=540)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--codec", default="h264", choices=["h264", "jpeg"])
    ap.add_argument("--bitrate", type=int, default=900_000)
    ap.add_argument("--no-nvenc", action="store_true", default=os.environ.get("AVATAR_NVENC", "1") == "0",
                    help="libx264 only (AVATAR_NVENC=0; NVENC falls back by itself when slow)")
    ap.add_argument("--enc-threads", type=int, default=4)
    ap.add_argument("--late-ms", type=float, default=100.0, help="a job this far past due means the renderer is behind")
    ap.add_argument("--max-pending-s", type=float, default=20.0)
    ap.add_argument("--clock-window", type=float, default=10.0)
    ap.add_argument("--max-engines", type=int, default=int(os.environ.get("AVATAR_MAX_ENGINES", "1")),
                    help="warm engines kept (1 on a small card such as a 2 GB K620; 11 on a 24 GB card makes every switch instant)")
    ap.add_argument("--idle-release-s", type=float, default=600.0)
    ap.add_argument("--prewarm-engines", default=os.environ.get("AVATAR_PREWARM_ENGINES", ""),
                    help="'all' or fox,bear,...: engines started warm at boot at the profile's size (big GPU; set "
                         "--max-engines to at least that many)")
    ap.add_argument("--prewarm", default="", help="WxH[,WxH...]: bake backgrounds and exit")
    ap.add_argument("--characters", default="all")
    ap.add_argument("--prewarm-compile", action="store_true",
                    help="with --prewarm: build every engine even when its background is cached (fills the shader cache "
                         "after a shader change, so the first start of each character is warm)")
    ap.add_argument("--lock", default="", help="flock file held around each bake (a shared GPU lock)")
    ap.add_argument("--precompile", default=os.environ.get("AVATAR_PRECOMPILE", ""),
                    help="'all' or muse,fox,...: compile these characters' programs into their shader caches in "
                         "the background (class Precompiler); '' = off (the default: the service turns it on with "
                         "AVATAR_PRECOMPILE=all, measured on the hub's K620; tests / private servers stay off)")
    ap.add_argument("--precompile-sizes", default=os.environ.get("AVATAR_PRECOMPILE_SIZES", ""),
                    help="WxH[,WxH]: the sizes to precompile (default: the size sessions last used per character)")
    ap.add_argument("--precompile-live", default=os.environ.get("AVATAR_PRECOMPILE_LIVE", "1"),
                    help="1 = may run during a live session (one core, nice 19, no bakes); 0 = only while idle")
    ap.add_argument("--precompile-once", action="store_true",
                    help="run the precompile now (--precompile, default all) without serving, then exit")
    ap.add_argument("--precompile-yield-url", default=os.environ.get("AVATAR_PRECOMPILE_YIELD_URL", ""),
                    help="with --precompile-once: app /health URL(s), comma-separated; stop when one has a session")
    ap.add_argument("--precompile-resume-s", default=os.environ.get("AVATAR_PRECOMPILE_RESUME_S", "0"),
                    help="with --precompile-once: wait out a busy hub link and go on, for up to this many seconds in all "
                         "(0 = exit 3 at the first busy link)")
    a = ap.parse_args(argv)
    if a.rt_tree:
        os.environ["AVATAR_RT_TREE"] = a.rt_tree
    if a.prewarm:
        return prewarm(a)
    if a.precompile_once:
        return precompile_once(a)
    if not os.environ.get(a.key_env) and not a.insecure_no_key:
        sys.exit(f"refusing to serve: ${a.key_env} is empty (or pass --insecure-no-key for a local test)")
    asyncio.run(Server(a).run())


if __name__ == "__main__":
    main()
