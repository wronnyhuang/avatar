"""The causal heart of the live loop, with no clock and no renderer in it: audio chunks in, output-frame jobs out.

    core = LiveCore("orb", lookahead_ms=133, fps=24, resample="hold")
    for job in core.push(pcm):          # int16 PCM, 24 kHz mono, any chunk size
        ...                             # job.j, job.t, job.index, job.params, job.horizon, job.cursor
    for job in core.flush(): ...        # end of stream only

The animator (anim.lipstream.StreamingLipAnimator) releases 30 fps rows; row i depends on audio[: 800 i + H] with
H = max(400 A, 1608) samples (A = lookahead in 16.7 ms model steps; life keeps its own 67 ms) and is released the moment
that much audio has arrived.  The output frame rate is 30 (row j = frame j) or 24, resampled causally:

  hold    frame j (time u = j/24) shows row floor(30 u) = floor(5 j / 4): the newest row whose time is <= u.  It needs no
          audio later than row floor(30 u) does, so it adds NO latency and no lookahead; the instant shown trails the
          frame's own time by 0, 8.3, 16.7 or 25 ms (cycle of 4 frames, mean 12.5 ms).  Row 4k+4 of every 5 is unused.
  linear  frame j blends rows floor(30 u) and the next one with weight frac(30 u), so it shows exactly the instant u.
          The next row is released (t_next - u) later than u's own: 0, 25, 16.7, 8.3 ms over the 4-frame cycle (mean
          12.5 ms, max 25 ms), so the frame's audio horizon and its latency both grow by that much.

with hold at 24 fps the MOUTH steps 2, 2, 2, 4 model steps (33, 33, 33, 67 ms) per frame - a 6 Hz
stutter on the lips only.  lip_resample="step" gives each frame's lip columns the animator's own 60 Hz mouth at the
frame's time minus a fixed trail (lip_trail_steps, default 1.5 steps = 25 ms, the hold's worst case), linear between two
model steps: every frame advances the same 2.5 steps.  The life columns keep the hold.  At 1.5 steps no frame (24 or
20 fps) needs audio past its hold row: release times and horizons are the hold's exactly, so no added latency; the
mouth's mean trail goes 12.5 -> 25 ms (it still leads the voice).  A trail of 0.5 makes frames 2 and 3 of every 4 wait
one model step (16.7 ms) more, still within t + lookahead.  Env AVATAR_LIP_RESAMPLE=hold|step,
AVATAR_LIP_TRAIL_STEPS (used when the constructor gets None).

job.horizon is the number of samples the job's params may depend on; tests/test_live_causal.py proves no job depends on
audio past it and that it never exceeds t + lookahead (+ the linear resampler's documented extra).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

import math
import os

from anim.bridge import legacy_from_lips
from anim.lipstream import DEFAULT_LEAD, LIP_IDX, StreamingLipAnimator
from anim.schema import FPS as ROW_FPS, SAMPLE_RATE
from anim.stream import SPF

RESAMPLERS = ("hold", "linear")
LIP_RESAMPLERS = ("hold", "step")
LIP_RESAMPLE_DEFAULT = "step"      # measured (scorecard) - AVATAR_LIP_RESAMPLE=hold = the old hold
LIP_TRAIL_DEFAULT = 1.5            # steps: the smallest trail that never waits past the hold's own row at 24 or 20 fps
STEP_SAMPLES = 400          # one model step of the lip animator


@dataclass
class Job:
    j: int                  # output frame index at the output fps
    t: float                # stream time (s) this frame depicts: j / fps
    index: int              # 30 fps row index handed to the backend (time-driven scenery uses index / 30)
    params: np.ndarray      # float32 row (blended for linear)
    rows: tuple             # the 30 fps rows it was made from
    horizon: int            # samples of audio its params may depend on
    cursor: int             # samples received when it was released
    meta: dict = field(default_factory=dict)


class LiveCore:
    def __init__(self, character="orb", lookahead_ms=133.0, fps=30, resample="hold", lead_frames=DEFAULT_LEAD,
                 animator=None, lip_resample=None, lip_trail_steps=None):
        if fps not in (24, 30):
            raise ValueError("fps must be 24 or 30")
        if resample not in RESAMPLERS:
            raise ValueError(f"resample must be one of {RESAMPLERS}")
        self.fps, self.resample = int(fps), resample
        self.anim = animator or StreamingLipAnimator(character, lookahead_ms=lookahead_ms, lead_frames=lead_frames)
        lr = lip_resample or os.environ.get("AVATAR_LIP_RESAMPLE", "").strip() or LIP_RESAMPLE_DEFAULT
        if lr not in LIP_RESAMPLERS:
            raise ValueError(f"lip_resample must be one of {LIP_RESAMPLERS}")
        self.lip_resample = lr
        self.lip_trail = float(lip_trail_steps if lip_trail_steps is not None
                               else os.environ.get("AVATAR_LIP_TRAIL_STEPS", "") or LIP_TRAIL_DEFAULT)
        self.steps = None           # {model step: lip columns}, step mode only
        if lr == "step" and hasattr(self.anim, "keep_steps") and hasattr(self.anim, "A_used"):
            self.steps = self.anim.keep_steps()
        self.H = int(self.anim._look_samples)       # per-row horizon past the row's own time, samples
        self.cursor = 0
        self.rows = {}                  # 30 fps rows not yet consumed by every output frame that needs them
        self.next_j = 0
        self.done = False

    # ----------------------------------------------------------- the resampler's arithmetic (exact integers)
    def rows_for(self, j):
        """(i0, i1, frac) for output frame j: i1 is None when the frame lands exactly on row i0."""
        if self.fps == ROW_FPS:
            return j, None, 0.0
        num = j * ROW_FPS
        i0, r = divmod(num, self.fps)
        if r == 0 or self.resample == "hold":
            return i0, None, 0.0
        return i0, i0 + 1, r / self.fps

    def allowed_horizon(self, j):
        """The most audio (samples) frame j may depend on: its own time + the lookahead, plus for linear 24 fps
        the distance to the next row.  Used by the tests, and logged."""
        i0, i1, _ = self.rows_for(j)
        last = i0 if i1 is None else i1
        if self.steps is not None and self.fps != ROW_FPS:      # lips (P4)
            return max(last * SPF + self.H, max(self.lip_steps_for(j)[1], 0) * STEP_SAMPLES)
        return last * SPF + self.H

    def lookahead_samples(self):
        return self.H

    # ----------------------------------------------------------- streaming
    def push(self, pcm):
        pcm = np.asarray(pcm)
        self.cursor += pcm.size
        return self._take(self.anim.push(pcm))

    def flush(self):
        self._flushing = True
        out = self._take(self.anim.flush())
        self.done = True
        return out

    def lip_steps_for(self, j):
        """(lo, hi, w): frame j's lip columns = steps lo..hi of the 60 Hz mouth, weight w on hi (step mode)."""
        x = self.anim.A_used + j * 60.0 / self.fps - self.lip_trail
        lo = math.floor(x + 1e-9)
        w = x - lo
        return (lo, lo, 0.0) if w < 1e-6 else (lo, lo + 1, w)

    def _take(self, frames):
        for f in frames:
            self.rows[f.index] = f.params
        out = []
        step = self.steps is not None and self.fps != ROW_FPS
        if self.steps is not None and not step:
            self.steps.clear()          # 30 fps: rows are the frames, nothing to resample
        while True:
            i0, i1, frac = self.rows_for(self.next_j)
            last = i0 if i1 is None else i1
            if last not in self.rows:
                break
            j = self.next_j
            horizon = last * SPF + self.H
            if step:
                lo, hi, w = self.lip_steps_for(j)
                lo, hi = max(lo, 0), max(hi, 0)
                if hi not in self.steps and not self.done and not getattr(self, "_flushing", False):
                    break                       # the next model step is one step (16.7 ms of audio) away
                if hi not in self.steps:        # end of stream: the newest step there is
                    hi = max(k for k in self.steps if k <= hi) if any(k <= hi for k in self.steps) else lo
                    w = 0.0 if hi == lo else w
                horizon = max(horizon, hi * STEP_SAMPLES)
            if i1 is None:
                p = self.rows[i0].copy()
                used = (i0,)
            else:
                a, b = self.rows[i0], self.rows[i1]
                p = (a + np.float32(frac) * (b - a)).astype(np.float32)
                used = (i0, i1)
            if step and lo in self.steps:
                a, b = self.steps[lo], self.steps.get(hi, self.steps[lo])
                p[LIP_IDX] = a + np.float32(w) * (b - a)
                legacy_from_lips(p)
            out.append(Job(j, j / self.fps, i0, p, used, horizon, self.cursor))
            self.next_j += 1
            # rows older than the next frame's first row are never needed again
            n0 = self.rows_for(self.next_j)[0]
            for k in [k for k in self.rows if k < n0]:
                del self.rows[k]
            if step:
                s0 = self.lip_steps_for(self.next_j)[0]
                for k in [k for k in self.steps if k < s0]:
                    del self.steps[k]
        return out


def sample_index(t):
    return int(round(t * SAMPLE_RATE))
