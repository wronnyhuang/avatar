#!/usr/bin/env python3
"""frames rendered with programs from the shader disk cache vs a fresh compile (max |diff| must be 0).

  python -I tools/cache_parity.py render <character> <out.npy> [--size 480x270] [--frames 12]
  python -I tools/cache_parity.py compare a.npy b.npy

render: builds the live backend exactly as a session does at that size (profile preset; AVATAR_ADAPTIVE=0 so the tier
cannot differ between runs), draws a fixed moving pose sequence (frame numbers 0..N-1) and saves the RGB frames.  Run it
once with __GL_SHADER_DISK_CACHE=0 (a fresh compile) and once against a warm cache directory.
"""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "engine")]
import numpy as np  # noqa: E402


def render(ch, out, size, frames):
    os.environ["AVATAR_ADAPTIVE"] = "0"
    from avatar.render_server import profile_for
    from avatar import render_worker
    from tools.rig_bench import pose_track
    w, h = size
    p = profile_for("local", ch, h)
    cls, _, _ = render_worker.resolve_backend(p.get("backend", "rt"))
    t = time.time()
    be = cls(ch, w, h, **dict(p.get("opts", {})))
    init = time.time() - t
    P = pose_track(frames, "move")
    imgs = [np.asarray(be.render(k, P[k])) for k in range(frames)]
    np.save(out, np.stack(imgs))
    print(json.dumps({"character": ch, "init_s": round(init, 2), "init_times": getattr(be.eng, "init_times", None),
                      "frames": frames, "shape": list(imgs[0].shape)}))


def compare(a, b):
    A, B = np.load(a), np.load(b)
    d = np.abs(A.astype(np.int16) - B.astype(np.int16))
    print(json.dumps({"a": os.path.basename(a), "b": os.path.basename(b), "shape": list(A.shape),
                      "max_diff": int(d.max()), "pixels_diff": int((d.max(axis=-1) > 0).sum())}))


if __name__ == "__main__":
    args = sys.argv[1:]
    size, frames = (480, 270), 12
    if "--size" in args:
        i = args.index("--size"); size = tuple(int(v) for v in args[i + 1].split("x")); del args[i:i + 2]
    if "--frames" in args:
        i = args.index("--frames"); frames = int(args[i + 1]); del args[i:i + 2]
    if args[0] == "render":
        render(args[1], args[2], size, frames)
    else:
        compare(args[1], args[2])
