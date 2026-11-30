#!/usr/bin/env python3
"""where a render worker's start goes, stage by stage, measured the way the server runs it (a spawned
child running avatar.render_worker.main over a Pipe), up to the first ENCODED frame.

  flock /tmp/gpu.lock python -I tools/start_prof.py muse junor fox hooty [--size 480x270] [--profile local]
        [--env K=V ...] [--json out.jsonl]

Per character, one JSON line:
  spawn_to_main_s   process spawn + interpreter + unpickle until the target runs
  import_s          resolve_backend (moderngl, numpy, the engine modules)
  ctx_s             moderngl.create_standalone_context (EGL)
  programs          number of ctx.program calls; compile_sum_s their total; compile_top the slowest five
  init_times        the engine's own split (compile_s, bg_s, body_s, prewarm_s, mesh_s ...)
  ready_s           spawn -> "ready" (the backend built, warm-up frames drawn)
  first_frame_s     spawn -> the first encoded frame back (encoder open + one job)
The size / preset come from avatar/profiles.json like a real session (--size overrides the size only).
"""
import json, multiprocessing as mp, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path[:0] = [ROOT, os.path.join(ROOT, "engine")]


def _child(conn, character, w, h, backend, opts, t_spawn, out_path):
    t_main = time.time()
    rec = {"spawn_to_main_s": round(t_main - t_spawn, 3), "progs": []}
    import moderngl
    orig_ctx = moderngl.create_standalone_context

    def ctx_wrap(*a, **k):
        t = time.time()
        c = orig_ctx(*a, **k)
        rec["ctx_s"] = round(time.time() - t, 3)
        rec["gl"] = {"renderer": c.info.get("GL_RENDERER"), "version": c.info.get("GL_VERSION")}
        return c
    moderngl.create_standalone_context = ctx_wrap
    orig_prog = moderngl.Context.program

    def prog_wrap(self, *a, **k):
        t = time.time()
        p = orig_prog(self, *a, **k)
        n = len(k.get("fragment_shader") or "") + len(k.get("vertex_shader") or "")
        rec["progs"].append((round(time.time() - t, 3), n))
        return p
    moderngl.Context.program = prog_wrap
    from avatar import render_worker
    t = time.time()
    render_worker.resolve_backend(backend)
    rec["import_s"] = round(time.time() - t, 3)
    from live.backends import rt as rtb
    orig_init = rtb.RTBackend.__init__
    box = {}

    def init_wrap(self, *a, **k):
        box["be"] = self
        return orig_init(self, *a, **k)
    rtb.RTBackend.__init__ = init_wrap

    class C:
        def send(self, msg):
            if msg[0] == "ready":
                be = box.get("be")
                rec["init_times"] = dict(getattr(getattr(be, "eng", None), "init_times", {}) or {})
                rec["ready_wall"] = time.time()
                pc = sys.modules.get("progcache")
                rec["progcache"] = pc.stats() if pc else None
                with open(out_path, "w") as f:
                    json.dump(rec, f)
            conn.send(msg)

        def recv(self):
            return conn.recv()

        def __getattr__(self, k):
            return getattr(conn, k)
    render_worker.main(C(), character, w, h, backend, opts)


def run(character, size, profile, enc_cfg, out_dir):
    from avatar.render_server import profile_for
    p = profile_for(profile, character, size[1] if size else None)
    w, h = size if size else (p.get("width", 640), p.get("height", 360))
    backend, opts = p.get("backend", "rt"), dict(p.get("opts", {}))
    out_path = os.path.join(out_dir, f"prof_{character}_{os.getpid()}.json")
    ctx = mp.get_context("spawn")
    a, b = ctx.Pipe()
    t0 = time.time()
    proc = ctx.Process(target=_child, args=(b, character, w, h, backend, opts, t0, out_path), daemon=True)
    proc.start()
    b.close()
    res = {"character": character, "w": w, "h": h, "backend": backend, "opts": opts, "stages": []}
    from anim.schema import NPARAMS
    import numpy as np
    deadline = t0 + 600
    sent_job = False
    while time.time() < deadline:
        if not a.poll(1.0):
            if not proc.is_alive():
                res["error"] = "worker exited"
                break
            continue
        msg = a.recv()
        k = msg[0]
        now = round(time.time() - t0, 3)
        if k == "status":
            res["stages"].append((msg[1], now))
        elif k == "ready":
            res["ready_s"] = now
            res["ready_info"] = {x: msg[1].get(x) for x in ("init_ms", "warm_ms", "bg_cached", "preset")}
            a.send(("encoder", dict(enc_cfg, width=w, height=h)))
        elif k == "encoder":
            res["encoder"] = msg[1].get("encoder")
            res["encoder_open_ms"] = msg[1].get("open_ms")
            a.send(("job", 0, 0, np.zeros(NPARAMS, np.float32), True, time.time()))
            sent_job = True
        elif k == "frame" and sent_job:
            res["first_frame_s"] = now
            break
        elif k == "error":
            res["error"] = str(msg[1])[-600:]
            break
    if float(os.environ.get("PROF_HOLD_S", "0")) > 0:      # keep the engine alive (cache-sharing experiments)
        time.sleep(float(os.environ["PROF_HOLD_S"]))
    try:
        a.send(("quit",))
    except Exception:
        pass
    proc.join(10)
    if proc.is_alive():
        proc.kill()
    try:
        rec = json.load(open(out_path))
        os.unlink(out_path)
        progs = rec.pop("progs")
        rec.pop("ready_wall", None)
        res.update(rec)
        res["programs"] = len(progs)
        res["compile_sum_s"] = round(sum(x[0] for x in progs), 3)
        res["compile_top"] = sorted(progs, reverse=True)[:5]
    except (OSError, ValueError) as e:
        res.setdefault("error", f"no child record: {e}")
    return res


def main():
    args = sys.argv[1:]
    size = None
    profile = "local"
    out = None
    chars = []
    i = 0
    while i < len(args):
        x = args[i]
        if x == "--size":
            size = tuple(int(v) for v in args[i + 1].split("x")); i += 2
        elif x == "--profile":
            profile = args[i + 1]; i += 2
        elif x == "--env":
            k, _, v = args[i + 1].partition("="); os.environ[k] = v; i += 2
        elif x == "--json":
            out = args[i + 1]; i += 2
        else:
            chars.append(x); i += 1
    enc = {"codec": "h264", "fps": 24, "bitrate": 250000, "gop_s": 2.0, "nvenc": False, "quality": 80, "threads": 2}
    out_dir = os.environ.get("TMPDIR", "/tmp")
    for ch in chars:
        r = run(ch, size, profile, enc, out_dir)
        line = json.dumps(r)
        print(line, flush=True)
        if out:
            with open(out, "a") as f:
                f.write(line + "\n")


if __name__ == "__main__":
    main()
