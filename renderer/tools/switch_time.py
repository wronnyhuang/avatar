#!/usr/bin/env python3
"""seconds from a character request to that character's first video frame, through a real render server
(the hub's part played here: 20 ms silence ticks on the timeline the whole time, like the hub between turns).

  RENDER_KEY=k python -I tools/switch_time.py --url ws://127.0.0.1:18120/render --chars muse,fox,mm,juno \
      [--size 480x270] [--hold-s 4] [--t0 <epoch of the server spawn>] [--json out.jsonl]

The first character is the session "start" (with --t0: also seconds from the server process spawn to that first
frame = the renderer's cold start), every next one a {"type":"character"} switch.  Per step: ready_s (request ->
"ready"), first_frame_s (request -> the first 'V' after that ready), engine_init_ms / init_ms from the ready message,
and frames_during (old-character frames received while the switch was pending).
"""
import argparse, asyncio, json, os, struct, sys, time

A_HDR = struct.Struct("<B3xQ")
SR = 24000


async def main(a):
    from websockets.asyncio.client import connect
    key = os.environ.get("RENDER_KEY", "")
    url = a.url + (("&" if "?" in a.url else "?") + "key=" + key if key else "")
    w, h = (int(v) for v in a.size.split("x"))
    chars = a.chars.split(",")
    out = []
    t_conn0 = time.time()
    while True:                                  # the server may still be starting
        try:
            ws = await connect(url, max_size=2 ** 24, compression=None)
            break
        except OSError:
            if time.time() - t_conn0 > 120:
                raise
            await asyncio.sleep(0.2)
    state = {"pending": None, "t_req": None, "ready": None, "during": 0, "frames": 0}
    done = asyncio.Event()
    s0 = [0]
    t_tl = [None]

    async def ticker():
        pcm = bytes(2 * 480)
        while not done.is_set():
            if t_tl[0] is None:
                t_tl[0] = time.monotonic()
            due = t_tl[0] + s0[0] / SR
            await asyncio.sleep(max(0.0, due - time.monotonic()))
            await ws.send(A_HDR.pack(0x41, s0[0]) + pcm)
            s0[0] += 480

    async def receiver():
        async for m in ws:
            now = time.time()
            if isinstance(m, (bytes, bytearray)):
                if m[0] == 0x56:
                    state["frames"] += 1
                    p = state["pending"]
                    if p is not None and state["ready"] is not None:
                        p["first_frame_s"] = round(now - state["t_req"], 3)
                        if a.t0 and len(out) == 0:
                            p["cold_start_s"] = round(now - a.t0, 3)
                        out.append(p)
                        print(json.dumps(p), flush=True)
                        state["pending"] = None
                    elif p is not None:
                        state["during"] += 1
                continue
            j = json.loads(m)
            if j.get("type") == "stats" and state["pending"] is None and state.get("hold") is not None:
                hs = state["hold"]
                hs["n"] += 1
                hs["fps"].append(j.get("fps") or 0)
                hs["late"] += int(j.get("late") or 0)
                hs["render_p95"] = max(hs["render_p95"], float(j.get("render_p95") or 0))
            if j.get("type") == "ready" and state["pending"] is not None and not j.get("rate"):
                state["ready"] = j
                p = state["pending"]
                p.update(ready_s=round(now - state["t_req"], 3), engine_init_ms=j.get("engine_init_ms"),
                         init_ms=j.get("init_ms"), frames_during=state["during"])
            elif j.get("type") == "error":
                print("server error:", j.get("message"), file=sys.stderr, flush=True)
                if state["pending"] is not None:
                    state["pending"]["error"] = str(j.get("message"))[:300]

    rt = asyncio.create_task(receiver())
    tk = asyncio.create_task(ticker())
    for i, ch in enumerate(chars):
        state.update(pending={"step": i, "character": ch, "kind": "start" if i == 0 else "switch"},
                     t_req=time.time(), ready=None, during=0)
        if i == 0:
            await ws.send(json.dumps({"type": "start", "character": ch, "fps": 24, "codec": "h264", "bitrate": 250000,
                                      "width": w, "height": h, "backend": "auto", "nvenc": False}))
        else:
            await ws.send(json.dumps({"type": "character", "character": ch}))
        t = time.time()
        while state["pending"] is not None and time.time() - t < a.wait_s:
            await asyncio.sleep(0.05)
        if state["pending"] is not None:
            p = dict(state["pending"], timeout_s=a.wait_s)
            out.append(p)
            print(json.dumps(p), flush=True)
            state["pending"] = None
        state["hold"] = {"n": 0, "fps": [], "late": 0, "render_p95": 0.0}
        await asyncio.sleep(a.hold_s)
        hs = state.pop("hold")
        if hs["n"]:
            hp = {"hold_after": ch, "hold_s": a.hold_s, "stats_msgs": hs["n"], "fps_min": min(hs["fps"]),
                  "fps_mean": round(sum(hs["fps"]) / len(hs["fps"]), 2), "late": hs["late"],
                  "render_p95_max": hs["render_p95"]}
            print(json.dumps(hp), flush=True)
            out.append(hp)
    done.set()
    await ws.send(json.dumps({"type": "stop"}))
    await ws.close()
    tk.cancel()
    rt.cancel()
    if a.json:
        with open(a.json, "a") as f:
            for p in out:
                f.write(json.dumps(dict(p, label=a.label)) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--chars", default="muse,fox,mm,juno")
    ap.add_argument("--size", default="480x270")
    ap.add_argument("--hold-s", type=float, default=4.0)
    ap.add_argument("--wait-s", type=float, default=170.0)
    ap.add_argument("--t0", type=float, default=0.0)
    ap.add_argument("--json", default="")
    ap.add_argument("--label", default="")
    asyncio.run(main(ap.parse_args()))
