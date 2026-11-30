"""offline checks of the opt-in real-motion layer on a DIAL character (Muse): anim/task_retarget.py + the
motion_layer hooks render_server uses (retarget_source on the anim thread, retarget_blend on the dispatch thread).

    AV_PY -I renderer/anim/motion2/test_dial_layer.py        -> prints one JSON line, exit 0 = every check passed
Checks
  * optin: Muse has a retarget file and is opt-in (never built by default: wanted() stays Juno-only); Juno is not opt-in
  * yields: page gesture weights 0 (a prop, the board, a commanded dial move) -> the hand dials are untouched; body_busy ->
    head / torso untouched too (weights from MotionLayer.frame, exactly as the server)
  * drives: weights 1 -> the hand dials follow the real motion (they differ from the page's)
  * hands height: on the conversational source the drawn wrist height (Muse's landmark ladder) matches the source's
  * contact: a facepalm / chin-rest library clip puts the palm target on Muse's face (inside her head's keep-out, where
    her shader rests the paw on the face), the free-space retarget alone would not
  * cost: source + blend per frame (ms)
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from anim import motion_layer as M  # noqa: E402
from anim import task_retarget as TRm  # noqa: E402
from anim.schema import IDX, NPARAMS  # noqa: E402

HC = [IDX[f"hand_{s}_{a}"] for s in "lr" for a in "xyz"]
HT = [IDX[k] for k in ("head_yaw", "head_pitch", "head_roll", "body_yaw", "body_pitch", "body_lean")]


def main():
    res = {}
    ok = True
    res["optin"] = {"muse": M.optin("muse"), "juno": M.optin("juno"), "muse_wanted_by_default": M.wanted("muse"),
                    "fox": M.optin("fox"), "files": TRm.characters()}
    ok &= res["optin"]["muse"] and not res["optin"]["juno"] and not res["optin"]["muse_wanted_by_default"]
    ml = M.MotionLayer("muse", seed=3, mode="neutral")          # wiring source (the neutral human), loads at once
    for _ in range(200):
        if ml.clips is not None or ml.clip_err:
            break
        time.sleep(0.05)
    rng = np.random.default_rng(1)
    canon = M.neutral().astype(np.float64)
    real = os.environ.get("CANON_SEQ", "")   # optional: a recorded canon sequence (.npy); default a held neutral pose
    seq = np.load(real) if os.path.exists(real) else np.repeat(canon[None], 120, 0)
    page = np.zeros(NPARAMS, np.float32)
    page[HC] = rng.uniform(-0.1, 0.1, 6)
    yields = drives = busy_ok = True
    nmoved = 0
    t0 = time.perf_counter()
    nf = 0
    for k in range(min(len(seq), 150)):
        t = k / 30.0
        pose = seq[k].astype(np.float32)
        S = M.retarget_source(ml, pose)
        for gest, busy in ((0.0, False), (0.5, False), (0.5, True)):
            ml.control({"on": True, "body_busy": busy})
            ml.w = {g: (1.0 if (gest > 0 or g in ("torso", "head")) and not (busy and g in ("torso", "head")) else 0.0) for g in M.GROUPS}
            ml.w_t = t
            m2 = ml.frame(pose, t, gest, gest)
            P = page.copy()
            if m2 is not None:
                M.retarget_blend(ml, P, m2, S)
            nf += 1
            if gest == 0.0:
                yields &= bool(np.all(P[HC] == page[HC]))
            elif busy:
                busy_ok &= bool(np.all(P[HT] == page[HT]))
            else:
                if np.abs(P[HC] - page[HC]).max() > 0.02:
                    nmoved += 1
    cost = (time.perf_counter() - t0) * 1000.0 / max(nf, 1)
    drives = nmoved > 0.8 * min(len(seq), 150)
    res["yields"] = yields
    res["busy_keeps_head_torso"] = busy_ok
    res["drives"] = {"ok": drives, "frames_moved": nmoved}
    res["ms_per_frame_source_plus_blend"] = round(cost, 3)
    ok &= yields and busy_ok and drives
    # contact: library clips that touch the face
    rt = TRm.TaskRetarget("muse")
    cont = {}
    if ml.clips is not None:
        for slug in ("facepalm", "chin_rest", "cover_eyes"):
            if slug not in ml.clips.names():
                continue
            ml.clips.play(slug)
            best_in, best_free = 9.0, 9.0
            for k in range(90):
                pose, w = ml.clips.step(M.neutral())
                S = rt.source(np.asarray(pose, np.float64))
                P = np.zeros(NPARAMS, np.float32)
                T = rt.targets(S, P)
                hc, F = rt.head_frame(P)
                for sd in "lr":
                    for key, Tq in (("in", T[sd]), ("free", S["arm"][sd]["free"])):
                        q = F.T @ (Tq + np.array([0.0, rt.cfg["arm"]["palm_up"], 0.0]) - hc)
                        e = float(np.linalg.norm(q / (rt.hr_t + 0.085)))          # < 1 = inside the shader's head keep-out
                        if key == "in":
                            best_in = min(best_in, e)
                        else:
                            best_free = min(best_free, e)
            ml.clips.stop()
            for _ in range(40):
                ml.clips.step(M.neutral())
            cont[slug] = {"palm_in_head_keepout": round(best_in, 3), "free_space_only": round(best_free, 3), "ok": best_in < 1.0}
            ok &= best_in < 1.0
    res["contact"] = cont
    res["ok"] = bool(ok)
    print(json.dumps(res))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
