"""TASK-SPACE retarget of real human motion (canon1, 189 floats @ 30 fps) onto a DIAL character (Muse first).

Juno takes canon straight onto her bones (humans/canon_drive.py).  A dial character (the 77-dial rig: hands are IK
TARGETS its shader solves) needs the canon turned into dials.  An earlier test did that with the semantic
retarget (app/semantic/retarget: wrist offset in arm lengths -> contract hand space); its two visible defects were
hands riding high and hand-to-face moves landing beside Muse's big head.  This module fixes both GENERALLY:

  * free space: the wrist is placed relative to the character's OWN body landmarks — height on a landmark ladder
    (rest/lap -> chest -> chin -> eyes -> top of head, piecewise linear, the arm-length ratio outside it), across from
    the midline in proportion to its own rest width, depth from its rest by the arm-length ratio — then the
    character's own IK (its shader) draws the arm.  No joint angles are copied.
  * contact: when the source palm is near a source body landmark (face points, chest, hips, the other hand) the
    target keeps the offset to the SAME landmark on the character's body (soft-min over landmarks, smooth weight from
    `near` to `far`), so a facepalm lands on Muse's face whatever her head size.
  * head / torso: physical angles (relative to the population neutral, slow posture baseline removed) -> dials, ADDED
    on top of the page's (the page keeps gaze, nods, eyes-not-head following).  Fingers / palm roll / shrug as the
    semantic retarget.

Per-character numbers live in anim/motion2/retarget/<character>.json (a character without one never gets the layer).
Numpy only; one frame ~0.1-0.3 ms.  Motion data: CC BY-NC (research demo), the same notes as Juno's layer.

    rt = TaskRetarget("muse")
    S = rt.source(canon189)                    # source features of one frame (stateful: posture baseline)
    rt.blend(P, S, weights)                    # P = the frame's NPARAMS dial vector (after the RigMixer), in place
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RT_DIR = os.path.join(HERE, "motion2", "retarget")
_HUM = os.path.join(os.path.dirname(HERE), "humans")
if _HUM not in sys.path:
    sys.path.append(_HUM)
import canon_drive as cd  # noqa: E402

from .schema import IDX  # noqa: E402

DT = 1.0 / 30.0
_K = cd.BJ
_KS3, _KH, _KP = _K["spine3"], _K["head"], _K["root_rot"]
_SIDES = (("l", "r", 1.0), ("r", "l", -1.0))            # canon anatomical side -> rig side, screen sign (x)
# population resting wrist (chest frame, metres; app/semantic/retarget/maps/_pop_stats.json wrist medians + the rest
# shoulder offsets) = where a seated person's hands sit (lap / desk)
_REST_SRC = {"l": np.array([0.1201, -0.1750, 0.1889]), "r": np.array([-0.1351, -0.1648, 0.2053])}
_ARM_SRC = 0.2600 + 0.2494                               # SMPL neutral upper + forearm (canon_drive offsets)
_HIP_SRC = {"l": np.array([0.15, 0.05, 0.0]), "r": np.array([-0.15, 0.05, 0.0])}   # pelvis frame, iliac crest
_CURL_IDX = np.array([[9 * kk + 3 * q + 2 for q in range(3)] for kk in range(5)])
RANGE_HAND = (-1.2, 1.4)
# the source (human) head as an ellipsoid in the canon head frame (metres; canon_drive FACE_PTS span it: ears, nose, top)
_HEAD_C_SRC = np.array([0.0, 0.07, 0.012])
_HEAD_R_SRC = np.array([0.082, 0.125, 0.106])


def available(character):
    return bool(character) and os.path.isfile(os.path.join(RT_DIR, f"{character}.json"))


def characters():
    try:
        return sorted(f[:-5] for f in os.listdir(RT_DIR) if f.endswith(".json"))
    except OSError:
        return []


def _ss(e0, e1, x):
    t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
    return t * t * (3.0 - 2.0 * t)


def _euler_yxz(R):
    yaw = math.atan2(R[0, 2], R[2, 2])
    pitch = math.asin(min(max(-R[1, 2], -1.0), 1.0))
    roll = math.atan2(R[1, 0], R[1, 1])
    return yaw, pitch, roll


def _rot(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Ry @ Rx @ Rz


def _soft(v, L, k=0.75):
    a = abs(v); kn = k * L; r = (1 - k) * L
    return v if a <= kn else math.copysign(kn + r * math.tanh((a - kn) / r), v)


def fk(c):
    """canon (189,) -> (G (14,3,3) globals, P (14,3) joint positions, palm {side: (3,)}), canon world (metres)."""
    R = cd.rodrigues_aa(np.asarray(c, np.float64)[cd._BCOLS].reshape(-1, 3))
    G = np.empty((len(cd.BODY), 3, 3))
    for k in range(len(cd.BODY)):
        p = cd.BPAR[k]
        G[k] = R[k] if p < 0 else G[p] @ R[k]
    P = np.zeros((len(cd.BODY), 3))
    GO = np.einsum("kij,kj->ki", G[cd._BPAR1], cd._BOFF[1:])
    for k in range(1, len(cd.BODY)):
        P[k] = P[cd.BPAR[k]] + GO[k - 1]
    palm = {"l": P[_K["wrist_l"]] + G[_K["wrist_l"]] @ cd._PALM_LR[0],
            "r": P[_K["wrist_r"]] + G[_K["wrist_r"]] @ cd._PALM_LR[1]}
    return G, P, palm


class TaskRetarget:
    def __init__(self, character="muse", cfg=None):
        self.character = character
        self.cfg = cfg or json.load(open(os.path.join(RT_DIR, f"{character}.json")))
        c = self.cfg
        a = c["arm"]
        self.sh_t = np.array(a["shoulder"], float)
        self.rest_t = np.array(a["rest"], float)
        self.L_t = float(a["length"])
        self.k_arm = self.L_t / _ARM_SRC
        h = c["head"]
        self.neck_t, self.hc0_t, self.hr_t = (np.array(h[k], float) for k in ("neck", "centre", "radii"))
        self.face_n = list(cd.FACE_PTS)
        self.face_src = np.array([cd.FACE_PTS[n] for n in self.face_n], float)
        self.face_t = np.array([c["face_pts"][n] for n in self.face_n], float)
        # per face landmark: where the character's own landmark is minus where the head-ellipsoid map puts the human one
        ef = (self.face_src - _HEAD_C_SRC) / _HEAD_R_SRC
        self.face_warp = self.face_t - ef / np.linalg.norm(ef, axis=1, keepdims=True) * self.hr_t
        self.face_nrm_s = ef / _HEAD_R_SRC; self.face_nrm_s /= np.linalg.norm(self.face_nrm_s, axis=1, keepdims=True)
        nt = self.face_t / self.hr_t ** 2
        self.face_nrm_t = nt / np.linalg.norm(nt, axis=1, keepdims=True)
        self.body_n = [n for n in c["body_pts"]]
        self.body_t = np.array([c["body_pts"][n] for n in self.body_n], float)
        neu = cd.canon_neutral()
        self.neutral = neu
        G0, P0, _ = fk(neu)
        self.Rc0 = G0[_KS3]
        self.Rh0_rel = G0[_KS3].T @ G0[_KH]
        # the source ladder (chest frame of the neutral person) and the target ladder (upper-body space, head at rest)
        src_face = {n: self._chest(G0, P0, P0[_KH] + G0[_KH] @ np.array(cd.FACE_PTS[n])) for n in self.face_n}
        lad_s, lad_t = [], []
        for n in c["ladder_y"]:
            if n == "rest":
                lad_s.append(0.5 * (_REST_SRC["l"][1] + _REST_SRC["r"][1])); lad_t.append(self.rest_t[1])
            elif n in cd.CHEST_PTS:
                lad_s.append(cd.CHEST_PTS[n][1]); lad_t.append(c["body_pts"][n][1])
            else:
                lad_s.append(src_face[n][1]); lad_t.append(self.hc0_t[1] + c["face_pts"][n][1])
        self.lad_s, self.lad_t = np.array(lad_s), np.array(lad_t)
        self.base_ema = {}
        self._sh_off = {cs: np.array(cd.BODY[_K["collar_" + cs]][3]) + np.array(cd.BODY[_K["shoulder_" + cs]][3]) for cs in "lr"}
        self.ix = {k: IDX[k] for k in IDX}
        self.last = None

    # ------------------------------------------------------------------ source side (per canon frame)
    @staticmethod
    def _chest(G, P, p):
        return G[_KS3].T @ (p - P[_KS3])

    def reset(self):
        self.base_ema = {}

    def source(self, canon, baseline=True):
        """one canon frame -> source features: torso/head dial deltas, per side the free-space wrist target and the
        contact anchors (all in the character's terms except the face anchors, resolved at blend time on its head)."""
        c = self.cfg
        m = np.asarray(canon, np.float64).reshape(-1)
        if m.size < 189:
            m = np.concatenate([m, self.neutral[m.size:]])
        m = np.where(np.isfinite(m), m, self.neutral)
        G, P, palm = fk(m)
        Gc = G[_KS3]
        S = {"torso": {}, "head": {}, "arm": {}, "fingers": {}}
        # torso: chest orientation vs the neutral chest (yaw / pitch / roll) in the character's own radians per unit
        y, p, r = _euler_yxz(Gc @ self.Rc0.T)
        tc = c["torso"]
        rpu, g = tc["rad_per_unit"], tc["gain"]
        S["torso"] = {"body_yaw": g[0] * y / rpu[0], "body_pitch": g[1] * p / rpu[1], "body_lean": g[2] * (-r) / rpu[2],
                      "body_bounce": tc["bounce_gain"] * float(m[4])}
        y, p, r = _euler_yxz((Gc.T @ G[_KH]) @ self.Rh0_rel.T)
        hg = c["head_gain"]
        S["head"] = {"head_yaw": hg[0] * y, "head_pitch": hg[1] * p, "head_roll": hg[2] * (-r)}
        if baseline:
            bl = c.get("baseline") or {}
            al = 1.0 - math.exp(-DT / max(bl.get("tau_s", 6.0), 1e-3))
            for grp in ("torso", "head"):
                for k, v in S[grp].items():
                    w = (bl.get("params") or {}).get(k)
                    if w is None:
                        continue
                    e = self.base_ema.get(k, v)
                    if baseline != "hold":           # "hold": a clip frame re-retargeted off the anim thread reads only
                        e += (v - e) * al
                        self.base_ema[k] = e
                    S[grp][k] = v - w * e
        for k, lim in (("body_yaw", 1.0), ("body_pitch", 1.0), ("body_lean", 1.0), ("body_bounce", 1.0)):
            S["torso"][k] = _soft(S["torso"][k], lim, 0.7)
        for k, lim in (("head_yaw", 0.75), ("head_pitch", 0.55), ("head_roll", 0.5)):
            S["head"][k] = _soft(S["head"][k], lim, 0.6)
        # arms: chest-frame wrist / palm; landmarks in the same frame
        Gh, ph = G[_KH], P[_KH]
        phc = Gc.T @ (ph - P[_KS3])                                                       # head joint (chest frame)
        Rhc = Gc.T @ Gh                                                                   # head frame in the chest frame
        Lb = []
        for n in self.body_n:
            if n in cd.CHEST_PTS:
                Lb.append(np.array(cd.CHEST_PTS[n], float))
            elif n.endswith("_hip"):
                sd = "l" if n.startswith("left") else "r"
                Lb.append(self._chest(G, P, P[_KP] + G[_KP] @ _HIP_SRC[sd]))
            elif n == "belly":
                Lb.append(self._chest(G, P, P[_K["spine1"]] + G[_K["spine1"]] @ np.array([0.0, 0.0, 0.13])))
            else:
                Lb.append(np.full(3, 1e3))
        Lb = np.array(Lb)
        sh_off = self._sh_off
        cc = c["contact"]
        wr = {}
        for cs, rs, s in _SIDES:
            wq = self._chest(G, P, P[_K["wrist_" + cs]])
            pq = self._chest(G, P, palm[cs])
            wr[cs] = (wq, pq)
            free = self._free(wq, cs, s)
            # head contact: the palm in the source head's own ellipsoid coordinates -> the same place on the
            # character's head (a point on a human face lands on the same spot of its face whatever its head size);
            # the radial gap of a hovering mocap palm is snapped to touching
            qh = Rhc.T @ (pq - phc) - _HEAD_C_SRC
            e = qh / _HEAD_R_SRC
            rho = float(np.linalg.norm(e))
            wf = 1.0 - _ss(cc["head_touch"], cc["head_far"], rho)
            head = None
            if wf > 0.0:
                rt_ = 1.0 + max(rho - cc["head_touch"], 0.0)
                # + the landmark warp: near a face landmark the palm keeps its place relative to THAT landmark on the
                # character's face (its eyes / mouth / chin sit where its shader draws them, not where a scaled human
                # head would put them); soft-min over the landmarks, so it never pops
                ql = qh + _HEAD_C_SRC
                dl = np.linalg.norm(self.face_src - ql, axis=1)
                dmin = float(dl.min())
                wn = np.exp(-(dl - dmin) / cc["face_tau"]); wn /= wn.sum()
                head = (e / max(rho, 1e-6) * rt_) * self.hr_t + wn @ self.face_warp
                # close to a landmark: ANCHORED on it — its offset kept at the arm's scale (tangent) and snapped to
                # touching (normal), so a paw at the chin stays at the chin, not at 8x the human offset on a big head
                wa = 1.0 - _ss(cc["near"], cc["anchor_far"], dmin)
                if wa > 0.0:
                    off = ql[None] - self.face_src                                   # (n,3) head frame, metres
                    on = np.sum(off * self.face_nrm_s, 1)
                    tan = off - on[:, None] * self.face_nrm_s
                    anc = self.face_t + tan * (cc["face_tangent_scale"] * self.k_arm) \
                        + self.face_nrm_t * (np.maximum(on - cc["gap_face"], 0.0) * self.k_arm)[:, None]
                    head = head + (wn @ anc - head) * wa
            # body contact: soft-min over the chest / belly / hip landmarks near the palm, offset kept (arm ratio)
            db = np.linalg.norm(Lb - pq, axis=1)
            dm = float(db.min())
            wb = (1.0 - _ss(cc["near"], cc["far"], dm)) * cc["body_weight"]
            ent = None
            if wb > 0.0:
                sel = np.nonzero(db < dm + 3.0 * cc["tau"])[0]
                wn = np.exp(-(db[sel] - dm) / cc["tau"]); wn /= wn.sum()
                ent = [("body", int(bi), (pq - Lb[bi]) * cc["body_tangent_scale"] * self.k_arm, 0.0, float(wm))
                       for bi, wm in zip(sel, wn)]
            wcon = max(wf, wb)
            # palm roll about the forearm, shrug, fingers (the semantic retarget's formulas)
            el = self._chest(G, P, P[_K["elbow_" + cs]])
            fdir = wq - el; fdir /= max(np.linalg.norm(fdir), 1e-9)
            Rw = Gc.T @ G[_K["wrist_" + cs]]
            n = Rw @ np.array([0.0, -1.0, 0.0])
            mid = np.array([-s, 0.0, 0.0])
            n0 = mid - fdir * (fdir @ mid); nn = n - fdir * (n @ fdir)
            cr = (n0[1] * nn[2] - n0[2] * nn[1], n0[2] * nn[0] - n0[0] * nn[2], n0[0] * nn[1] - n0[1] * nn[0])
            ang = math.atan2(cr[0] * fdir[0] + cr[1] * fdir[1] + cr[2] * fdir[2], float(n0 @ nn))
            s_scr = 1.0 if rs == "r" else -1.0
            turn = min(max(c["turn_gain"] * ang / (1.45 * s_scr), -1.0), 1.0)
            shq = self._chest(G, P, P[_K["shoulder_" + cs]]) - sh_off[cs]
            shrug = min(max((float(shq[1]) - c["shrug0"]) / c["shrug_m"], 0.0), 1.0)
            S["arm"][rs] = {"free": free, "contact": ent, "wb": wb, "bmin": (dm, int(db.argmin())), "head": head, "wf": wf, "w": wcon, "turn": turn, "shrug": shrug, "src_palm": pq}
            sl = 45 if cs == "l" else 90
            sg = -1.0 if cs == "l" else 1.0
            curl = sg * m[_CURL_IDX + sl].sum(-1)
            fg = c["fingers"]
            others = float(curl[1:4].mean()); avg4 = float(curl[0:4].mean())
            c01 = lambda v: min(max(v, 0.0), 1.0)  # noqa: E731
            S["fingers"][rs] = {
                f"hand_{rs}_open": c01(float(np.interp(avg4, fg["open_xs"], fg["open_ys"]))),
                f"point_{rs}": c01((others - float(curl[0]) - fg["point0"]) / fg["point_rng"]) * c01((others - 1.6) / 0.6),
                f"thumb_{rs}": c01((avg4 - fg["thumb_fist0"]) / 0.6) * c01((fg["thumb_straight0"] - float(curl[4])) / 0.4)}
        # the two hands near each other (clap, clasp, crossed arms): keep their offset, centred where both free targets meet
        dh = float(np.linalg.norm(wr["l"][1] - wr["r"][1]))
        S["hands"] = {"w": 1.0 - _ss(cc["hands_near"], cc["hands_far"], dh),
                      "half": 0.5 * (wr["l"][0] - wr["r"][0]) * self.k_arm}
        self.last = S
        return S

    def _free(self, q, cs, s):
        """chest-frame wrist (metres) -> free-space wrist target (upper-body space), by the character's own landmarks."""
        rs_ = _REST_SRC[cs]
        rt = self.rest_t * np.array([s, 1.0, 1.0])
        xo_s, xo_r, xo_t = s * q[0], s * rs_[0], self.rest_t[0]
        xo = xo_t + self.k_arm * (xo_s - xo_r) if xo_s >= xo_r else xo_s * (xo_t / max(xo_r, 1e-3))
        ys, yt = self.lad_s, self.lad_t
        y = q[1]
        if y <= ys[0]:
            yo = yt[0] + self.k_arm * (y - ys[0])
        elif y >= ys[-1]:
            yo = yt[-1] + self.k_arm * (y - ys[-1])
        else:
            yo = float(np.interp(y, ys, yt))
        zo = rt[2] + self.k_arm * (q[2] - rs_[2])
        return np.array([s * xo, yo, zo])

    # ------------------------------------------------------------------ target side (per dispatched frame)
    def head_frame(self, P):
        """the character's head centre + rotation in upper-body space from the FINAL dials (as its shader does)."""
        ix = self.ix
        F = _rot(float(P[ix["head_yaw"]]), float(P[ix["head_pitch"]]), -float(P[ix["head_roll"]]))
        hc = self.neck_t + F @ (self.hc0_t - self.neck_t) + self.cfg["head"]["move"] * np.array(
            [float(P[ix["head_x"]]), float(P[ix["head_y"]]), float(P[ix["head_z"]])])
        return hc, F

    def targets(self, S, P):
        """-> {rig side: wrist target (upper-body space)} with contact + two-hand offsets applied; P = final dials."""
        hc, F = self.head_frame(P)
        cc = self.cfg["contact"]
        pu = np.array([0.0, self.cfg["arm"]["palm_up"], 0.0])
        out = {}
        for _, rs, s in _SIDES:
            A = S["arm"][rs]
            T = A["free"].copy()
            if A["w"] > 0.0:
                C = np.zeros(3); ws = 0.0
                if A["head"] is not None and A["wf"] > 0.0:
                    palm = hc + F @ A["head"]
                    C += A["wf"] * (palm - pu); ws += A["wf"]
                if A["contact"] and A["wb"] > 0.0:
                    Cb = np.zeros(3)
                    for kind, i, tan, gap, wm in A["contact"]:
                        Cb += wm * (self.body_t[i] + tan)
                    C += A["wb"] * Cb; ws += A["wb"]
                if ws > 0.0:
                    T = T + (C / ws - T) * A["w"]
            out[rs] = T
        # the two-hand offset yields to a body / face contact (covering the eyes: each paw on its own eye, not pressed
        # together at the nose)
        hw = S["hands"]["w"] * (1.0 - max(S["arm"]["l"]["w"], S["arm"]["r"]["w"]))
        if hw > 0.0:
            mid = 0.5 * (out["r"] + out["l"])
            h = S["hands"]["half"]
            out["r"] = out["r"] + (mid + h - out["r"]) * hw
            out["l"] = out["l"] + (mid - h - out["l"]) * hw
        return out

    def hand_dials(self, T, rs):
        """upper-body wrist target -> the contract hand dials (inverse of the shader's handTarget map)."""
        a = self.cfg["arm"]
        s = 1.0 if rs == "r" else -1.0
        L = self.L_t
        dx = s * (T[0] - s * self.rest_t[0])
        hx = dx / (a["gain_out"] * L) if dx > 0 else dx / (a["gain_in"] * L)
        hy = (T[1] - self.rest_t[1]) / (a["gain_y"] * L)
        hz = (T[2] - self.rest_t[2]) / (a["gain_z"] * L)
        c = lambda v: min(max(float(v), RANGE_HAND[0]), RANGE_HAND[1])  # noqa: E731
        return c(hx), c(hy), c(hz)

    def blend(self, P, S, w):
        """P (NPARAMS float32, the dials the frame would render) <- the retarget, by group weights w (canon anatomical
        names, as the motion layer gives them).  head / torso ADD; arms / fingers replace by weight."""
        ix = self.ix
        wt, wh = float(w.get("torso", 0.0)), float(w.get("head", 0.0))
        if wt > 0.0:
            for k, v in S["torso"].items():
                P[ix[k]] = min(max(P[ix[k]] + wt * v, -1.0), 1.0)
        if wh > 0.0:
            for k, v in S["head"].items():
                lim = 0.8 if k == "head_yaw" else 0.6
                P[ix[k]] = min(max(P[ix[k]] + wh * v, -lim), lim)
        if max(float(w.get("arm_l", 0.0)), float(w.get("arm_r", 0.0))) > 0.0:
            T = self.targets(S, P)
            for cs, rs, _ in _SIDES:
                wa = float(w.get("arm_" + cs, 0.0))
                if wa > 0.0:
                    hx, hy, hz = self.hand_dials(T[rs], rs)
                    A = S["arm"][rs]
                    for k, v in ((f"hand_{rs}_x", hx), (f"hand_{rs}_y", hy), (f"hand_{rs}_z", hz),
                                 (f"hand_{rs}_turn", A["turn"]), (f"shoulder_{rs}", A["shrug"])):
                        P[ix[k]] += (v - P[ix[k]]) * wa
        for cs, rs, _ in _SIDES:
            wf = float(w.get("fingers_" + cs, 0.0))
            if wf > 0.0:
                for k, v in S["fingers"][rs].items():
                    P[ix[k]] += (v - P[ix[k]]) * wf
        return P
