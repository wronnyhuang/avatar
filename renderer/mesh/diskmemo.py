"""an on-disk memo for the mesh engine's deterministic CPU precomputes (Juno's start / switch spent ~8 s
of its ~17 s on them every time: the probe prefilter 4.8 s, the cloth relief tiles 3.3 s).

memo(name, parts, fn) -> fn()'s dict of numpy arrays / floats, cached as $TA_OUT/_memo/<name>_<key>.npz; key = sha1 of
`parts` + the numpy / scipy versions + this file's caller's source (a code change is a miss, never a stale hit).  A
file that fails to load is recomputed and rewritten.  The values come back bit-identical to fn()'s (npz is lossless).
Off: AVATAR_MEMO=0.  Bounded: AVATAR_MEMO_MB (50), oldest files pruned after a write.
"""
import hashlib
import os
import time

import numpy as np

_SRC = {}


def _root():
    r = os.environ.get("TA_OUT")
    return os.path.join(r, "_memo") if r else None


def _src_hash(path):
    if path not in _SRC:
        try:
            with open(path, "rb") as f:
                _SRC[path] = hashlib.sha1(f.read()).hexdigest()
        except OSError:
            _SRC[path] = "?"
    return _SRC[path]


def memo(name, parts, fn, src_file=None):
    root = _root()
    if root is None or os.environ.get("AVATAR_MEMO", "1") == "0":
        return fn()
    import scipy
    h = hashlib.sha1(repr((parts, np.__version__, scipy.__version__,
                           _src_hash(src_file) if src_file else "")).encode()).hexdigest()[:20]
    path = os.path.join(root, f"{name}_{h}.npz")
    try:
        with np.load(path, allow_pickle=False) as z:
            out = {k: z[k] for k in z.files}
        try:
            os.utime(path)
        except OSError:
            pass
        return {k: (float(v) if v.shape == () else v) for k, v in out.items()}
    except (OSError, ValueError, KeyError):
        pass
    out = fn()
    try:
        os.makedirs(root, exist_ok=True)
        tmp = f"{path}.tmp{os.getpid()}.npz"
        np.savez(tmp, **{k: np.asarray(v) for k, v in out.items()})
        os.replace(tmp, path)
        _prune(root)
    except OSError:
        pass
    return out


def _prune(root):
    cap = float(os.environ.get("AVATAR_MEMO_MB", "50")) * 1024 * 1024
    ents = []
    for nm in os.listdir(root):
        p = os.path.join(root, nm)
        try:
            st = os.stat(p)
        except OSError:
            continue
        if ".tmp" in nm and time.time() - st.st_mtime > 600:
            os.unlink(p)
            continue
        ents.append((st.st_mtime, st.st_size, p))
    total = sum(e[1] for e in ents)
    for _, size, p in sorted(ents):
        if total <= cap:
            break
        try:
            os.unlink(p)
            total -= size
        except OSError:
            pass
