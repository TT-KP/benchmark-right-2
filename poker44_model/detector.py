"""Poker44 detector -- variant B (histblend-b1). Rank-fused ensemble whose discrimination
anchor is a HistGradientBoosting + ExtraTrees + LightGBM stack, blended with a monotone
LightGBM bag and a PCA->MLP bag by a TAIL-EMPHASIS fusion (convex-power rank reweight)
over sanitization-invariant behavioural features, then a strictly-monotone FPR-capped
reward-fit decision layer. Inference does NOT sanitize (train==serve)."""
from __future__ import annotations

import os
import numpy as np
import joblib

from poker44_model.features import chunk_features, FEATURE_NAMES

try:
    import torch  # noqa: F401
    torch.set_num_threads(1)
except Exception:
    pass

_MODEL = None


def _pin_single_thread(est):
    for attr in ("n_jobs", "nthread", "thread_count"):
        try:
            est.set_params(**{attr: 1})
        except Exception:
            pass
    for holder in ("estimators_", "estimators"):
        try:
            for sub in getattr(est, holder):
                _pin_single_thread(sub[1] if isinstance(sub, tuple) else sub)
        except Exception:
            pass
    for attr in ("final_estimator_", "final_estimator"):
        try:
            _pin_single_thread(getattr(est, attr))
        except Exception:
            pass
    try:
        for _, step in est.steps:
            _pin_single_thread(step)
    except Exception:
        pass


def _model():
    global _MODEL
    if _MODEL is None:
        b = joblib.load(os.path.join(os.path.dirname(__file__), "model.joblib"))
        for key in ("stack", "mono", "mlp"):
            try:
                _pin_single_thread(b[key])
            except Exception:
                pass
        _MODEL = b
    return _MODEL


def _rank01(s):
    s = np.asarray(s, dtype=float)
    if s.size <= 1:
        return np.zeros_like(s)
    return np.argsort(np.argsort(s, kind="stable"), kind="stable").astype(float) / (s.size - 1)


def _rows(chunks):
    rows = []
    for c in chunks:
        feats = chunk_features(c)
        rows.append([feats.get(k, 0.0) for k in FEATURE_NAMES])
    return np.array(rows, dtype=float)


def _member_probs(model, X):
    return (model["stack"].predict_proba(X)[:, 1],
            model["mono"].predict_proba(X)[:, 1],
            model["mlp"].predict_proba(X)[:, 1])


_TAIL_POWER = 1.15  # convex reweight emphasising the high-risk tail before fusion


def _fused_rank(model, chunks):
    """Tail-emphasis fusion: convex-power each member's within-batch rank, then weighted-mean."""
    X = _rows(chunks)
    p1, p2, p3 = _member_probs(model, X)
    w1, w2, w3 = model["weights"]
    r1 = np.power(_rank01(p1), _TAIL_POWER)
    r2 = np.power(_rank01(p2), _TAIL_POWER)
    r3 = np.power(_rank01(p3), _TAIL_POWER)
    fused = (w1 * r1 + w2 * r2 + w3 * r3) / (w1 + w2 + w3)
    return fused


def _logit(p, eps):
    p = np.clip(np.asarray(p, dtype=float), eps, 1.0 - eps)
    return np.log(p / (1.0 - p))


_T_HI = 0.00040000000000000002
_T_LO = -0.00040000000000000002


def _decision(model, v):
    """Reward-fit, FPR-capped per-batch decision layer on the tie-free fused ordering.
    Strictly monotone map (fused -> served), so served order == model order and the
    AP / recall@FPR blocks are set purely by the fused ordering. k = ceil(FLOOR*n)
    chunks cross 0.5 (FLOOR lifts the top-k as a block, CAP pins the rest below 0.5)."""
    eps = float(model["EPS"])
    q = float(model["Q"])
    margin = float(model["MARGIN"])
    temp = float(model.get("TEMP", 1.0))
    floor = float(model["FLOOR"])
    cap = bool(model.get("CAP", False))
    tref = float(model["train_ref_logit"]) - margin
    z = _logit(v, eps)
    if z.size == 0:
        return []
    anchor = np.quantile(z, q)
    t = (z - anchor + tref) / temp
    order = np.argsort(-z, kind="mergesort")
    k = max(1, int(np.ceil(floor * len(t))))
    top, rest = order[:k], order[k:]
    d = _T_HI - t[top].min()
    if d > 0.0:
        t[top] = t[top] + d
    if cap and rest.size:
        d = t[rest].max() - _T_LO
        if d > 0.0:
            t[rest] = t[rest] - d
    scores = 1.0 / (1.0 + np.exp(-t))
    return [round(float(s), 9) for s in scores]


def score_batch(chunks):
    """One bot-risk score in [0,1] per chunk (rank-fused, reward-fit floating output)."""
    chunks = chunks or []
    if not chunks:
        return []
    try:
        m = _model()
        return _decision(m, _fused_rank(m, chunks))
    except Exception:
        return [0.5] * len(chunks)


def score_chunk(chunk):
    """Single-chunk fallback; score_batch is the real entry (needs batch context)."""
    try:
        if not chunk:
            return 0.5
        m = _model()
        X = _rows([chunk])
        p1, p2, p3 = _member_probs(m, X)
        w = m["weights"]
        s = (w[0] * p1 + w[1] * p2 + w[2] * p3) / float(sum(w))
        return round(float(s[0]), 6)
    except Exception:
        return 0.5
