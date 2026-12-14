"""Clean edges for voice-clone reference clips cut from source dialogue.

A reference cut at a transcript cue's timestamps routinely stops in the middle
of a sound: cues end before the speaker's last syllable decays. Zero-shot TTS
continues from the end of its reference, so a clip that stops mid-sound makes
the engine first finish that sound and then pause before the requested text —
every dubbed line began with a short blip and a gap. Each clip therefore ends
at an audible pause: its edges are extended to where the voice really stops
(the same envelope rules the dialogue splice uses), cut back to the last pause
when the speaker runs straight on into the next cue, faded, and followed by a
short silence.
"""
from __future__ import annotations

import numpy as np

from services.dub_background import (
    EDGE_FLOOR_DB,
    EDGE_FRAME_S,
    EDGE_GAP_S,
    EDGE_MAX_S,
    EDGE_PAD_S,
    EDGE_REL_DB,
)

#: Silence appended after every reference, so the engine's continuation of the
#: prompt is silence rather than a sound to finish.
REF_TAIL_SILENCE_S = 0.2
#: Fade applied to both edges of a clip (removes the click of a hard cut).
REF_FADE_S = 0.01
#: A cut-back never shortens the clip below this share of its cue.
_MIN_KEEP = 0.5


def _levels(audio: np.ndarray, frame: int) -> np.ndarray:
    usable = len(audio) - len(audio) % frame
    if usable <= 0:
        return np.zeros(0)
    power = (audio[:usable].reshape(-1, frame).astype(np.float64) ** 2).mean(axis=1)
    return 10 * np.log10(power + 1e-12)


def reference_clip(
    audio: np.ndarray,
    sr: int,
    start: float,
    end: float,
    *,
    floor: float | None = None,
    ceiling: float | None = None,
) -> tuple[np.ndarray, bool]:
    """The ``[start, end]`` slice of mono ``audio`` with clean edges.

    ``floor``/``ceiling`` bound how far the edges may move (the neighbouring
    cues); edges never move more than ``EDGE_MAX_S``. Returns the faded clip
    (without the tail silence; see :func:`with_tail_silence`) and whether speech
    was cut away, in which case the cue's transcript no longer matches the clip.
    """
    total = len(audio) / sr
    lo = max(0.0, start - EDGE_MAX_S, floor if floor is not None else 0.0)
    hi = min(total, end + EDGE_MAX_S, ceiling if ceiling is not None else total)
    frame = max(1, int(round(sr * EDGE_FRAME_S)))
    gap = int(round(EDGE_GAP_S / EDGE_FRAME_S))
    pad = int(round(EDGE_PAD_S / EDGE_FRAME_S))
    # The levels reach a little past each bound, read-only: whether the voice
    # carries on across a bound decides if an edge is still mid-sound.
    look = (gap + 1) * EDGE_FRAME_S
    view_lo = max(0.0, lo - look)
    base = int(round(view_lo * sr))
    env = _levels(audio[base:int(round(min(total, hi + look) * sr))], frame)
    first = int(round((lo - view_lo) / EDGE_FRAME_S))
    limit = min(len(env), int(round((hi - view_lo) / EDGE_FRAME_S)))
    a = max(first, int(round((start - view_lo) / EDGE_FRAME_S)))
    b = min(limit, int(round((end - view_lo) / EDGE_FRAME_S)))
    if len(env) == 0 or b - a < 2:
        return _faded(audio[max(0, int(start * sr)):int(end * sr)], sr), False
    threshold = max(float(np.percentile(env[a:b], 95)) + EDGE_REL_DB, EDGE_FLOOR_DB)
    voiced = env >= threshold

    # Extend outward while the voice is still audible (a decaying syllable).
    new_a, quiet, k = a, 0, a - 1
    while k >= first and quiet <= gap:
        if voiced[k]:
            new_a, quiet = k, 0
        else:
            quiet += 1
        k -= 1
    new_b, quiet, k = b, 0, b
    while k < limit and quiet <= gap:
        if voiced[k]:
            new_b, quiet = k + 1, 0
        else:
            quiet += 1
        k += 1
    if new_a < a:
        new_a = max(first, new_a - pad)
    if new_b > b:
        new_b = min(limit, new_b + pad)
    # An extension that never reached the voice's end only adds words the cue's
    # text lacks: keep the cue edge and let the cut-back below handle it.
    if new_b > b and voiced[new_b - 1] and voiced[new_b:new_b + gap + 1].any():
        new_b = b
    if new_a < a and voiced[new_a] and voiced[max(0, new_a - gap - 1):new_a].any():
        new_a = a

    # Still mid-sound at an edge (the speaker runs on into the next cue): cut
    # back to the nearest pause inside the clip instead.
    trimmed = False
    keep = max(2, int((b - a) * _MIN_KEEP))
    if voiced[new_b - 1] and voiced[new_b:new_b + gap + 1].any():
        pauses = _pauses(voiced, new_a + keep, new_b, gap)
        if pauses:
            s, e = pauses[-1]
            new_b, trimmed = s + min(pad, (e - s) // 2), True
    if voiced[new_a] and voiced[max(0, new_a - gap - 1):new_a].any():
        pauses = _pauses(voiced, new_a, new_b - keep, gap)
        if pauses:
            s, e = pauses[0]
            new_a, trimmed = e - min(pad, (e - s) // 2), True

    clip = audio[base + new_a * frame:base + new_b * frame]
    return _faded(clip, sr), trimmed


def _pauses(voiced: np.ndarray, lo: int, hi: int, gap: int) -> list[tuple[int, int]]:
    """Runs ``[s, e)`` of more than ``gap`` unvoiced frames inside ``[lo, hi)``."""
    out: list[tuple[int, int]] = []
    s = None
    for k in range(max(0, lo), max(lo, hi)):
        if not voiced[k]:
            s = k if s is None else s
        else:
            if s is not None and k - s > gap:
                out.append((s, k))
            s = None
    if s is not None and max(lo, hi) - s > gap:
        out.append((s, max(lo, hi)))
    return out


def _faded(clip: np.ndarray, sr: int) -> np.ndarray:
    out = np.asarray(clip, dtype=np.float32).copy()
    n = min(len(out) // 2, int(round(sr * REF_FADE_S)))
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[:n] *= ramp
        out[-n:] *= ramp[::-1]
    return out


def with_tail_silence(clip: np.ndarray, sr: int) -> np.ndarray:
    """``clip`` followed by ``REF_TAIL_SILENCE_S`` of silence."""
    return np.concatenate(
        [np.asarray(clip, dtype=np.float32), np.zeros(int(round(sr * REF_TAIL_SILENCE_S)), np.float32)]
    )
