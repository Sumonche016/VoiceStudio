"""Voice-clone references end at a pause, never mid-sound.

A reference cut mid-syllable made zero-shot TTS finish that sound first, so
every dubbed line opened with a short blip and a gap (measured on a real job:
all 14 lines, blip at 0.10 s, then up to 0.5 s of silence).
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

from services.reference_edges import REF_TAIL_SILENCE_S, reference_clip, with_tail_silence
from services.speaker_clone import extract_segment_refs

SR = 16000


def _voice(total_s: float, spans: list[tuple[float, float]]) -> np.ndarray:
    """Silence with a 220 Hz 'voice' over each span."""
    t = np.arange(int(total_s * SR)) / SR
    audio = np.zeros_like(t, dtype=np.float32)
    for a, b in spans:
        mask = (t >= a) & (t < b)
        audio[mask] = 0.3 * np.sin(2 * np.pi * 220 * t[mask])
    return audio.astype(np.float32)


def _loud(clip: np.ndarray, at: slice) -> bool:
    return float(np.sqrt(np.mean(clip[at] ** 2))) > 0.05


def test_a_cue_ending_mid_syllable_extends_to_where_the_voice_stops():
    # Voice 1.0–4.25 s; the cue ends at 4.0 s, while the syllable still sounds.
    audio = _voice(6.0, [(1.0, 4.25)])
    clip, trimmed = reference_clip(audio, SR, 1.0, 4.0, floor=0.0, ceiling=6.0)
    assert not trimmed
    assert clip.size / SR >= 3.25  # the decay is kept, not cut
    # The clip itself ends after the voice stopped: its last 30 ms are silent.
    assert not _loud(clip, slice(-int(0.03 * SR), None))


def test_a_speaker_running_on_into_the_next_cue_is_cut_back_to_a_pause():
    # Words 1.0–2.6 s and 2.8–5.0 s; the cue ends at 4.0 s and the next cue
    # starts at 4.0 s, so the edge cannot extend: it returns to the pause.
    audio = _voice(6.0, [(1.0, 2.6), (2.8, 5.0)])
    clip, trimmed = reference_clip(audio, SR, 1.0, 4.0, floor=0.0, ceiling=4.0)
    assert trimmed  # speech was removed: the cue text no longer matches
    assert 1.5 <= clip.size / SR <= 1.75
    assert not _loud(clip, slice(-int(0.03 * SR), None))


def test_a_cue_already_cut_in_silence_is_left_as_it_is():
    audio = _voice(6.0, [(1.2, 3.8)])
    clip, trimmed = reference_clip(audio, SR, 1.0, 4.0, floor=0.0, ceiling=6.0)
    assert not trimmed
    assert abs(clip.size / SR - 3.0) < 0.02


def test_edges_are_faded_and_a_silence_follows():
    audio = _voice(4.0, [(0.0, 4.0)])
    clip, _ = reference_clip(audio, SR, 0.0, 4.0)
    assert abs(clip[0]) < 1e-3 and abs(clip[-1]) < 1e-3
    padded = with_tail_silence(clip, SR)
    tail = padded[-int(REF_TAIL_SILENCE_S * SR):]
    assert padded.size == clip.size + int(REF_TAIL_SILENCE_S * SR)
    assert not tail.any()


def test_segment_references_end_in_silence(tmp_path):
    vocals = tmp_path / "vocals.wav"
    sf.write(vocals, _voice(8.0, [(1.0, 5.3)]), SR)
    segments = [{"start": 1.0, "end": 5.0, "text": "Bonjour à tous", "speaker_id": "Speaker 1"}]
    refs = extract_segment_refs(str(vocals), segments, str(tmp_path / "refs"), seg_ids=["a"])
    ref, sr = sf.read(refs["a"]["ref_audio"])
    assert not np.abs(ref[-int(REF_TAIL_SILENCE_S * sr):]).any()
    # Ends where the voice stopped (5.3 s), so the cue's text still matches.
    assert refs["a"]["ref_text"] == "Bonjour à tous"
    assert ref.size / sr >= 4.3
