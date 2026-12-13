"""Regression: separation must not erase audience reactions between dialogue."""
import asyncio
import numpy as np
import pytest
import soundfile as sf

from services.dub_background import dialogue_intervals, splice_background, surgical_background


def test_original_stereo_samples_survive_outside_dialogue(tmp_path):
    sr = 48000
    rng = np.random.default_rng(42)
    original = rng.uniform(-.4, .4, (sr*3, 2)).astype('float32')
    bed = np.full_like(original, .02)
    src, bg, out = [str(tmp_path/p) for p in ('src.wav', 'bg.wav', 'out.wav')]
    sf.write(src, original, sr, subtype='FLOAT')
    sf.write(bg, bed, sr, subtype='FLOAT')
    splice_background(src, bg, out, [(1, 2)])
    mixed, _ = sf.read(out, dtype='float32')
    np.testing.assert_array_equal(mixed[:sr], original[:sr])
    np.testing.assert_array_equal(mixed[2*sr:], original[2*sr:])
    np.testing.assert_array_equal(mixed[sr+480:2*sr-480], bed[sr+480:2*sr-480])
    assert np.isfinite(mixed).all()


def test_overlap_is_one_replacement_region():
    assert dialogue_intervals([{'start':2,'end':3},{'start':1,'end':2.5}]) == [(1,3)]


@pytest.mark.parametrize('end', [0, float('nan'), float('inf')])
def test_timing_with_no_usable_interval_is_rejected(end):
    with pytest.raises(ValueError):
        dialogue_intervals([{'start':0,'end':end}])


def test_degenerate_cues_are_skipped_not_fatal():
    """#2616: one zero-length/odd cue among hundreds must not fail the export."""
    rows = [
        {'start': 1, 'end': 2},
        {'start': 3, 'end': 3},                 # zero length (SRT rounding)
        {'start': 5, 'end': 4},                 # reversed by a timeline edit
        {'start': float('nan'), 'end': 6},
        {'start': None, 'end': 7},
        {'start': -.5, 'end': .5},              # clamped to the media start
    ]
    assert dialogue_intervals(rows) == [(0, .5), (1, 2)]


def test_short_chunks_skip_atempo_but_keep_their_length():
    from services.dub_background import MIN_ATEMPO_S, retime_chunk_filter

    tiny = retime_chunk_filter(0, 10, 10.016, 1.5, 10)
    assert 'atempo' not in tiny and 'atrim=duration=0.024000000' in tiny
    assert 'atempo' not in retime_chunk_filter(0, 10, 12, 1.0, 10)
    assert 'atempo' in retime_chunk_filter(0, 10, 10 + MIN_ATEMPO_S, 1.5, 10)


def test_incomplete_background_is_not_silently_padded(tmp_path):
    src, bg, out = [str(tmp_path/p) for p in ('src.wav', 'bg.wav', 'out.wav')]
    sf.write(src, np.ones((48000,2))*.1, 48000)
    sf.write(bg, np.ones((100,2))*.02, 48000)
    with pytest.raises(ValueError, match='incomplete'):
        splice_background(src, bg, out, [(0,1)])


def test_real_ffmpeg_retime_and_cache_invalidation(tmp_path):
    sr = 48000
    src, bg = [str(tmp_path/p) for p in ('src.wav', 'bg.wav')]
    wave = np.ones((sr*3,2), dtype='float32')*.1
    sf.write(src, wave, sr, subtype='FLOAT')
    sf.write(bg, wave*.2, sr, subtype='FLOAT')
    async def run():
        segments=[{'start':1,'end':2}]
        plain=await surgical_background(src,bg,str(tmp_path),segments,[],3)
        assert await surgical_background(src,bg,str(tmp_path),segments,[],3) == plain
        changed=await surgical_background(src,bg,str(tmp_path),[{'start':.5,'end':2}],[],3)
        assert changed != plain
        retimed=await surgical_background(src,bg,str(tmp_path),segments,[{'orig_start':1,'orig_end':2,'stretch_ratio':2}],3)
        assert sf.info(retimed).duration == pytest.approx(4, abs=.01)
        values,_=sf.read(retimed)
        assert values[int(3.5*sr),0] == pytest.approx(.1,abs=.001)
    asyncio.run(run())


def test_missing_separation_falls_back_to_speech_only_export(monkeypatch):
    """#4346: a finished dub without a bed still exports (speech only)."""
    import api.routers.dub_export as de
    monkeypatch.setattr(de, '_optional_dub_artifact', lambda *_: None)
    assert asyncio.run(de._preserved_background({}, 'job', 'bn')) is None


def test_srt_cues_a_frame_apart_retime_with_real_ffmpeg(tmp_path):
    """#2616: subtitle cues separated by ~16 ms leave sub-window 1.0x gap chunks;
    atempo on those failed the whole ffmpeg batch ("Invalid data found when
    processing input"), so every Stretch Video export with the original
    background answered HTTP 409."""
    sr = 48000
    src, bg = [str(tmp_path/p) for p in ('src.wav', 'bg.wav')]
    wave = np.ones((sr*4, 2), dtype='float32')*.1
    sf.write(src, wave, sr, subtype='FLOAT')
    sf.write(bg, wave*.2, sr, subtype='FLOAT')
    segments = [{'start': .5, 'end': 1.5}, {'start': 1.516, 'end': 2.5}]
    plan = [
        {'orig_start': .5, 'orig_end': 1.5, 'stretch_ratio': 1.2},
        {'orig_start': 1.516, 'orig_end': 2.5, 'stretch_ratio': .9},
    ]
    out = asyncio.run(surgical_background(src, bg, str(tmp_path), segments, plan, 4))
    expected = .5 + 1.2 + .016 + .984*.9 + 1.5
    assert sf.info(out).duration == pytest.approx(expected, abs=.01)


def test_zero_length_plan_entry_does_not_block_the_export(tmp_path):
    """A zero-length cue gets ratio 0 in a Stretch Video plan; it renders
    nothing, so its ratio must not reject the whole background (#2616)."""
    sr = 48000
    src, bg = [str(tmp_path/p) for p in ('src.wav', 'bg.wav')]
    wave = np.ones((sr*3, 2), dtype='float32')*.1
    sf.write(src, wave, sr, subtype='FLOAT')
    sf.write(bg, wave*.2, sr, subtype='FLOAT')
    segments = [{'start': .5, 'end': 1.5}, {'start': 2, 'end': 2}]
    plan = [
        {'orig_start': .5, 'orig_end': 1.5, 'stretch_ratio': 1.5},
        {'orig_start': 2, 'orig_end': 2, 'stretch_ratio': 0.0},
    ]
    out = asyncio.run(surgical_background(src, bg, str(tmp_path), segments, plan, 3))
    assert sf.info(out).duration == pytest.approx(3.5, abs=.01)


def _voice(sr, total_s, spans, level=.3):
    """Mono-in-stereo 220 Hz 'voice' sounding in each (start, end) span."""
    t = np.arange(int(sr * total_s)) / sr
    on = np.zeros_like(t)
    for a, b in spans:
        on[(t >= a) & (t < b)] = 1
    wave = (level * np.sin(2 * np.pi * 220 * t) * on).astype('float32')
    return np.stack([wave, wave], axis=1)


def test_original_voice_around_a_cue_never_plays_beside_the_dub(tmp_path):
    """The original speaker starts 150 ms before the cue and ends 120 ms after
    it. Outside dialogue the export keeps the ORIGINAL audio, so cue-timed edges
    played the source-language syllables right before and after every dubbed
    line. With the separated vocals the edges follow the voice instead."""
    sr = 48000
    voice = _voice(sr, 3, [(.85, 2.12)])
    src, bg, voc = [str(tmp_path / p) for p in ('src.wav', 'bg.wav', 'voc.wav')]
    sf.write(src, voice, sr, subtype='FLOAT')
    sf.write(bg, np.zeros_like(voice), sr, subtype='FLOAT')
    sf.write(voc, voice, sr, subtype='FLOAT')
    segments = [{'start': 1.0, 'end': 2.0}]

    def peak(path, a, b):
        x, rate = sf.read(path, dtype='float32')
        return float(np.abs(x[int(a * rate):int(b * rate)]).max())

    async def run():
        cue_timed = await surgical_background(src, bg, str(tmp_path), segments, [], 3)
        follows_voice = await surgical_background(src, bg, str(tmp_path), segments, [], 3, vocals=voc)
        return cue_timed, follows_voice

    cue_timed, follows_voice = asyncio.run(run())
    assert cue_timed != follows_voice  # distinct cache entries
    # Old behaviour (no vocals): the source voice leaks on both sides.
    assert peak(cue_timed, .86, .99) > .2 and peak(cue_timed, 2.01, 2.11) > .2
    # Fixed: only the (silent) separated bed plays there.
    assert peak(follows_voice, .86, .99) < 1e-3
    assert peak(follows_voice, 2.01, 2.11) < 1e-3
    # Audio away from dialogue is still the untouched original.
    assert peak(follows_voice, 2.5, 2.9) == 0.0


def test_speech_edges_stop_at_quiet_bounds_and_neighbours(tmp_path):
    from services.dub_background import EDGE_MAX_S, speech_edges

    sr = 16000
    # Voice runs 1 s before the first cue, bridges the two cues, and the
    # second cue's tail is silent.
    voc = str(tmp_path / 'voc.wav')
    sf.write(voc, _voice(sr, 6, [(1.0, 3.3)])[:, 0], sr, subtype='FLOAT')
    edges = speech_edges([(2.0, 3.0), (3.2, 4.0)], voc)
    first, second = edges
    assert first[0] == pytest.approx(2.0 - EDGE_MAX_S, abs=.011)   # capped
    assert first[1] <= 3.2                                         # never into the next cue
    assert second[0] >= first[1]                                   # disjoint
    assert second[1] == pytest.approx(4.0)                         # silence: unchanged


def test_speech_edges_leave_cues_alone_without_nearby_voice(tmp_path):
    from services.dub_background import speech_edges

    sr = 16000
    voc = str(tmp_path / 'voc.wav')
    sf.write(voc, _voice(sr, 4, [(1.0, 2.0)])[:, 0], sr, subtype='FLOAT')
    assert speech_edges([(1.0, 2.0)], voc) == [(1.0, 2.0)]


def test_extended_edges_duck_the_separation_residue(tmp_path):
    """In an extended edge no dubbed speech masks the bed, so the separator's
    residue of the original consonants is lowered there, and only there."""
    from services.dub_background import EDGE_DUCK_DB

    sr = 48000
    source = np.full((sr * 3, 2), .5, dtype='float32')
    bed = np.full_like(source, .1)
    src, bg, out = [str(tmp_path / p) for p in ('src.wav', 'bg.wav', 'out.wav')]
    sf.write(src, source, sr, subtype='FLOAT')
    sf.write(bg, bed, sr, subtype='FLOAT')
    splice_background(src, bg, out, [(.8, 2.0)], ducked=[(.8, 1.0)])
    mixed, _ = sf.read(out, dtype='float32')
    assert mixed[int(.9 * sr), 0] == pytest.approx(.1 * 10 ** (EDGE_DUCK_DB / 20), rel=1e-4)
    assert mixed[int(1.5 * sr), 0] == pytest.approx(.1)
    assert mixed[int(.5 * sr), 0] == pytest.approx(.5)


def test_splice_does_not_copy_future_dialogue_intervals(tmp_path):
    class IndexedIntervals(list):
        def __getitem__(self, index):
            assert not isinstance(index, slice)
            return super().__getitem__(index)

    sr = 48000
    source = np.full(sr * 3, 0.25, dtype="float32")
    bed = np.zeros_like(source)
    src, bg, out = [str(tmp_path / filename) for filename in ("src.wav", "bg.wav", "out.wav")]
    sf.write(src, source, sr, subtype="FLOAT")
    sf.write(bg, bed, sr, subtype="FLOAT")
    intervals = IndexedIntervals([(1, 2), (2.5, 2.75)])
    splice_background(src, bg, out, intervals)
    mixed, _ = sf.read(out, dtype="float32")
    np.testing.assert_array_equal(mixed[:sr], source[:sr])
    assert mixed[int(1.5 * sr)] == 0.0
    assert mixed[int(2.6 * sr)] == 0.0
