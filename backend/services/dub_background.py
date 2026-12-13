"""Dialogue-only replacement beds: original outside speech, separated bed inside."""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from services.ffmpeg_utils import find_ffmpeg, run_ffmpeg
from services.video_retime import expand_retime_chunks

RATE = 48000
FADE_S = .01
_locks: dict[str, asyncio.Lock] = {}

# Cue timing lags the voice: a transcript cue routinely starts 100-200 ms after
# the speaker's first consonant and ends before the last one decays. Outside a
# dialogue interval the export keeps the ORIGINAL audio, so those edges played
# the source-language voice right before and after every dubbed line. With the
# separated vocals available, each edge is extended to where that voice is
# actually audible, within these bounds.
EDGE_FRAME_S = .01
#: Never move a dialogue edge further than this from its cue.
EDGE_MAX_S = .5
#: Quiet frames tolerated inside an onset or decay before the edge stops.
EDGE_GAP_S = .03
#: A frame is voice when within this many dB of the dialogue's loud frames…
EDGE_REL_DB = -40.0
#: …and above this absolute level (separation residue sits below it).
EDGE_FLOOR_DB = -65.0
#: An edge that found voice moves this much further, past the faint breath or
#: release below the threshold and the splice crossfade.
EDGE_PAD_S = .05
#: The separated bed in an extended edge still carries the separator's residue
#: of the original consonants, now exposed while no dubbed speech plays, so the
#: bed is lowered there.
EDGE_DUCK_DB = -12.0


def _vocal_envelope(path: str) -> list[float]:
    """Frame levels (dBFS, EDGE_FRAME_S frames) of the separated vocals,
    streamed so a long recording never loads whole."""
    import numpy as np
    import soundfile as sf

    levels: list[float] = []
    with sf.SoundFile(path) as f:
        frame = max(1, int(round(f.samplerate * EDGE_FRAME_S)))
        while True:
            block = f.read(frame * 4096, dtype='float32', always_2d=True)
            if not len(block):
                break
            mono = block.mean(axis=1)
            usable = len(mono) - len(mono) % frame
            if usable:
                power = (mono[:usable].reshape(-1, frame) ** 2).mean(axis=1)
                levels.extend((10 * np.log10(power + 1e-12)).tolist())
            if usable < len(mono):  # short final frame
                levels.append(float(10 * np.log10((mono[usable:] ** 2).mean() + 1e-12)))
    return levels


def speech_edges(intervals: list[tuple[float, float]], vocals: str) -> list[tuple[float, float]]:
    """Extend each dialogue interval to the audible extent of the original voice.

    An edge moves outward while the separated vocals stay above a threshold
    relative to the dialogue's own level, by at most ``EDGE_MAX_S`` and never
    into the neighbouring interval. Returned intervals stay sorted and disjoint
    (touching neighbours are merged by the caller's splice mask)."""
    import numpy as np

    levels = _vocal_envelope(vocals)
    if not levels:
        return list(intervals)
    env = np.asarray(levels)
    inside = np.concatenate([
        env[int(a / EDGE_FRAME_S):max(int(a / EDGE_FRAME_S) + 1, int(b / EDGE_FRAME_S))]
        for a, b in intervals
    ])
    if not inside.size:
        return list(intervals)
    threshold = max(float(np.percentile(inside, 95)) + EDGE_REL_DB, EDGE_FLOOR_DB)
    gap = int(round(EDGE_GAP_S / EDGE_FRAME_S))
    last = len(env) - 1
    out: list[tuple[float, float]] = []
    for index, (a, b) in enumerate(intervals):
        floor = max(out[-1][1] if out else 0.0, a - EDGE_MAX_S)
        ceiling = min(intervals[index + 1][0] if index + 1 < len(intervals) else float('inf'), b + EDGE_MAX_S)
        start, quiet, k = a, 0, int(a / EDGE_FRAME_S) - 1
        while k >= 0 and k * EDGE_FRAME_S >= floor and quiet <= gap:
            if env[k] >= threshold:
                start, quiet = k * EDGE_FRAME_S, 0
            else:
                quiet += 1
            k -= 1
        end, quiet, k = b, 0, int(np.ceil(b / EDGE_FRAME_S))
        while k <= last and (k + 1) * EDGE_FRAME_S <= ceiling and quiet <= gap:
            if env[k] >= threshold:
                end, quiet = (k + 1) * EDGE_FRAME_S, 0
            else:
                quiet += 1
            k += 1
        if start < a:
            start = max(floor, start - EDGE_PAD_S)
        if end > b:
            end = min(ceiling, end + EDGE_PAD_S)
        out.append((min(start, a), max(end, b)))
    return out


def dialogue_intervals(segments: list[dict]) -> list[tuple[float, float]]:
    """Merged ``(start, end)`` speech regions.

    A cue with no duration (``end <= start``, after SRT import rounding or a
    timeline edit) or unusable timing carries no dialogue to replace, so it is
    skipped rather than failing the whole preserved-background export (#2616).
    Starts before zero are clamped. Raises ``ValueError`` only when no usable
    interval remains."""
    intervals = []
    for row in segments:
        try:
            a, b = float(row['start']), float(row['end'])
        except (KeyError, TypeError, ValueError):
            continue
        if not math.isfinite(a) or not math.isfinite(b):
            continue
        a = max(0.0, a)
        if b <= a:
            continue
        intervals.append((a, b))
    if not intervals:
        raise ValueError('No dialogue segment has usable timing')
    merged: list[tuple[float, float]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return merged


#: ffmpeg's atempo cannot process an input shorter than its analysis window:
#: inside a concat graph it fails the whole render with "Invalid data found
#: when processing input" (measured on FFmpeg 7.0 and 9.0: <= 20 ms fails,
#: >= 25 ms works). SRT cues a frame or two apart produce exactly such gap
#: chunks (#2616), so short chunks are padded/trimmed to length instead.
MIN_ATEMPO_S = .05


def retime_chunk_filter(index: int, a: float, b: float, ratio: float, origin: float) -> str:
    """Filter chain turning source ``[a, b)`` into ``(b - a) * ratio`` seconds.

    The output length is exact either way (``apad,atrim``), so skipping
    atempo for native-rate or very short chunks never shifts the timeline."""
    stages = [f'atrim=start={a-origin:.9f}:end={b-origin:.9f}', 'asetpts=PTS-STARTPTS']
    if abs(ratio - 1) > 1e-6 and b - a >= MIN_ATEMPO_S:
        rate = 1 / ratio
        while rate < .5:
            stages.append('atempo=0.5')
            rate /= .5
        while rate > 2:
            stages.append('atempo=2')
            rate /= 2
        stages.append(f'atempo={rate:.9f}')
    stages += ['apad', f'atrim=duration={(b-a)*ratio:.9f}']
    return '[0:a]' + ','.join(stages) + f'[c{index}]'


def _region_envelope(times, regions: list[tuple[float, float]], start: int):
    """1 inside ``regions`` (with FADE_S ramps inside each), else 0."""
    import numpy as np

    mask = np.zeros(len(times), dtype='float32')
    for index in range(start, len(regions)):
        a, b = regions[index]
        if a > times[-1]:
            break
        if b < times[0]:
            continue
        fade = min(FADE_S, (b-a)/2)
        if fade <= 0:
            continue
        mask = np.maximum(mask, np.clip(np.minimum((times-a)/fade, (b-times)/fade), 0, 1))
    return mask


def splice_background(
    original: str,
    separated: str,
    output: str,
    intervals: list[tuple[float, float]],
    ducked: list[tuple[float, float]] = (),
) -> None:
    """Stream in bounded memory; crossfades lie INSIDE dialogue intervals.

    ``ducked`` regions (inside dialogue) lower the separated bed by
    ``EDGE_DUCK_DB``: the extended cue edges where no dubbed speech plays."""
    import numpy as np
    import soundfile as sf

    duck_gain = 1 - 10 ** (EDGE_DUCK_DB / 20)
    ducked = sorted(ducked)

    with sf.SoundFile(original) as src, sf.SoundFile(separated) as bed:
        if src.samplerate != bed.samplerate or src.channels != bed.channels:
            raise ValueError('Background inputs must have matching sample format')
        if bed.frames < src.frames - int(.1 * src.samplerate):
            raise ValueError('Separated background is incomplete')
        with sf.SoundFile(output, 'w', samplerate=src.samplerate, channels=src.channels, subtype='FLOAT') as out:
            offset = 0
            active = 0
            duck_active = 0
            while True:
                wave = src.read(65536, dtype='float32', always_2d=True)
                if not len(wave):
                    break
                background = bed.read(len(wave), dtype='float32', always_2d=True)
                if len(background) < len(wave):
                    background = np.pad(background, ((0, len(wave)-len(background)), (0, 0)))
                times = np.arange(offset, offset + len(wave)) / src.samplerate
                mask = np.zeros(len(wave), dtype='float32')
                while active < len(intervals) and intervals[active][1] < times[0]:
                    active += 1
                for index in range(active, len(intervals)):
                    a, b = intervals[index]
                    if a > times[-1]:
                        break
                    fade = min(FADE_S, (b-a)/2)
                    envelope = np.clip(np.minimum((times-a)/fade, (b-times)/fade), 0, 1)
                    mask = np.maximum(mask, envelope)
                if ducked:
                    while duck_active < len(ducked) and ducked[duck_active][1] < times[0]:
                        duck_active += 1
                    background = background * (1 - duck_gain * _region_envelope(times, ducked, duck_active))[:, None]
                out.write(wave * (1-mask[:, None]) + background * mask[:, None])
                offset += len(wave)


async def _checked(cmd: list[str]) -> None:
    rc, _, error = await run_ffmpeg(cmd, timeout=1800.0)
    if rc:
        raise RuntimeError('Could not preserve original background audio: ' + str(error)[-500:])


async def surgical_background(
    source: str,
    separated: str,
    cache_dir: str,
    segments: list[dict],
    plan: list[dict],
    duration: float,
    vocals: str | None = None,
) -> str:
    """Original audio outside dialogue, separated bed inside it.

    With the separated ``vocals``, dialogue edges extend to the audible extent
    of the original voice (see ``speech_edges``) so no source-language syllable
    plays around a dubbed line; without them the cue timing is used as-is."""
    # Only entries that span time are rendered (expand_retime_chunks drops the
    # rest), so a zero-length cue's meaningless ratio must not fail the export.
    for chunk in plan:
        ratio = float(chunk["stretch_ratio"])
        if float(chunk["orig_end"]) <= float(chunk["orig_start"]):
            continue
        if not math.isfinite(ratio) or ratio <= 0:
            raise ValueError("Invalid background retiming ratio")
    intervals = dialogue_intervals(segments)
    ducked: list[tuple[float, float]] = []
    inputs = [source, separated]
    if vocals:
        cues = intervals
        intervals = await asyncio.to_thread(speech_edges, cues, vocals)
        for (a, b), (wide_a, wide_b) in zip(cues, intervals):
            ducked += [(wide_a, a)] if wide_a < a else []
            ducked += [(b, wide_b)] if wide_b > b else []
        # Extended neighbours can now touch; one region avoids a crossfade dip
        # back to the original voice at the shared edge.
        merged: list[tuple[float, float]] = []
        for a, b in intervals:
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        intervals = merged
        inputs.append(vocals)
    identity = [(p, os.stat(p).st_size, os.stat(p).st_mtime_ns) for p in inputs]
    # Version 2 = cue-timed edges (no vocals): unchanged output, so its cached
    # files stay valid. Version 3 = speech-extended edges with the ducked bed.
    version = [3, ducked] if vocals else [2]
    key = hashlib.sha256(json.dumps([*version, identity, intervals, plan, duration], sort_keys=True).encode()).hexdigest()[:24]
    target = str(Path(cache_dir) / f'surgical_{key}.wav')
    async with _locks.setdefault(target, asyncio.Lock()):
        if os.path.isfile(target):
            return target
        ffmpeg = find_ffmpeg()
        with tempfile.TemporaryDirectory(prefix='.surgical-', dir=cache_dir) as tmp:
            original, bed, spliced = [str(Path(tmp)/name) for name in ('source.wav', 'bed.wav', 'spliced.wav')]
            for inp, out in ((source, original), (separated, bed)):
                # Default stream selection, like the extraction the bed was
                # separated from: a forced first track (-map 0:a:0) could pick
                # a different stream than the one Demucs saw.
                await _checked([ffmpeg, '-y', '-i', inp, '-vn', '-ar', str(RATE), '-ac', '2', '-c:a', 'pcm_f32le', out])
            await asyncio.to_thread(splice_background, original, bed, spliced, intervals, ducked)
            if plan and any(abs(float(p['stretch_ratio'])-1) > 1e-6 for p in plan):
                chunks = expand_retime_chunks(plan, duration)
                # Bound filter buffering for long projects; trim each batch's
                # input before splitting it among the chunk filters.
                batches = []
                for batch_index in range(0, len(chunks), 16):
                    batch = chunks[batch_index:batch_index+16]
                    origin = batch[0][0]
                    filters = [
                        retime_chunk_filter(i, a, b, ratio, origin)
                        for i, (a, b, ratio) in enumerate(batch)
                    ]
                    filters.append(''.join(f'[c{i}]' for i in range(len(batch))) + f'concat=n={len(batch)}:v=0:a=1[out]')
                    script = Path(tmp)/'retime.txt'
                    script.write_text(';'.join(filters))
                    batch_name = f'batch{batch_index}.wav'
                    output = str(Path(tmp)/batch_name)
                    await _checked([ffmpeg, '-y', '-ss', str(origin), '-t', str(batch[-1][1]-origin), '-i', spliced, '-filter_complex_script', str(script), '-map', '[out]', '-c:a', 'pcm_f32le', output])
                    batches.append(batch_name)
                listing = Path(tmp)/'concat.txt'
                listing.write_text(''.join(f"file '{name}'\n" for name in batches))
                retimed = str(Path(tmp)/'retimed.wav')
                await _checked([ffmpeg, '-y', '-f', 'concat', '-safe', '1', '-i', str(listing), '-c:a', 'copy', retimed])
                spliced = retimed
            os.replace(spliced, target)
    return target
