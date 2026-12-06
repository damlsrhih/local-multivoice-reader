import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from common import digest
from tts_client import RATE, ffmpeg

MIN_BYTES = 15_000_000
MAX_BYTES = 20_000_000
BYTES_PER_SECOND = 6120  # AAC at 48 kbit/s plus M4A packet tables; verify actual bytes after encoding.


def speech_speed():
    value = float(os.getenv("SPEECH_SPEED", "1.10"))
    if not 0.5 <= value <= 2:
        raise ValueError("SPEECH_SPEED 应介于 0.5 和 2.0 之间。")
    return value


@dataclass(frozen=True)
class Clip:
    path: Path
    frames: int
    gap: int
    chapter: int
    speed: float = 1.0

    @property
    def length(self):
        return round(self.frames / self.speed) + self.gap


def silence(previous, current):
    if not previous or previous == current:
        return 0
    return int(RATE * (0.7 if "旁白" in (previous, current) else 0.5))


def balanced(groups, cap):
    """Dynamic programming over chapter or utterance boundaries, in sample frames."""
    minimum = cap * MIN_BYTES / MAX_BYTES
    ideal = (minimum + cap) / 2
    costs = [0.0]
    parents = []
    lengths = [sum(c.length for c in g) for g in groups]
    for end in range(1, len(groups) + 1):
        total, best, cut = 0, math.inf, end - 1
        for start in range(end - 1, -1, -1):
            total += lengths[start]
            if total > cap and start != end - 1:
                break
            cost = costs[start] + ((total - ideal)/ideal)**2 + 20 * (max(minimum-total, 0)/ideal)**2
            if cost < best:
                best, cut = cost, start
        parents.append(cut)
        costs.append(best)
    packs = []
    end = len(groups)
    while end:
        start = parents[end-1]
        packs.append([c for group in groups[start:end] for c in group])
        end = start
    return packs[::-1]


def packs(clips, bytes_per_second=BYTES_PER_SECOND):
    cap = int((MAX_BYTES-4096) * RATE / bytes_per_second)
    chapters = []
    for _, items in groupby(clips, key=lambda c: c.chapter):
        group = list(items)
        if sum(c.length for c in group) > cap:
            chapters.extend(balanced([[c] for c in group], cap))
        else:
            chapters.append(group)
    return balanced(chapters, cap)


def encode(clips, path, scratch):
    speed = clips[0].speed
    if any(c.speed != speed for c in clips):
        raise ValueError("同一成品内的语速配置不一致。")
    pcm = scratch / "assembly.wav"
    with wave.open(str(pcm), "wb") as out:
        out.setparams((1, 2, RATE, 0, "NONE", ""))
        for clip in clips:
            # Compensate for the tempo filter so speaker changes keep their pauses.
            out.writeframesraw(bytes(round(clip.gap * speed) * 2))
            with wave.open(str(clip.path), "rb") as wav:
                while data := wav.readframes(65536):
                    out.writeframesraw(data)
    base = [ffmpeg(), "-nostdin", "-hide_banner", "-nostats", "-y", "-i", str(pcm)]
    norm = "loudnorm=I=-16:TP=-1.5:LRA=11"
    if speed != 1:
        norm = f"atempo={speed}," + norm
    first = subprocess.run(base + ["-af", norm + ":print_format=json", "-f", "null", "-"],
                           capture_output=True, check=True)
    report = json.loads(re.findall(rb'\{\s*"input_i".*?\}', first.stderr, re.S)[-1])
    measured = {"measured_I": "input_i", "measured_TP": "input_tp", "measured_LRA": "input_lra",
                "measured_thresh": "input_thresh", "offset": "target_offset"}
    if all(math.isfinite(float(report[k])) for k in measured.values()):
        norm += ":linear=true" + "".join(f":{k}={report[v]}" for k, v in measured.items())
    subprocess.run(base + ["-loglevel", "error", "-af", norm, "-ac", "1", "-ar", str(RATE),
                           "-c:a", "aac", "-b:a", "48k", "-movflags", "+faststart", str(path)], check=True)


def mix_key(group):
    # Clip names are content-addressed. Include regenerated WAVs and every
    # timing choice so an interrupted render cannot reuse a different mix.
    fingerprint = [(c.path.name, c.path.stat().st_mtime_ns, c.frames, c.gap, c.speed)
                   for c in group]
    return digest(json.dumps(["aac48-24k-lufs16-v1", fingerprint]).encode())


def encoded_group(group, cache, key):
    target = cache / (key + ".m4a")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=cache.parent) as tmp:
            output = cache / (key + ".partial.m4a")
            encode(group, output, Path(tmp))
            output.replace(target)
    return target


def render(clips, staging, volume_name):
    staging.mkdir(parents=True, exist_ok=True)
    pending = packs(clips)
    outputs = []
    refinements = 0
    cache = staging.parent / "encodes"
    cache.mkdir(exist_ok=True)
    workers = max(1, min(4, (os.cpu_count() or 2)//2))
    futures = {}
    with ThreadPoolExecutor(workers) as pool:
        while pending:
            keys = [mix_key(pack) for pack in pending[:workers]]
            for pack, key in zip(pending, keys):
                if key not in futures:
                    futures[key] = pool.submit(encoded_group, pack, cache, key)
            group = pending.pop(0)
            name = f"{volume_name}_{len(outputs)+1:03d}.m4a"
            path = staging / name
            encoded = futures[keys[0]].result()
            size = encoded.stat().st_size
            seconds = sum(c.length for c in group)/RATE
            if not MIN_BYTES <= size <= MAX_BYTES and refinements < 2 and (pending or size > MAX_BYTES):
                # The native AAC encoder spends fewer bits on pauses. Use the
                # actual muxed bytes to regroup the still-unpublished chapters.
                remaining = group + [c for pack in pending for c in pack]
                corrected = packs(remaining, size/seconds * 1.01)
                if len(corrected[0]) != len(group):
                    pending = corrected
                    refinements += 1
                    continue
            if size > MAX_BYTES:
                if len(group) == 1:
                    raise ValueError("单条台词超过 20 MB，请检查 TTS 返回时长。")
                boundaries = [i for i in range(1, len(group)) if group[i-1].chapter != group[i].chapter]
                options = set(boundaries or range(1, len(group)))
                half = sum(c.length for c in group)/2
                count, best, cut = 0, math.inf, 0
                for i, clip in enumerate(group[:-1], 1):
                    count += clip.length
                    if i in options and abs(count-half) < best:
                        best, cut = abs(count-half), i
                pending[0:0] = [group[:cut], group[cut:]]
                continue
            shutil.copyfile(encoded, path)
            outputs.append(dict(file=name, bytes=size, first_chapter=group[0].chapter,
                                last_chapter=group[-1].chapter, seconds=seconds))
            refinements = 0
    return outputs
