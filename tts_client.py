import json
import logging
import os
import shutil
import subprocess
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import requests

from common import ROOT, WORK, digest

RATE = 24000


class TTSError(RuntimeError):
    """Local inference failed after all per-clip attempts."""


def unusual_duration(text, seconds):
    spoken = sum(ch.isalnum() for ch in text)
    han = sum("\u3400" <= ch <= "\u9fff" for ch in text)
    if han < 1 or han < spoken * 0.6:
        return False
    return seconds > max(3.0, spoken * 0.45 + 1.5) or (han >= 12 and seconds < han * 0.105)


def synthesize_rows(rows, cast, folder, client):
    """Group similar lengths for GPU decoding, then restore exact script order."""
    width = min(8, max(1, int(os.getenv("TTS_BATCH_SIZE", "1"))))
    if width == 1:
        for row in rows:
            yield row, *client.clip(row, cast.assign(row["speaker"]), folder)
        return
    clients = [TTSClient() for _ in range(width)]
    with ThreadPoolExecutor(width) as pool:
        for offset in range(0, len(rows), width*4):
            window = rows[offset:offset+width*4]
            voices = {r["speaker"]: cast.assign(r["speaker"]) for r in window}
            for voice in voices.values():
                reference(voice)
            keys = [tuple(r[k] for k in ("speaker", "instruct", "text")) for r in window]
            unique = dict(zip(keys, window))
            order = sorted(unique, key=lambda key: len(key[2]))
            results = {}
            for begin in range(0, len(order), width):
                group = order[begin:begin+width]
                calls = [pool.submit(worker.clip, unique[key], voices[key[0]], folder)
                         for worker, key in zip(clients, group)]
                for key, call in zip(group, calls):
                    results[key] = call.result()
            for row, key in zip(window, keys):
                yield row, *results[key]


@lru_cache
def ffmpeg():
    exe = os.getenv("FFMPEG_PATH") or shutil.which("ffmpeg")
    if not exe:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe = get_ffmpeg_exe()
    subprocess.run([exe, "-version"], capture_output=True, check=True)
    return exe


def frames(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError("音频切片格式异常")
        n = wav.getnframes()
        if n < 1:
            raise ValueError("音频切片为空")
        wav.setpos(n - 1)
        if len(wav.readframes(1)) != 2:
            raise ValueError("音频切片不完整")
        return n


def reference(config):
    ref = (ROOT / config["reference"]).resolve()
    if not ref.is_file():
        if ref.parent != (WORK / "references").resolve():
            raise FileNotFoundError(ref)
        ref.parent.mkdir(parents=True, exist_ok=True)
        tmp = ref.with_suffix(".tmp.wav")
        source = ref.with_suffix(".sapi.wav")
        subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                        str(ROOT / "make_reference.ps1"), "-OutputPath", str(source),
                        "-Preset", str(config["preset"])], check=True)
        # Some desktop voices ignore SSML pitch. Resample at a distinct pitch,
        # then restore the intended speech duration for the reference encoder.
        factor = 1 if not config["preset"] else 0.83 + ((config["preset"] * 37) % 101) * 0.0036
        transform = f"aresample=24000,asetrate={round(RATE*factor)},aresample=24000,atempo={1/factor:.5f}"
        try:
            subprocess.run([ffmpeg(), "-loglevel", "error", "-y", "-i", str(source), "-af", transform,
                            "-ac", "1", "-t", "12", str(tmp)], check=True)
            tmp.replace(ref)
        finally:
            source.unlink(missing_ok=True)
    return ref


class TTSClient:
    def __init__(self):
        self.url = os.getenv("LOCAL_TTS_URL", "http://127.0.0.1:9880").rstrip("/")
        self.rate = int(os.getenv("TTS_SAMPLE_RATE", "24000"))
        self.suffix = os.getenv("TTS_INSTRUCT_SUFFIX", "<|endofprompt|>")
        self.http = requests.Session()
        self.refs = {}

    def clip(self, row, config, folder):
        style = config.get("style", "").strip()
        prompt = row["instruct"]
        if style:
            # Long prompts can make CosyVoice repeat a short name or heading.
            direction = prompt if len(row["text"].strip()) > 8 else ""
            prompt = f"{style}{direction}".rstrip("。，") + "。"
        if self.suffix == "<|endofprompt|>" and not prompt.startswith("You are a helpful assistant."):
            # CosyVoice3 can speak bare direction text as part of the dialogue.
            if not style:
                prompt = "请" + prompt.rstrip("。，") + "。"
            prompt = "You are a helpful assistant. " + prompt
        row = {**row, "instruct": prompt}
        ref = reference(config)
        stamp = (ref, ref.stat().st_mtime_ns, ref.stat().st_size)
        if stamp not in self.refs:
            self.refs[stamp] = digest(ref.read_bytes())
        signature = json.dumps([row, self.refs[stamp], self.url, self.rate, self.suffix],
                               ensure_ascii=False, sort_keys=True).encode()
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / (digest(signature) + ".wav")
        if target.exists():
            try:
                return target, frames(target)
            except (ValueError, EOFError, wave.Error):
                pass
        tmp = target.with_suffix(".tmp.wav")
        stream = target.with_suffix(".stream")
        if not any(char.isalnum() for char in row["text"]):
            # CosyVoice filters punctuation-only utterances. An ellipsis or a
            # scene divider still contributes an audible pause to the timeline.
            n = RATE // 3
            with wave.open(str(tmp), "wb") as out:
                out.setparams((1, 2, RATE, 0, "NONE", ""))
                out.writeframes(bytes(n * 2))
            tmp.replace(target)
            return target, n
        try:
            for attempt in range(4):
                try:
                    with ref.open("rb") as sample, self.http.post(
                        self.url + "/inference_instruct2",
                        data={"tts_text": row["text"], "instruct_text": row["instruct"] + self.suffix},
                        files={"prompt_wav": (ref.name, sample, "audio/wav")}, stream=True,
                        timeout=(10, 180)
                    ) as response:
                        response.raise_for_status()
                        mime = response.headers.get("Content-Type", "").lower()
                        if "json" in mime or "text/" in mime:
                            raise ValueError("TTS 返回文本，预期为音频流")
                        with stream.open("wb") as f:
                            for block in response.iter_content(65536):
                                f.write(block)
                    with stream.open("rb") as f:
                        header = f.read(12)
                    is_wave = header[:4] == b"RIFF" and header[8:12] == b"WAVE"
                    if stream.stat().st_size < 2 or (not is_wave and stream.stat().st_size % 2):
                        raise ValueError("TTS 返回空音频或残缺 PCM")
                    if not is_wave and self.rate == RATE:
                        with wave.open(str(tmp), "wb") as output, stream.open("rb") as f:
                            output.setparams((1, 2, RATE, 0, "NONE", ""))
                            while buf := f.read(65536):
                                output.writeframesraw(buf)
                    else:
                        raw = [] if is_wave else ["-f", "s16le", "-ar", str(self.rate), "-ac", "1"]
                        subprocess.run([ffmpeg(), "-loglevel", "error", "-y", *raw, "-i", str(stream),
                                        "-ar", str(RATE), "-ac", "1", "-c:a", "pcm_s16le", str(tmp)],check=True)
                    n = frames(tmp)
                    if unusual_duration(row["text"], n/RATE):
                        logging.warning("语音时长异常，片段 %s，%.2f 秒，第 %d 次合成", target.stem, n/RATE, attempt+1)
                        if attempt < 2:
                            continue
                    tmp.replace(target)
                    return target, n
                except (requests.RequestException, ValueError, subprocess.CalledProcessError) as exc:
                    if isinstance(exc, requests.HTTPError) and exc.response.status_code in (400,401,403,404,422):
                        raise
                    if attempt == 3:
                        raise TTSError(f"TTS 请求失败，已保留此前切片。服务地址 {self.url}") from exc
                    time.sleep(2 ** attempt)
        finally:
            stream.unlink(missing_ok=True)
            tmp.unlink(missing_ok=True)
