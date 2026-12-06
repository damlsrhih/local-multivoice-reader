import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import requests
from dotenv import load_dotenv

from analysis_engine import Analyzer, Casting, script
from audio_post import Clip, render, silence, speech_speed
from common import DIST, ROOT, STATE, WORK, exclusive, read_json, save
from git_auto_sync import sync
from split_text import chapters, import_zip, prepare
from tts_client import RATE, TTSClient, ffmpeg, synthesize_rows


def archive_batch(batch):
    """Keep the complete local book independent of the rolling Git checkout."""
    manifest = read_json(batch / "batch.json")
    name = Path(manifest["volume"]).stem + "_" + manifest["volume_id"][:12]
    library = WORK / "library"
    library.mkdir(exist_ok=True)
    dest = library / name
    if dest.exists():
        if read_json(dest / "batch.json") != manifest:
            raise RuntimeError(f"本地归档清单不一致，请检查 {dest}")
        return
    staging = library / (name + ".partial")
    staging.mkdir(exist_ok=True)
    for part in manifest["parts"]:
        source = batch / part["file"]
        copy = staging / part["file"]
        shutil.copy2(source, copy)
        if copy.stat().st_size != part["bytes"]:
            raise IOError(f"归档文件长度异常：{copy}")
    save(staging / "batch.json", manifest)
    staging.rename(dest)


def start_local(url):
    if url not in ("http://127.0.0.1:9880", "http://localhost:9880"):
        return
    try:
        requests.get(url + "/openapi.json", timeout=2).raise_for_status()
        return
    except requests.ConnectionError:
        pass
    python = ROOT / "runtime/voice-env/Scripts/python.exe"
    if not python.exists() or not (ROOT/"runtime/model/llm.pt").exists():
        raise RuntimeError("本地 9880 端口未启动，请运行 setup_tts.ps1，或在 .env 指定已部署的服务。")
    with (WORK/"tts-server.log").open("ab") as log:
        proc = subprocess.Popen([str(python), str(ROOT/"start_tts.py")], cwd=ROOT, stdout=log,
                                stderr=log, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(240):
        if proc.poll() is not None:
            break
        try:
            if requests.get(url+"/openapi.json",timeout=2).ok:
                return
        except requests.ConnectionError:
            pass
        time.sleep(1)
    raise RuntimeError("CosyVoice 启动失败或超时，详见 workspace/tts-server.log。")


def prepared_chapters(engine, cast, job, body, recover=False):
    """Analyze at most one chapter ahead while the GPU voices the current one."""
    sections = chapters(body)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(script, engine, cast, job/"ch_0001", sections[0][1])
        for index, (title, _) in enumerate(sections, 1):
            try:
                rows = future.result()
            except (ValueError, KeyError, TypeError) as exc:
                if not recover:
                    raise
                print(f"第 {index} 章分析失败，留待回补：{type(exc).__name__}", flush=True)
                rows = []
            # Register cached speakers before the next chapter can update casting.
            for speaker in dict.fromkeys(row["speaker"] for row in rows):
                cast.assign(speaker)
            if index < len(sections):
                future = pool.submit(script, engine, cast, job/f"ch_{index+1:04}",
                                     sections[index][1], rows[-4:])
            yield index, title, rows


def process(volume, book, record, state, engine, client, recover=False):
    record["status"] = "running"
    record.pop("error", None)
    high_water = record.get("chapter", 0), record.get("row", 0)
    if "batch" not in record:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        record.update(status="running", batch=f"batch_{stamp}_{volume['id'][:12]}")
    save(STATE, state)
    dest = DIST / record["batch"]
    job = WORK / "jobs" / volume["id"]
    audio = job / "wav"
    if not (dest / "batch.json").exists():
        speed = speech_speed()
        record["speech_speed"] = speed
        cast = Casting(volume["source"])
        cast.seed(engine, book)
        body = (ROOT / "queue" / volume["file"]).read_bytes().decode()
        clips, previous = [], None
        elapsed_frames = 0
        missing = set(record.get("missing_chapters", []))
        def defer(i):
            missing.add(i)
            record["missing_chapters"] = sorted(missing)
            save(STATE, state)
        for i, title, rows in prepared_chapters(engine, cast, job, body, recover):
            print(f"{volume['file']}  {i}/{volume['chapters']}  {title}", flush=True)
            if not rows:
                defer(i)
                continue
            stream = iter(synthesize_rows(rows, cast, audio, client))
            for index in range(1, len(rows)+1):
                try:
                    row, path, n = next(stream)
                except (requests.HTTPError, ValueError) as exc:
                    if not recover:
                        raise
                    print(f"第 {i} 章合成失败，留待回补：{type(exc).__name__}", flush=True)
                    defer(i)
                    break
                clips.append(Clip(path, n, silence(previous, row["speaker"]), i, speed))
                elapsed_frames += clips[-1].length
                previous = row["speaker"]
                if (i, index) > high_water and (index == 1 or index % 10 == 0 or index == len(rows)):
                    record.update(chapter=i, row=index, rows_in_chapter=len(rows),
                                  audio_seconds=round(elapsed_frames / RATE, 2),
                                  updated=datetime.now().astimezone().isoformat(timespec="seconds"))
                    save(STATE, state)
            else:
                recovered = i in missing
                missing.discard(i)
                record["missing_chapters"] = sorted(missing)
                if any(j < i for j in missing):
                    continue
                if recovered or i > record.get("last_chapter", 0):
                    record["last_chapter"] = max(i, record.get("last_chapter", 0))
                    save(STATE, state)
        if missing:
            raise RuntimeError(f"未发布，等待回补章节 {sorted(missing)}")
        record["audio_seconds"] = round(elapsed_frames / RATE, 2)
        save(STATE, state)
        if not clips:
            raise ValueError("本卷没有可合成的文字。")
        staging = job / "publishing"
        if staging.exists():
            # Only the owned staging directory can contain partial encodes.
            for part in staging.glob("Vol_*_*.m4a"):
                part.unlink()
        parts = render(clips, staging, Path(volume["file"]).stem)
        save(staging / "batch.json", dict(volume_id=volume["id"], volume=volume["file"],
                                          speech_speed=speed, parts=parts))
        DIST.mkdir(exist_ok=True)
        staging.rename(dest)
    archive_batch(dest)
    record.update(status="done", parts=len(read_json(dest/"batch.json")["parts"]))
    state["pending_sync"] = True
    save(STATE, state)
    for folder in (audio, job / "encodes"):
        if folder.exists() and folder.resolve().parent == job.resolve():
            shutil.rmtree(folder, ignore_errors=True)


def run(args):
    load_dotenv(ROOT / ".env", override=True)
    DIST.mkdir(exist_ok=True)
    (ROOT / "voices").mkdir(exist_ok=True)
    if args.import_zip:
        import_zip(args.import_zip)
    queue = prepare()
    state = read_json(STATE, {"version": 1, "volumes": {}, "pending_sync": False})
    books = {}
    start = args.start_volume or int(os.getenv("START_VOLUME", "1"))
    if start < 1:
        raise ValueError("起始卷必须大于零。")
    for number, v in enumerate(queue, 1):
        books.setdefault(v["source"], []).append(v)
        record = state["volumes"].setdefault(v["id"], {"status": "queued"})
        record["file"] = v["file"]
        if number < start and record["status"] != "done":
            record["status"] = "deferred"
        elif number >= start and record["status"] == "deferred":
            record["status"] = "queued"
    save(STATE, state)
    pending = [v for v in queue[start-1:] if state["volumes"][v["id"]]["status"] != "done"]
    done = sum(state["volumes"][v["id"]]["status"] == "done" for v in queue)
    print(f"队列 {len(queue)} 卷，已完成 {done} 卷，暂缓 {len(queue)-len(pending)-done} 卷，待处理 {len(pending)} 卷。", flush=True)
    if args.prepare_only:
        return
    if args.volume_id:
        pending = [v for v in pending if v["id"] == args.volume_id]
    def flush():
        if state["pending_sync"] and not args.no_sync:
            sync()
            state["pending_sync"] = False
            save(STATE, state)
    flush()
    if pending:
        engine, client = Analyzer(), TTSClient()
        ffmpeg()
        start_local(client.url)
        for v in pending[:args.limit]:
            record = state["volumes"][v["id"]]
            try:
                process(v, books[v["source"]], record, state, engine, client, bool(args.volume_id))
            except (Exception, KeyboardInterrupt) as exc:
                record.update(status="interrupted", error=type(exc).__name__,
                              updated=datetime.now().astimezone().isoformat(timespec="seconds"))
                save(STATE, state)
                raise
            flush()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="本地多角色有声书流水线")
    cli.add_argument("--import-zip", type=Path, help="导入 ZIP 中的 TXT，可重复运行")
    cli.add_argument("--prepare-only", action="store_true", help="仅拆卷并更新队列")
    cli.add_argument("--limit", type=int, help="本次最多处理的未完成卷数")
    cli.add_argument("--start-volume", type=int, help="按队列编号选择起始卷，之前的进度保留")
    cli.add_argument("--no-sync", action="store_true", help="生成后暂缓 Git 同步")
    cli.add_argument("--volume-id", help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.limit is not None and args.limit < 1:
        cli.error("--limit 必须为正整数")
    if args.start_volume is not None and args.start_volume < 1:
        cli.error("--start-volume 必须为正整数")
    try:
        with exclusive():
            run(args)
    except KeyboardInterrupt:
        sys.exit("已中断。再次运行将读取现有检查点。")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"子进程失败 ({exc.returncode}) {(exc.stderr or '')!s}")
