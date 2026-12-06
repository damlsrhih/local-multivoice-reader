"""Unattended production, with a second independent watchdog in Windows."""
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import psutil
from dotenv import load_dotenv

from common import ROOT, WORK, STATE, exclusive, read_json, save
from git_auto_sync import sync

STATUS = WORK / "supervisor.json"
ACTIVE = WORK / "production.active"
POLL = 10
STALL = 480
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FULL = re.compile(r"repository (?:is |has )?(?:full|exceeded (?:its |the )?(?:size|storage) limit)|"
                  r"repository size (?:limit exceeded|exceeds)|未识别的文件已超过容量上限", re.I)


def stamp():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def heartbeat(info, **fields):
    info.update(fields, pid=os.getpid(), heartbeat=stamp())
    save(STATUS, info)


def next_volume(queue, state, retries, now):
    return next((v for v in queue if state["volumes"][v["id"]]["status"] != "done"
                 and retries.get(v["id"], {}).get("after", 0) <= now), None)


def progress(key):
    job = WORK / "jobs" / key
    paths = [STATE, job / "wav", job / "publishing", *job.glob("ch_*"),
             *job.glob("publishing/*.m4a"), *job.glob("encodes/*.m4a"), *job.glob("*/assembly.wav"),
             *WORK.glob("casting/*")]
    mtimes = []
    for path in paths:
        try:
            mtimes.append(path.stat().st_mtime_ns)
        except FileNotFoundError:
            pass
    return max(mtimes, default=0)


def terminate(proc):
    # psutil validates process creation times before killing. The Windows venv
    # launcher has a second Python process underneath it.
    try:
        tree = proc.children(recursive=True) + [proc]
    except psutil.NoSuchProcess:
        return
    for child in reversed(tree):
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(tree, timeout=10)


def recycle_tts():
    if os.getenv("LOCAL_TTS_URL", "").rstrip("/") not in (
            "http://127.0.0.1:9880", "http://localhost:9880"):
        return
    for p in psutil.process_iter(["cmdline", "name"]):
        cmd = p.info["cmdline"] or []
        if (p.info["name"] or "").lower() == "python.exe" and len(cmd) == 2 and (
                Path(cmd[1]) == ROOT / "start_tts.py" and
                Path(cmd[0]).is_relative_to(ROOT / "runtime")):
            logging.warning("Restarting project CosyVoice PID %d", p.pid)
            terminate(p)


def watch(proc, key, info):
    previous, since = progress(key), time.monotonic()
    while proc.is_running():
        current = progress(key)
        if current != previous:
            previous, since = current, time.monotonic()
        idle = int(time.monotonic() - since)
        heartbeat(info, idle_seconds=idle)
        if idle >= STALL:
            logging.error("No progress for %ds, terminating worker %d", idle, proc.pid)
            terminate(proc)
            return "stalled"
        try:
            proc.wait(timeout=POLL)
            break
        except psutil.TimeoutExpired:
            pass
    return "exited"


def resume_child(info):
    try:
        proc = psutil.Process(info["worker"])
        if proc.create_time() == info["created"] and proc.cmdline()[-4:] == [
                str(ROOT / "main.py"), "--no-sync", "--volume-id", info["key"]]:
            return proc
    except (psutil.NoSuchProcess, KeyError, TypeError):
        pass


def launch(v, info):
    with (WORK / "production.log").open("ab") as out, (WORK / "production-errors.log").open("ab") as err:
        proc = psutil.Popen([sys.executable, "-X", "utf8", "-u", str(ROOT / "main.py"),
                             "--no-sync", "--volume-id", v["id"]], cwd=ROOT, stdout=out,
                            stderr=err, stdin=subprocess.DEVNULL, creationflags=HIDDEN)
    heartbeat(info, phase="working", key=v["id"], volume=v["file"], worker=proc.pid,
              created=proc.create_time(), idle_seconds=0)
    logging.info("Started %s PID %d", v["file"], proc.pid)
    return proc


def finish_worker(info, result):
    key = info["key"]
    with exclusive():
        state = read_json(STATE)
        record = state["volumes"][key]
        if record["status"] == "done":
            info["retries"].pop(key, None)
            logging.info("Completed %s", record["file"])
        else:
            if record["status"] == "running":
                record.update(status="interrupted", error=result, updated=stamp())
                save(STATE, state)
            old = info["retries"].get(key, {})
            cursor = [record.get("chapter"), record.get("row")]
            count = 1 + (old.get("count", 0) if cursor == old.get("cursor") else 0)
            delay = min(1800, 20 * 2 ** min(count - 1, 7))
            info["retries"][key] = dict(count=count, cursor=cursor, after=time.time()+delay)
            logging.warning("%s %s, retry %d in %ds", record["file"], result, count, delay)
            if result == "stalled" or record.get("error") in ("ReadTimeout", "TTSError"):
                recycle_tts()
            if count < 3 and not record.get("missing_chapters"):
                info["priority"] = key
    heartbeat(info, phase="checking", worker=None, idle_seconds=0)


def publish(info, state):
    heartbeat(info, phase="syncing")
    try:
        sync()
    except Exception as exc:
        logging.exception("Git sync failed")
        if FULL.search(str(exc)):
            heartbeat(info, phase="git_full")
            return False
        info["sync_after"] = time.time() + 300
    else:
        state["pending_sync"] = False
        save(STATE, state)
        info["sync_after"] = 0
        logging.info("Git sync complete")
    return True


def tick(info):
    if info.get("worker"):
        proc = resume_child(info)
        if proc:
            logging.info("Reattached to %s PID %d", info["volume"], proc.pid)
        result = watch(proc, info["key"], info) if proc else "disappeared"
        finish_worker(info, result)
        return 0
    load_dotenv(ROOT / ".env", override=True)
    with exclusive():
        state = read_json(STATE)
        queue = read_json(WORK / "queue.json")[max(0, int(os.getenv("START_VOLUME", "1"))-1):]
        if not queue:
            raise RuntimeError("Empty production queue")
        for record in state["volumes"].values():
            if record["status"] == "running":
                record.update(status="interrupted", error="previous_exit", updated=stamp())
                save(STATE, state)
        if state["pending_sync"] and time.time() >= info.get("sync_after", 0):
            if not publish(info, state):
                return None
        pending = [v for v in queue if state["volumes"][v["id"]]["status"] != "done"]
        if not pending and not state["pending_sync"]:
            heartbeat(info, phase="complete", remaining=0)
            return None
        priority = info.get("priority")
        preferred = [v for v in pending if v["id"] == priority]
        v = next_volume(preferred or pending, state, info["retries"], time.time())
        heartbeat(info, phase="ready" if v else "retry_wait", remaining=len(pending),
                  pending_sync=state["pending_sync"])
    if not v:
        return POLL
    info.pop("priority", None)
    proc = launch(v, info)
    finish_worker(info, watch(proc, v["id"], info))
    return 0


def run():
    os.environ.update(GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never",
                      GIT_HTTP_LOW_SPEED_LIMIT="100", GIT_HTTP_LOW_SPEED_TIME="180",
                      PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    with exclusive("supervisor.lock"):
        if os.name == "nt":
            # Release automatically on process exit. Leave display timeout alone.
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        info = read_json(STATUS, {"retries": {}})
        logging.info("Supervisor started PID %d", os.getpid())
        while ACTIVE.exists():
            try:
                delay = tick(info)
                if delay is None:
                    ACTIVE.unlink(missing_ok=True)
                    return
            except Exception:
                logging.exception("Supervisor recovering")
                delay = 20
            time.sleep(delay)


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    logging.basicConfig(filename=WORK/"supervisor.log", encoding="utf-8", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    run()
