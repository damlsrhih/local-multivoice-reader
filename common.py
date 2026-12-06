"""Local paths, atomic checkpoints and a process-wide writer lock."""
import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "workspace"
STATE = ROOT / "state.json"
DIST = ROOT / "dist_audio"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path, default=None):
    if not path.exists() and default is not None:
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_bytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    # A Windows reader can briefly hold the target without FILE_SHARE_DELETE.
    for attempt in range(9):
        try:
            temp.replace(path)
            return
        except PermissionError:
            if attempt == 8:
                raise
            time.sleep(min(0.05 * 2**attempt, 2))


def save(path, value):
    write_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


@contextmanager
def exclusive(name="pipeline.lock"):
    WORK.mkdir(exist_ok=True)
    path = WORK / name
    with path.open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("另一个进程正在使用队列或同步仓库。") from exc
        yield
