"""Publish the managed project and completed batches. Journal history replacement."""
import os
import re
import subprocess
import tempfile
import uuid
from pathlib import Path

import requests
from dotenv import dotenv_values

from common import DIST, ROOT, WORK, exclusive, read_json, save

LIMIT = 850_000_000
BATCH = re.compile(r"batch_\d{8}T\d{12}Z_[0-9a-f]{12}")
PROJECT_FILES = {".gitignore", ".env.example", "README.md", "requirements.txt",
                 "supervise.py", "run_book.ps1", "test_supervise.py",
                 "main.py", "common.py", "split_text.py", "analysis_engine.py", "audio_post.py",
                 "tts_client.py", "make_reference.ps1", "git_auto_sync.py", "start_tts.py",
                 "setup_tts.ps1", "requirements-tts.txt", "test_pipeline.py", "fast_voice.py"}


def require_private():
    target = git("remote", "get-url", "--push", "--all", "origin").stdout.strip()
    if Path(target).is_absolute() and Path(target).is_dir():
        return  # Local bare remote used by the offline integration tests.
    match = re.fullmatch(r"(?:https://github\.com/|git@github\.com:)([\w.-]+/[\w.-]+?)(?:\.git)?", target)
    if not match:
        raise RuntimeError("不能验证推送目标的私有状态，已保留本地成品。")
    repo = match[1]
    auth = subprocess.run(["git", "credential", "fill"], cwd=ROOT, capture_output=True,
                          input=f"protocol=https\nhost=github.com\npath={repo}.git\n\n".encode(),
                          env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never"),
                          timeout=20, check=True)
    fields = dict(line.split(b"=", 1) for line in auth.stdout.splitlines() if b"=" in line)
    response = requests.get("https://api.github.com/repos/" + repo, timeout=15, allow_redirects=False,
                            headers={"Authorization": "Bearer " + fields[b"password"].decode(),
                                     "Cache-Control": "no-cache"})
    data = response.json() if response.status_code == 200 else {}
    if data.get("private") is not True or data.get("full_name", "").lower() != repo.lower():
        raise RuntimeError("GitHub 未确认仓库为私有，已暂缓同步，继续本地合成。")


def check_index():
    key = dotenv_values(ROOT / ".env").get("DEEPSEEK_API_KEY")
    if not key or len(key) < 12:
        return
    result = subprocess.run(["git", "grep", "--cached", "-q", "-F", "-f", "-", "--"],
                            cwd=ROOT, input=key.encode()+b"\n", capture_output=True, timeout=60)
    if result.returncode != 1:
        raise RuntimeError("暂存区未通过密钥检查，已阻止自动提交。")


def git(*args, cwd=ROOT, check=True):
    if args[0] == "push":
        require_private()
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, encoding="utf-8",
                            errors="replace", timeout=600 if args[0] == "push" else 120)
    if check and result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"git {args[0]} exited {result.returncode}")
    return result


def oid(ref):
    return git("rev-parse", "--verify", ref, check=False).stdout.strip()


def remote_head():
    line = git("ls-remote", "--heads", "origin", "refs/heads/main").stdout.strip()
    return line.split()[0] if line else ""


def managed(path):
    parts = path.split("/")
    return path in PROJECT_FILES or (len(parts) == 3 and parts[0] == "dist_audio" and
           BATCH.fullmatch(parts[1]) and (parts[2] == "batch.json" or
           re.fullmatch(r"Vol_\d+_\d+\.m4a", parts[2])))


def retention(limit):
    if not DIST.exists():
        return []
    total = 0
    batches = []
    for item in DIST.iterdir():
        if item.is_symlink() or item.is_junction() or item.resolve().parent != DIST.resolve():
            raise ValueError(f"音频目录包含链接：{item.name}")
        if item.is_file():
            total += item.stat().st_size
            continue
        files = list(item.rglob("*"))
        if any(p.is_symlink() or p.is_junction() for p in files):
            raise ValueError("音频批次内出现链接。")
        size = sum(p.stat().st_size for p in files if p.is_file())
        total += size
        if BATCH.fullmatch(item.name) and (item / "batch.json").is_file() and all(
                p.is_file() and managed(p.relative_to(ROOT).as_posix()) for p in files):
            batches.append((item.name, size))
    expired = []
    for name, size in sorted(batches):
        if total <= limit:
            break
        expired.append("dist_audio/" + name)
        total -= size
    if total > limit:
        raise ValueError("未识别的文件已超过容量上限，请检查 dist_audio。")
    return expired


def finish(journal):
    task = read_json(journal)
    old, new, expected = (task[k] for k in ("old", "new", "remote"))
    if oid("HEAD") not in (old, new):
        raise RuntimeError("同步恢复期间本地分支已改变，请检查 workspace/sync.json。")
    current = remote_head()
    if current != new:
        if current != expected:
            raise RuntimeError("远端 main 已更新，已保留本地和远端数据。")
        git("push", f"--force-with-lease=refs/heads/main:{expected}", "origin", f"{new}:refs/heads/main")
    if oid("HEAD") != new:
        # Two-tree merge preserves local changes or stops if a tracked file was edited.
        git("read-tree", "-u", "-m", old, new)
        git("update-ref", "refs/heads/main", new, old)
    git("update-ref", "-d", "refs/reader/pending", new)
    journal.unlink()


def sync(limit=LIMIT):
    if Path(git("rev-parse", "--show-toplevel").stdout.strip()).resolve() != ROOT:
        raise ValueError("工作目录必须是独立仓库的根目录。")
    if git("symbolic-ref", "--short", "HEAD").stdout.strip() != "main":
        raise ValueError("自动同步仅管理本仓库的 main 分支。")
    WORK.mkdir(exist_ok=True)
    journal = WORK / "sync.json"
    if journal.exists():
        finish(journal)
    expected = remote_head()
    if expected:
        git("fetch", "--no-tags", "origin", "refs/heads/main")
        if git("merge-base", "--is-ancestor", expected, "HEAD", check=False).returncode:
            raise RuntimeError("远端 main 有未合并的提交，请先合并。")
    expired = retention(limit)
    tracked = git("ls-files", "-z").stdout.split("\0")
    if any(p and not managed(p) for p in tracked):
        raise ValueError("索引中有项目同步范围以外的文件。")
    paths = sorted(p for p in PROJECT_FILES if (ROOT/p).exists() or p in tracked)
    paths += [p.relative_to(ROOT).as_posix() for p in DIST.glob("batch_*/*")
              if p.is_file() and managed(p.relative_to(ROOT).as_posix())]
    if paths:
        # Supply names over stdin to avoid Windows' command-line size limit.
        subprocess.run(["git", "add", "-A", "--pathspec-from-file=-", "--pathspec-file-nul"],
                       cwd=ROOT, input=("\0".join(paths)+"\0").encode(), check=True)
    git("add", "-u")
    check_index()
    if git("diff", "--cached", "--quiet", check=False).returncode:
        git("commit", "-m", "Sync reader and completed audio batches")
    old = oid("HEAD")
    if not old:
        raise ValueError("没有可同步的文件。")
    history_size = int(git("rev-list", "--disk-usage", "--objects", "HEAD").stdout.strip())
    if not expired and history_size <= 925_000_000:
        git("push", "-u", "origin", "main")
        return
    branch = "reader-retention-" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory(dir=WORK) as temp:
        checkout = Path(temp) / "snapshot"
        if checkout.resolve().parent != Path(temp).resolve() or Path(temp).resolve().parent != WORK.resolve():
            raise RuntimeError("临时检出目录越界。")
        git("worktree", "add", "--detach", str(checkout), old)
        try:
            git("checkout", "--orphan", branch, old, cwd=checkout)
            if expired:
                git("rm", "-r", "-f", "--", *expired, cwd=checkout)
            git("commit", "--allow-empty", "-m", "Retain current reader and audio batches", cwd=checkout)
            new = git("rev-parse", "HEAD", cwd=checkout).stdout.strip()
            git("update-ref", "refs/reader/pending", new)
            save(journal, dict(old=old, new=new, remote=expected))
        finally:
            git("worktree", "remove", "--force", str(checkout))
        git("branch", "-D", branch)
    finish(journal)


if __name__ == "__main__":
    with exclusive():
        sync()
