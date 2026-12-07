"""Fault injection without production credentials, Git remotes or the GPU."""
import contextlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import psutil

import main
import git_auto_sync as publisher
import audio_post
import supervise as guard
from common import read_json, save


class RecoveryTests(unittest.TestCase):
    def test_private_push_and_staged_secret_guards(self):
        with patch.object(publisher, "git", return_value=Mock(stdout="https://github.com/demo/book.git")), \
                patch.object(subprocess, "run", return_value=Mock(stdout=b"password=fixture\n")), \
                patch.object(publisher.requests, "get") as get:
            get.return_value.status_code = 200
            get.return_value.json.return_value = dict(full_name="demo/book", private=False)
            with self.assertRaises(RuntimeError):
                publisher.require_private()
            get.return_value.json.return_value["private"] = True
            publisher.require_private()
        with tempfile.TemporaryDirectory() as tmp, patch.object(publisher, "ROOT", Path(tmp)):
            subprocess.run(["git", "init", "-q"], cwd=tmp, check=True)
            (Path(tmp)/".env").write_text("DEEPSEEK_API_KEY=fixture-private-value")
            target = Path(tmp)/"README.md"
            target.write_text("fixture-private-value")
            subprocess.run(["git", "add", "README.md"], cwd=tmp, check=True)
            with self.assertRaises(RuntimeError):
                publisher.check_index()
            target.write_text("clean")
            subprocess.run(["git", "add", "README.md"], cwd=tmp, check=True)
            publisher.check_index()

    def test_parallel_encoding_resume_and_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clips = []
            for i in range(4):
                path = root / f"{i}.wav"
                path.touch()
                clips.append(audio_post.Clip(path, 24000, 0, i))
            barrier = threading.Barrier(4, timeout=10)
            def fake_encode(group, output, scratch):
                barrier.wait()
                output.write_bytes(bytes([group[0].chapter]))
            with patch.object(audio_post.os, "cpu_count", return_value=16), \
                    patch.object(audio_post, "packs", return_value=[[c] for c in clips]) as pack, \
                    patch.object(audio_post, "MIN_BYTES", 1), \
                    patch.object(audio_post, "encode", side_effect=fake_encode) as encode:
                parts = audio_post.render(clips, root/"first", "Vol_001")
                pack.return_value = [[c] for c in clips]
                self.assertEqual(parts, audio_post.render(clips, root/"second", "Vol_001"))
                self.assertEqual(encode.call_count, 4)
                self.assertEqual([(root/"second"/part["file"]).read_bytes()[0] for part in parts], list(range(4)))

    def test_stalled_worker_is_reaped(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(guard, "STATUS", Path(tmp)/"status"), \
                patch.object(guard, "progress", return_value=1), patch.object(guard, "STALL", 1), \
                patch.object(guard, "POLL", .1), self.assertLogs(level="ERROR"):
            child = psutil.Popen([sys.executable, "-c", "import time;time.sleep(60)"],
                                 stdin=subprocess.DEVNULL)
            try:
                self.assertEqual(guard.watch(child, "test", {}), "stalled")
                self.assertFalse(child.is_running())
            finally:
                if child.is_running():
                    guard.terminate(child)

    def test_no_retry_cap_or_starvation(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(guard, "STATE", Path(tmp)/"state"), \
                patch.object(guard, "STATUS", Path(tmp)/"status"), \
                patch.object(guard, "exclusive", contextlib.nullcontext), self.assertLogs(level="WARNING"):
            queue = [{"id":"a"}, {"id":"b"}]
            state = {"volumes": {key: dict(file=key, status="running") for key in "ab"}}
            save(guard.STATE, state)
            info = {"key":"a", "retries":{}}
            for i in range(12):
                info.pop("priority", None)
                guard.finish_worker(info, "disappeared")
            self.assertEqual(info["retries"]["a"]["count"], 12)
            self.assertNotIn("priority", info)
            self.assertEqual(read_json(guard.STATE)["volumes"]["a"]["status"], "interrupted")
            self.assertEqual(guard.next_volume(queue, state, info["retries"], time.time())["id"], "b")
            self.assertEqual(guard.next_volume(queue, state, info["retries"], time.time()+1801)["id"], "a")

    def test_git_outage_and_full(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(guard, "STATUS", Path(tmp)/"status"), \
                patch.object(guard, "STATE", Path(tmp)/"state"), self.assertLogs(level="ERROR"):
            state, info = {"pending_sync": True}, {}
            with patch.object(guard, "sync", side_effect=RuntimeError("network failure")):
                self.assertTrue(guard.publish(info, state))
                self.assertTrue(state["pending_sync"])
            with patch.object(guard, "sync", side_effect=RuntimeError("Repository size limit exceeded")):
                self.assertFalse(guard.publish(info, state))
                self.assertEqual(info["phase"], "git_full")
            with patch.object(guard, "sync"):
                self.assertTrue(guard.publish(info, state))
                self.assertFalse(state["pending_sync"])

    def test_missing_chapter_requires_backfill(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            root = Path(tmp)
            for attr, path in dict(ROOT=root, WORK=root/"workspace", DIST=root/"dist", STATE=root/"state").items():
                stack.enter_context(patch.object(main, attr, path))
            (root/"queue").mkdir()
            (root/"queue/book").write_text("test")
            stack.enter_context(patch.object(main, "Casting"))
            stack.enter_context(patch.object(main, "chapters", return_value=[("A","1"),("B","2")]))
            row = dict(speaker="旁白", text="好", instruct="自然")
            scripts = stack.enter_context(patch.object(main, "script",
                                          side_effect=[ValueError("invalid"), [row], [row], [row]]))
            clips = stack.enter_context(patch.object(main, "synthesize_rows", return_value=[(row,root/"x",24000)]))
            render = stack.enter_context(patch.object(main, "render", return_value=[]))
            stack.enter_context(patch.object(main, "archive_batch"))
            record, state = {}, {}
            args = (dict(file="book", chapters=2, id="a", source="fixture"), [], record, state, Mock(), Mock())
            with self.assertRaisesRegex(RuntimeError, "未发布"):
                main.process(*args, recover=True)
            self.assertEqual(record["missing_chapters"], [1])
            self.assertEqual(clips.call_count, 1)
            render.assert_not_called()
            main.process(*args, recover=True)
            self.assertEqual(record["missing_chapters"], [])
            self.assertEqual(record["status"], "done")
            self.assertEqual([c.chapter for c in render.call_args.args[0]], [1,2])
            self.assertEqual(scripts.call_count, 4)


if __name__ == "__main__":
    unittest.main()
