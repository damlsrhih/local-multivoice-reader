"""Offline integration tests, including real FFmpeg and a disposable bare Git remote."""
import io
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from unittest.mock import Mock, patch
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from analysis_engine import InvalidResponse, annotate, materialize
from audio_post import Clip, RATE, balanced, silence
from common import ROOT, write_bytes
from git_auto_sync import PROJECT_FILES
from split_text import chapters, decode, volumes
from tts_client import ffmpeg, unusual_duration


class Fixture(BaseHTTPRequestHandler):
    calls = 0
    scripts = 0
    stop_after_first_line = False

    def log_message(self, *_):
        pass

    def do_POST(self):
        raw = self.rfile.read(int(self.headers["Content-Length"]))
        if self.path.endswith("/chat/completions"):
            messages = json.loads(raw)["messages"]
            data = json.loads(messages[1]["content"])
            if "characters" in messages[0]["content"]:
                result = {"characters": ["小安"]}
            else:
                type(self).scripts += 1
                result = {"rows": [dict(end=i, speaker=("旁白" if i == 1 else "小安"), instruct="轻声")
                                   for i, _ in data["原文"]]}
            body = json.dumps(dict(id="local", object="chat.completion", created=0, model="fixture",
                              choices=[dict(index=0, finish_reason="stop",
                              message=dict(role="assistant", content=json.dumps(result))) ] )).encode()
            mime = "application/json"
        elif self.path == "/inference_instruct2":
            assert all(x in raw for x in (b'tts_text', b'instruct_text', b'prompt_wav', b'RIFF'))
            type(self).calls += 1
            if self.calls == 1:
                self.send_error(503)
                return
            if self.calls == 3 and self.stop_after_first_line:
                self.send_error(422)
                return
            body = b"".join(struct.pack("<h", int(6000*math.sin(i/9))) for i in range(RATE))
            if self.calls % 2:
                buf = io.BytesIO()
                with wave.open(buf, "wb") as f:
                    f.setparams((1, 2, RATE, 0, "NONE", ""))
                    f.writeframes(body)
                body = buf.getvalue()
            mime = "application/octet-stream"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class PipelineTests(unittest.TestCase):
    def test_recover_invalid_ranges_and_locked_checkpoint(self):
        def respond(prompt, payload, validate):
            if len(payload["原文"]) > 1:
                raise InvalidResponse("end out of range")
            return validate({"speaker": "旁白", "instruct": "自然"})
        engine = Mock()
        engine.ask.side_effect = respond
        rows = annotate(engine, Mock(speakers={}), "", ["甲", "乙", "丙"], [])
        self.assertEqual([r["text"] for r in rows], ["甲", "乙", "丙"])
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "state.json"
            target.write_bytes(b"previous")
            original = Path.replace
            def replace(temp, dest):
                if attempt.call_count == 1:
                    self.assertEqual(dest.read_bytes(), b"previous")
                    raise PermissionError("sharing violation")
                return original(temp, dest)
            with patch.object(Path, "replace", autospec=True, side_effect=replace) as attempt:
                write_bytes(target, b"saved")
            self.assertEqual(target.read_bytes(), b"saved")

    def test_boundaries(self):
        novel = "书名\r\r\n第一卷 春 序章\n甲\n第一卷 春 第一章\n乙\n第二卷 秋 第三章\n丙"
        self.assertEqual("".join(volumes(novel)), novel)
        self.assertEqual(list(map(lambda v: len(chapters(v)), volumes(novel))), [2, 1])
        fallback = "第一章\n甲\n第二章\n乙\n第一章\n丙"
        self.assertEqual(len(volumes(fallback)), 2)
        self.assertEqual(len(volumes("第一章\n" + "字"*100001 + "\n第二章\n乙")), 2)
        self.assertEqual(len(chapters("第一卷春天\n第一章风起\n甲\n第二章故人\n乙")), 2)
        self.assertTrue(unusual_duration("他说完这句话便转身离开了房间。", 14))
        self.assertFalse(unusual_duration("他说完这句话便转身离开了房间。", 3.5))
        self.assertEqual(decode(fallback.encode("gbk"))[0], fallback)
        self.assertEqual([silence("甲", "甲"), silence("甲","乙"), silence("乙","旁白")],
                         [0, 12000, 16800])
        with self.assertRaises(ValueError):
            materialize({"rows":[]}, ["遗漏"])
        groups = [[Clip(None, n, 0, i)] for i,n in enumerate([8,8,8,8])]
        self.assertEqual([len(g) for g in balanced(groups, 20)], [2,2])

    def test_resume_encode_push_and_prune(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Fixture)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        Fixture.calls = Fixture.scripts = 0
        Fixture.stop_after_first_line = True
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "reader"
            root.mkdir()
            def cmd(*args, check=True):
                result = subprocess.run(args, cwd=root, capture_output=True)
                if check and result.returncode:
                    self.fail(result.stderr.decode("utf-8", errors="replace"))
                return result
            for name in PROJECT_FILES:
                if (ROOT/name).exists():
                    shutil.copy2(ROOT/name, root/name)
            for name in ["input", "voices"]:
                (root/name).mkdir()
            for i in [1, 2]:
                with wave.open(str(root/"voices"/f"{i}.wav"),"wb") as f:
                    f.setparams((1,2,RATE,0,"NONE",""))
                    f.writeframes(bytes(RATE*2))
            url = f"http://127.0.0.1:{server.server_port}"
            (root/".env").write_text(f"DEEPSEEK_API_KEY=test\nDEEPSEEK_BASE_URL={url}\nLOCAL_TTS_URL={url}\n")
            (root/"input/book.txt").write_bytes("第一卷 春\n你好。\n第二卷 秋\n晚安。\n".encode("gbk"))
            remote = Path(tmp)/"remote.git"
            cmd("git","init","--bare",str(remote))
            cmd("git","init","-b","main")
            cmd("git","config","user.name","Test")
            cmd("git","config","user.email","test@example.invalid")
            cmd("git","remote","add","origin",str(remote))
            cmd(sys.executable,"main.py","--start-volume","2","--prepare-only")
            state = json.loads((root/"state.json").read_text(encoding="utf-8"))
            self.assertEqual([v["status"] for v in state["volumes"].values()], ["deferred", "queued"])
            aborted = cmd(sys.executable,"main.py","--limit","1","--no-sync",check=False)
            self.assertNotEqual(aborted.returncode, 0)
            self.assertEqual(len(list((root/"workspace/jobs").glob("*/wav/*.wav"))), 1)
            before = Fixture.scripts
            cmd(sys.executable,"main.py","--limit","1","--no-sync")
            self.assertEqual((Fixture.calls, Fixture.scripts), (4, before))
            self.assertEqual(len(list((root/"dist_audio").glob("*/batch.json"))),1)
            cmd(sys.executable,"main.py","--limit","1")
            batches = sorted((root/"dist_audio").glob("*/batch.json"))
            self.assertEqual(len(batches),2)
            calls = Fixture.calls, Fixture.scripts
            cmd(sys.executable,"main.py","--limit","1")
            self.assertEqual(calls,(Fixture.calls, Fixture.scripts))
            first = json.loads(batches[0].read_text(encoding="utf-8"))["parts"][0]
            self.assertAlmostEqual(first["seconds"], 2 / 1.10 + 0.7, places=3)
            decode_audio = cmd(ffmpeg(),"-hide_banner","-i", str(batches[0].parent/first["file"]),
                               "-f","null","-")
            self.assertIn(b"24000 Hz, mono", decode_audio.stderr)
            self.assertIn(b"Audio: aac", decode_audio.stderr)
            cap = sum(p.stat().st_size for p in batches[1].parent.iterdir())+1
            cmd(sys.executable,"-c",f"from git_auto_sync import sync; sync({cap})")
            self.assertFalse(batches[0].exists())
            self.assertTrue(batches[1].exists())
            self.assertEqual(len(list((root/"workspace/library").glob("*/Vol_*_*.m4a"))), 2)
            self.assertEqual(cmd("git","--git-dir",str(remote),"rev-list","--count","main").stdout.strip(),b"1")
            self.assertEqual(cmd("git","status","--porcelain").stdout.strip(),b"")

            # Run the unattended entry point through a complete handoff and push.
            with (root/"input/book.txt").open("ab") as f:
                f.write("第三卷 冬\n再见。\n第四卷 新春\n明天见。\n".encode("gbk"))
            cmd(sys.executable, "main.py", "--prepare-only")
            active = root/"workspace/production.active"
            active.touch()
            subprocess.run([sys.executable, "supervise.py"], cwd=root, timeout=60, check=True)
            self.assertFalse(active.exists())
            info = json.loads((root/"workspace/supervisor.json").read_text(encoding="utf-8"))
            self.assertEqual(info["phase"], "complete")
            self.assertEqual(len(list((root/"workspace/library").glob("*/batch.json"))), 4)
            self.assertEqual(cmd("git","rev-parse","HEAD").stdout, cmd("git","--git-dir",str(remote),"rev-parse","main").stdout)


if __name__ == "__main__":
    unittest.main()
