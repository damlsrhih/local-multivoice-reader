"""Local Windows adapter for the upstream CosyVoice instruct2 PCM protocol."""
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from threading import Lock

ROOT = Path(__file__).resolve().parent
repo = ROOT / "runtime/CosyVoice"
sys.path[:0] = [str(repo), str(repo / "third_party/Matcha-TTS")]
os.environ.setdefault("HF_HOME", str(ROOT / "runtime/hf-cache"))
os.environ.setdefault("PYTHONUTF8", "1")

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import Response
from cosyvoice.cli.cosyvoice import AutoModel

app = FastAPI()
model = None
batcher = None
lock = Lock()


def inference_directory():
    # The upstream training YAML also constructs a discriminator and imports
    # dataset preprocessing extensions. Keep its actual inference nodes verbatim.
    source = ROOT / "runtime/model"
    target = ROOT / "runtime/inference-model"
    target.mkdir(exist_ok=True)
    config = (source/"cosyvoice3.yaml").read_text(encoding="utf-8")
    base = config.split("# gan related module", 1)[0]
    for key in ("get_tokenizer", "allowed_special", "feat_extractor"):
        node = re.search(rf"^{key}:[^\n]*(?:\n[ \t]+[^\n]*)*", config, re.M)
        if not node:
            raise ValueError(f"模型配置缺少 {key}")
        base += "\n" + node[0] + "\n"
    (target/"cosyvoice3.yaml").write_text(base, encoding="utf-8")
    files = [source/name for name in ("llm.pt", "flow.pt", "hift.pt", "speech_tokenizer_v3.onnx", "campplus.onnx")]
    files.extend(p for p in (source/"CosyVoice-BlankEN").iterdir()
                 if p.suffix in {".json", ".txt", ".safetensors"})
    for file in files:
        dest = target / file.relative_to(source)
        dest.parent.mkdir(exist_ok=True)
        if dest.exists() and os.path.samefile(file, dest):
            continue
        dest.unlink(missing_ok=True)
        try:
            os.link(file, dest)
        except OSError:
            shutil.copy2(file, dest)
    return target


@app.post("/inference_instruct2")
def infer(tts_text: str = Form(), instruct_text: str = Form(), prompt_wav: UploadFile = File()):
    data = prompt_wav.file.read()
    synth = batcher.submit if batcher else standard
    return Response(synth(tts_text, instruct_text, data), media_type="application/octet-stream")


def standard(tts_text, instruct_text, data):
    with tempfile.TemporaryDirectory(dir=ROOT/"workspace") as temp:
        sample = Path(temp) / "prompt.wav"
        sample.write_bytes(data)
        with lock, torch.inference_mode():
            parts = []
            for result in model.inference_instruct2(tts_text, instruct_text, str(sample)):
                speech = result["tts_speech"].detach().float().cpu().numpy()
                parts.append((np.clip(speech, -1, 1) * 32767).astype("<i2").tobytes())
        return b"".join(parts)


if __name__ == "__main__":
    (ROOT/"workspace").mkdir(exist_ok=True)
    model = AutoModel(model_dir=str(inference_directory()), fp16=torch.cuda.is_available())
    width = int(os.getenv("TTS_BATCH_SIZE", "1"))
    if torch.cuda.is_available() and width > 1:
        from fast_voice import VoiceBatcher
        batcher = VoiceBatcher(model, min(width, 8), standard, ROOT/"workspace")
    uvicorn.run(app, host="127.0.0.1", port=9880)
