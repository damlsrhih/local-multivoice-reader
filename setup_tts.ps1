$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot
$env:UV_CACHE_DIR = Join-Path $PSScriptRoot 'runtime\uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $PSScriptRoot 'runtime\python'
$env:HF_HOME = Join-Path $PSScriptRoot 'runtime\hf-cache'
$env:PYTHONUTF8 = '1'
function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Exe (exit $LASTEXITCODE)" }
}
if (!(Test-Path .venv\Scripts\python.exe)) { Invoke-Checked py @('-3.13','-m','venv','.venv') }
Invoke-Checked .\.venv\Scripts\python.exe @('-m','pip','install','-r','requirements.txt','uv==0.8.24')
$uv = '.\.venv\Scripts\uv.exe'
$python = 'runtime\voice-env\Scripts\python.exe'
New-Item -ItemType Directory -Force runtime | Out-Null
if (!(Test-Path runtime\CosyVoice\.git)) {
    Invoke-Checked git @('clone','--filter=blob:none','https://github.com/FunAudioLLM/CosyVoice.git','runtime/CosyVoice')
}
Invoke-Checked git @('-C','runtime/CosyVoice','checkout','074ca6dc9e80a2f424f1f74b48bdd7d3fea531cc')
Invoke-Checked git @('-C','runtime/CosyVoice','submodule','update','--init','--recursive')
Invoke-Checked $uv @('python','install','3.11')
if (!(Test-Path $python)) { Invoke-Checked $uv @('venv','--python','3.11','runtime/voice-env') }
Invoke-Checked $uv @('pip','install','--python',$python,'torch==2.7.1','torchaudio==2.7.1','--index-url','https://download.pytorch.org/whl/cu128')
Invoke-Checked $uv @('pip','install','--python',$python,'-r','requirements-tts.txt')
$snapshot = @'
from huggingface_hub import snapshot_download
snapshot_download("FunAudioLLM/Fun-CosyVoice3-0.5B-2512", revision="29e01c4e8d000f4bcd70751be16fa94bf3d85a18", local_dir="runtime/model", allow_patterns=["CosyVoice-BlankEN/*","cosyvoice3.yaml","llm.pt","flow.pt","hift.pt","campplus.onnx","speech_tokenizer_v3.onnx"])
'@
$snapshot | & $python -
if ($LASTEXITCODE -ne 0) { throw 'Model download failed.' }
Write-Host 'CosyVoice installed. main.py starts the local service on demand.'
