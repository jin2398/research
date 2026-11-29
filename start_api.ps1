Set-Location $PSScriptRoot
$env:PRELOAD_MODELS = "0"

& "$PSScriptRoot\.venv-training\Scripts\python.exe" `
    -m uvicorn src.serving.api:app `
    --host 127.0.0.1 --port 8000