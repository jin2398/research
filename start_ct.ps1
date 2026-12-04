Set-Location $PSScriptRoot

& "$PSScriptRoot\.venv-training\Scripts\python.exe" `
    ct_cycle.py --watch --interval-sec 60 --train --deploy --training-timeout-sec 7200
