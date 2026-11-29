Set-Location $PSScriptRoot
$env:CODISAY_API_BASE_URL = "http://127.0.0.1:8000"

& "$PSScriptRoot\.venv-dashboard\Scripts\python.exe" `
    -m streamlit run src/dashboard/app.py