@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0search.local.bat" call "%~dp0search.local.bat"
if not defined PRELOAD_MODELS set "PRELOAD_MODELS=1"
set "SEARCH_APP=src.serving.search_bridge:app"
set "SEARCH_DEFAULT_PORT=8000"
if /i "%~1"=="--integrated-frozen" (
    set "SEARCH_APP=src.serving.api:app"
    set "SEARCH_DEFAULT_PORT=8018"
    set "SEARCH_IMAGE_RANKER=frozen_reference"
    set "SEARCH_IMAGE_BACKEND=onnx"
    if not defined SEARCH_FROZEN_FASHION_BACKEND set "SEARCH_FROZEN_FASHION_BACKEND=shared_prefix"
    set "PRELOAD_MODELS=0"
    if not defined SEARCH_OFFLINE_ONLY set "SEARCH_OFFLINE_ONLY=1"
    if not defined SEARCH_ONNX_THREADS set "SEARCH_ONNX_THREADS=8"
    if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=4"
    if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=4"
    if exist "%~dp0dist\openvino_benchmark_deps\openvino" (
        if defined PYTHONPATH (
            set "PYTHONPATH=%~dp0dist\openvino_benchmark_deps;%PYTHONPATH%"
        ) else (
            set "PYTHONPATH=%~dp0dist\openvino_benchmark_deps"
        )
    )
)
if /i "%~1"=="--onnx" (
    set "SEARCH_IMAGE_BACKEND=onnx"
    if not defined SEARCH_ONNX_THREADS set "SEARCH_ONNX_THREADS=8"
    if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=4"
    if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=4"
)
if /i "%~1"=="--openvino" (
    set "SEARCH_IMAGE_BACKEND=openvino"
    if not defined SEARCH_REQUEST_WORKERS set "SEARCH_REQUEST_WORKERS=4"
    if not defined OMP_NUM_THREADS set "OMP_NUM_THREADS=1"
    if not defined MKL_NUM_THREADS set "MKL_NUM_THREADS=1"
    if exist "%~dp0dist\openvino_benchmark_deps\openvino" (
        if defined PYTHONPATH (
            set "PYTHONPATH=%~dp0dist\openvino_benchmark_deps;%PYTHONPATH%"
        ) else (
            set "PYTHONPATH=%~dp0dist\openvino_benchmark_deps"
        )
    )
)
if not defined SEARCH_PYTHON if exist "%~dp0.venv\Scripts\python.exe" set "SEARCH_PYTHON=%~dp0.venv\Scripts\python.exe"
if not defined SEARCH_PYTHON set "SEARCH_PYTHON=python"
if not defined SEARCH_PORT set "SEARCH_PORT=%SEARCH_DEFAULT_PORT%"
if /i "%~1"=="--integrated-frozen" set "SEARCH_PUBLIC_ORIGIN=http://127.0.0.1:%SEARCH_PORT%"
"%SEARCH_PYTHON%" -m uvicorn %SEARCH_APP% --host 127.0.0.1 --port %SEARCH_PORT%
pause
