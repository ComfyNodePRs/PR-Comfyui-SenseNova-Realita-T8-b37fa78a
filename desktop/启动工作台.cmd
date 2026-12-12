@echo off
setlocal
cd /d "%~dp0"
if not defined REALITA_DATA_DIR set "REALITA_DATA_DIR=%~dp0data"
if not defined REALITA_MODEL_HOME set "REALITA_MODEL_HOME=%~dp0models"
if not exist "%REALITA_DATA_DIR%" mkdir "%REALITA_DATA_DIR%"
set "PYTHONNOUSERSITE=1"
set "HF_HOME=%REALITA_DATA_DIR%\huggingface"
set "HF_HUB_DISABLE_TELEMETRY=1"
set "HF_HUB_DISABLE_XET=0"
if not defined TRITON_CACHE_DIR set "TRITON_CACHE_DIR=%REALITA_DATA_DIR%\triton"
set "PYTHONUTF8=1"
if not exist "%~dp0runtime\pythonw.exe" (
  echo Realita Studio runtime is missing. Extract the complete Windows ZIP first.
  pause
  exit /b 1
)
start "" "%~dp0runtime\pythonw.exe" -s "%~dp0launcher.py"
