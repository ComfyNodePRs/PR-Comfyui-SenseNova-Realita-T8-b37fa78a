@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "REALITA_PY=%COMFYUI_PYTHON%"
if not defined REALITA_PY if exist "..\..\..\python_embeded\python.exe" set "REALITA_PY=..\..\..\python_embeded\python.exe"
if not defined REALITA_PY if exist "..\..\..\python_embedded\python.exe" set "REALITA_PY=..\..\..\python_embedded\python.exe"
if not defined REALITA_PY if exist "..\..\.venv\Scripts\python.exe" set "REALITA_PY=..\..\.venv\Scripts\python.exe"
if not defined REALITA_PY if exist "..\..\venv\Scripts\python.exe" set "REALITA_PY=..\..\venv\Scripts\python.exe"
if not defined REALITA_PY set /p "REALITA_PY=请输入启动 ComfyUI 所用的 python.exe 完整路径："
if not defined REALITA_PY goto :missing
set "REALITA_PY=%REALITA_PY:"=%"
if not exist "%REALITA_PY%" goto :missing
echo 正在检查 ComfyUI 自带的 Python 和 CUDA...
"%REALITA_PY%" -s -c "import sys, torch; print(sys.executable, torch.__version__); sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 goto :nodriver
"%REALITA_PY%" -s -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 goto :failed
echo 节点依赖已安装。重启 ComfyUI 后可以载入 example_workflows 中的工作流。
echo 需要安装工作流附带的示例素材时，可执行 install_examples.py。
pause
exit /b 0
:missing
echo 找不到所选 Python。请先把整个节点文件夹解压到 ComfyUI\custom_nodes 内。
goto :failed
:nodriver
echo 此环境的 PyTorch 未能识别 CUDA。请使用能运行 NVIDIA 版 ComfyUI 的 Python。
:failed
pause
exit /b 1
