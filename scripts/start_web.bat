@echo off
setlocal
set ROOT=D:\YOLO_Vision_Thesis
set HF_HOME=%ROOT%\.cache\hf
set TORCH_HOME=%ROOT%\.cache\torch
set YOLO_CONFIG_DIR=%ROOT%\.cache\ultralytics
set TEMP=%ROOT%\.cache\tmp
set TMP=%ROOT%\.cache\tmp
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set NO_PROXY=127.0.0.1,localhost
echo [START] Launching Option B: FastAPI Local Web Console (browser auto-opens when ready)...
"%ROOT%\.venv\Scripts\python.exe" "%ROOT%\07_web_fastapi\server.py"
pause
endlocal
