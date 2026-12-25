@echo off
setlocal
set ROOT=D:\YOLO_Vision_Thesis
set HF_HOME=%ROOT%\.cache\hf
set TORCH_HOME=%ROOT%\.cache\torch
set YOLO_CONFIG_DIR=%ROOT%\.cache\ultralytics
set TEMP=%ROOT%\.cache\tmp
set TMP=%ROOT%\.cache\tmp
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set QT_QPA_PLATFORM=offscreen
"%ROOT%\.venv\Scripts\python.exe" -m pytest "%ROOT%\08_tests" -v
pause
endlocal
