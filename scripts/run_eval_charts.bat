@echo off
setlocal
set ROOT=D:\YOLO_Vision_Thesis
set HF_HOME=%ROOT%\.cache\hf
set TORCH_HOME=%ROOT%\.cache\torch
set YOLO_CONFIG_DIR=%ROOT%\.cache\ultralytics
set TEMP=%ROOT%\.cache\tmp
set TMP=%ROOT%\.cache\tmp
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
echo [EVAL] Running hardware benchmark and exporting 300-DPI thesis charts...
"%ROOT%\.venv\Scripts\python.exe" -c "from pathlib import Path; from vision_core.eval import generate_thesis_evaluation_report; import json; npz=Path(r'D:\YOLO_Vision_Thesis\03_data\eval_reports\face_eval_real.npz'); print(json.dumps(generate_thesis_evaluation_report(face_eval_npz=npz if npz.exists() else None), indent=2, ensure_ascii=False))"
pause
endlocal
