@echo off
setlocal
REM Optional Unattended Long-Duration Stability Soak Runner (Blueprint Step 4)
REM Pure ASCII + Windows CRLF. Default: 3600 frames (~3 min); pass e.g. 20000 for extended soak.
set "PROJ=D:\YOLO_Vision_Thesis"
set "NO_PROXY=127.0.0.1,localhost"
set "no_proxy=127.0.0.1,localhost"
set "FRAMES=%~1"
if "%FRAMES%"=="" set "FRAMES=3600"

echo ========================================================================
echo  Industrial Vision Long-Duration Soak Test (%FRAMES% frames on OpenVINO)
echo ========================================================================
"%PROJ%\.venv\Scripts\python.exe" -c "import json, sys, time, psutil; from pathlib import Path; sys.path.insert(0, r'D:\YOLO_Vision_Thesis\05_src'); from vision_core.pipeline import VisionSystem; n=int(sys.argv[1]); s=VisionSystem(Path(r'D:\YOLO_Vision_Thesis')); s.start(); proc=psutil.Process(); lats=[]; rss0=proc.memory_info().rss/1048576.0; t0=time.perf_counter(); [lats.append(s.step()[1].telemetry.total_ms) for _ in range(n)]; dt=time.perf_counter()-t0; rss1=proc.memory_info().rss/1048576.0; s.stop(); lats.sort(); rep={'frames':n,'avg_fps':round(n/dt,2),'p50_ms':round(lats[len(lats)//2],2),'p99_ms':round(lats[int(len(lats)*0.99)],2),'rss_start_mb':round(rss0,2),'rss_end_mb':round(rss1,2),'rss_drift_mb':round(rss1-rss0,2)}; out=Path(r'D:\YOLO_Vision_Thesis\03_data\eval_reports\long_soak_report.json'); out.write_text(json.dumps(rep,indent=2),encoding='utf-8'); print(json.dumps(rep,indent=2))" %FRAMES%
pause
