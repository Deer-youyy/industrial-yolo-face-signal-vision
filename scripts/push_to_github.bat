@echo off
setlocal
cd /d D:\YOLO_Vision_Thesis
echo [GIT] Pushing 54 sanitized files to https://github.com/Deer-youyy/industrial-yolo-face-signal-vision ...
echo [TIP] If a GitHub sign-in window pops up, click 'Sign in with your browser' to authorize once.
git push -u origin main
if errorlevel 1 (
  echo [ERROR] Push failed. Please check network/proxy or GitHub authorization.
) else (
  echo [OK] Successfully pushed to https://github.com/Deer-youyy/industrial-yolo-face-signal-vision
)
pause
endlocal
