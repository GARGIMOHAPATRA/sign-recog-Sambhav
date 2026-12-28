@echo off
title Sambhav ISL - WebRTC Server (Offline)
cd /d "%~dp0"
echo ============================================
echo  Sambhav ISL Real-Time Sign Recognition
echo  Mode: WebRTC + AI Server (100%% Offline)
echo ============================================
echo.
echo Starting local AI + WebRTC server at http://127.0.0.1:8765/ ...
echo Close this window to stop the server.
echo.
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8765/"
python -m uvicorn server_ws:app --host 0.0.0.0 --port 8765
pause
