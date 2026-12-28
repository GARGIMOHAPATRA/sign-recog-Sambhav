@echo off
title Sambhav ISL - Standalone (Offline)
cd /d "%~dp0"
echo ============================================
echo  Sambhav ISL Real-Time Sign Recognition
echo  Mode: STANDALONE (100%% Offline)
echo ============================================
echo.
echo NOTE: Make sure WebRTC browser tabs / Zoom / Camera app are closed.
echo Keys inside video window: [C] Clear  [U] Undo  [R] Reset  [M] Mirror  [Q] Quit
echo.
python app_standalone.py
pause
