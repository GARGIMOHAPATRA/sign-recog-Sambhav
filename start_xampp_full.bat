@echo off
title Sambhav ISL - Full XAMPP + Python WebRTC (Offline)
cd /d "%~dp0"
echo ======================================================
echo  Sambhav ISL Real-Time Sign Recognition
echo  Mode: FULL STACK (Apache + PHP + MySQL + Python AI)
echo  100%% Offline - No Internet Required
echo ======================================================
echo.

echo [1/3] Starting XAMPP Apache...
tasklist /FI "IMAGENAME eq httpd.exe" | find /I "httpd.exe" >nul
if errorlevel 1 start "XAMPP Apache" /min "C:\xampp\apache\bin\httpd.exe"

echo [2/3] Starting XAMPP MySQL...
tasklist /FI "IMAGENAME eq mysqld.exe" | find /I "mysqld.exe" >nul
if errorlevel 1 start "XAMPP MySQL" /min "C:\xampp\mysql\bin\mysqld.exe" --defaults-file=C:\xampp\mysql\bin\my.ini --standalone

timeout /t 2 /nobreak >nul
echo [3/3] Starting Python AI Server & opening browser...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://localhost/sambhav_isl/"
python -m uvicorn server_ws:app --host 0.0.0.0 --port 8765
pause
