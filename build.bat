@echo off
rem Double-click to build; "build.bat install" also installs on a USB-connected Quest.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build.ps1" %*
echo.
echo This window closes in 60 seconds. Logs: Logs\build.log
timeout /t 60
