@echo off
rem Opens this project in the Unity editor (it then also shows up in Unity Hub).
set "UNITY=%UNITY_EDITOR_ROOT%\Editor\Unity.exe"
if not exist "%UNITY%" set "UNITY=C:\Program Files\Unity\Hub\Editor\6000.5.2f1\Editor\Unity.exe"
if not exist "%UNITY%" set "UNITY=C:\Program Files\Unity\Hub\Editor\6000.6.9f1\Editor\Unity.exe"
if not exist "%UNITY%" (echo Unity editor not found. & pause & exit /b 1)
if not exist "%~dp0Logs" mkdir "%~dp0Logs"
start "" "%UNITY%" -projectPath "%~dp0." -logFile "%~dp0Logs\editor.log"
