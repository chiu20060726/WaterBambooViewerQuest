@echo off
rem Shows what the app prints on a USB-connected Quest (developer mode) while it runs.
rem The screen shows the app's own lines; everything Unity prints goes to Logs\quest-log.txt.
rem Close this window to stop.
set "ADB=C:\Program Files\Unity\Hub\Editor\6000.6.9f1\Editor\Data\PlaybackEngines\AndroidPlayer\SDK\platform-tools\adb.exe"
set "OUT=%~dp0Logs\quest-log.txt"
if not exist "%ADB%" (echo adb.exe not found: %ADB% & pause & exit /b 1)
if not exist "%~dp0Logs" mkdir "%~dp0Logs"
echo Connected devices:
"%ADB%" devices
echo If the list above is empty, connect the headset and allow USB debugging inside it.
"%ADB%" logcat -c
if exist "%OUT%" del "%OUT%"
echo.
echo Listening. Start the app on the headset. Close this window to stop.
echo.
powershell -NoProfile -Command "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; & $env:ADB logcat -v time -s Unity | ForEach-Object { Add-Content -LiteralPath $env:OUT -Value $_ -Encoding UTF8; if ($_ -match 'HandGestureTrigger: |WaterBambooViewer: ') { $_ } }"
pause
