@echo off
rem Installs Builds\WaterBambooViewer.apk on a USB-connected Quest (developer mode) and launches it.
set "ADB=C:\Program Files\Unity\Hub\Editor\6000.6.9f1\Editor\Data\PlaybackEngines\AndroidPlayer\SDK\platform-tools\adb.exe"
if not exist "%ADB%" (echo adb.exe not found: %ADB% & pause & exit /b 1)
if not exist "%~dp0Builds\WaterBambooViewer.apk" (echo Builds\WaterBambooViewer.apk not found - run build.bat first. & pause & exit /b 1)
echo Connected devices:
"%ADB%" devices
"%ADB%" install -r "%~dp0Builds\WaterBambooViewer.apk"
if errorlevel 1 (echo Install failed. & pause & exit /b 1)
"%ADB%" shell am start -n com.waterbamboo.viewerquest/com.unity3d.player.UnityPlayerGameActivity
echo Done.
pause
