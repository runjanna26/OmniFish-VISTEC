@echo off
rem Double-click to open the OmniFish tail GUI (Windows). Needs: pip install -r requirements.txt
cd /d "%~dp0"
python -m omnifish %*
if errorlevel 1 pause
