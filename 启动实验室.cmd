@echo off
setlocal
cd /d "%~dp0"
echo TireTire - press Ctrl+C to stop.
python -m cord_debond.platform --port 0 --open-browser
if errorlevel 1 (
    echo Please check Python 3.11+ and NumPy 2.0+.
    pause
)
