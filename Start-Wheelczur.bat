@echo off
cd /d "%~dp0"
if not exist "web_app.py" (
    echo Please extract the entire ZIP first, then run START_HERE.bat from the extracted folder.
    pause
    exit /b 1
)
where py >nul 2>nul
if %errorlevel% equ 0 (
    py -3 web_app.py
) else (
    python web_app.py
)
pause
