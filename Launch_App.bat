@echo off
cd /d "%~dp0"
title Local MoE Studio
python app.py %*
if errorlevel 1 (
    echo.
    echo [Error] Local MoE Studio exited with an error.
    pause
)
