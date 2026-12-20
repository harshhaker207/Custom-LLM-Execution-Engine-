@echo off
cd /d "%~dp0"
title Local MoE Studio (SemiApp Backup)
python semiapp.py %*
if errorlevel 1 (
    echo.
    echo [Error] SemiApp exited with an error.
    pause
)
