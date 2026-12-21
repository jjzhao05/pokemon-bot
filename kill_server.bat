@echo off
setlocal enabledelayedexpansion

set PORT=8000
set FOUND=0

for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":%PORT% " ^| findstr "LISTENING"') do (
    echo Killing process %%P listening on port %PORT%...
    taskkill /PID %%P /F >nul 2>nul
    set FOUND=1
)

if "!FOUND!"=="0" (
    echo Nothing found listening on port %PORT%.
) else (
    echo Done - port %PORT% is free.
)

pause
