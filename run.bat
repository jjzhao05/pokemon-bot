@echo off
setlocal enabledelayedexpansion

set SCRIPT_DIR=%~dp0
set SHOWDOWN_DIR=%SCRIPT_DIR%pokemon-showdown

where node >nul 2>nul
if errorlevel 1 (
    echo Node.js is required but was not found on PATH.
    echo Install it from https://nodejs.org then re-run this script.
    pause
    exit /b 1
)

where git >nul 2>nul
if errorlevel 1 (
    echo Git is required but was not found on PATH.
    echo Install it from https://git-scm.com then re-run this script.
    pause
    exit /b 1
)

where python >nul 2>nul
if errorlevel 1 (
    echo Python is required but was not found on PATH.
    echo Install it from https://python.org then re-run this script.
    pause
    exit /b 1
)

if not exist "%SHOWDOWN_DIR%" (
    echo Cloning pokemon-showdown into "%SHOWDOWN_DIR%"...
    git clone https://github.com/smogon/pokemon-showdown.git "%SHOWDOWN_DIR%"
    if errorlevel 1 (
        echo Failed to clone pokemon-showdown.
        pause
        exit /b 1
    )
)

if not exist "%SHOWDOWN_DIR%\node_modules" (
    echo Installing pokemon-showdown dependencies - first run only, this can take a few minutes...
    pushd "%SHOWDOWN_DIR%"
    call npm install
    popd
)

if not exist "%SHOWDOWN_DIR%\config\config.js" (
    if exist "%SHOWDOWN_DIR%\config\config-example.js" (
        copy "%SHOWDOWN_DIR%\config\config-example.js" "%SHOWDOWN_DIR%\config\config.js" >nul
    )
)

for /f "tokens=5" %%P in ('netstat -ano ^| findstr ":8000 " ^| findstr "LISTENING"') do (
    echo Port 8000 is already in use - freeing it up...
    taskkill /PID %%P /F >nul 2>nul
)

echo Starting local Showdown server on port 8000 in a new window...
start "Pokemon Showdown Server (close this window when you're done)" cmd /k "cd /d "%SHOWDOWN_DIR%" && node pokemon-showdown start --no-security 8000"

echo Waiting a few seconds for the server to come up...
timeout /t 6 /nobreak >nul

cd /d "%SCRIPT_DIR%"

python -c "import poke_env, torch, gymnasium" >nul 2>nul
if errorlevel 1 (
    echo Installing Python dependencies - poke-env, torch, gymnasium, numpy...
    pip install poke-env torch gymnasium numpy
)

python -c "import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if errorlevel 1 (
    echo WARNING: PyTorch cannot see a CUDA GPU - training will fall back to CPU.
    echo For GPU support install a CUDA build of torch: https://pytorch.org/get-started/locally/
)

echo.
echo Starting training. Close this window or press Ctrl+C to stop.
echo The Showdown server is running in its own window - close that separately when you're done.
echo.
python train.py %*

echo.
echo Training stopped.
pause
