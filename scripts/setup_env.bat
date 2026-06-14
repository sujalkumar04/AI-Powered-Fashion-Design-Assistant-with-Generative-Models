@echo off
REM ============================================================
REM Environment setup for AI-Powered Fashion Design Assistant
REM Usage:
REM   scripts\setup_env.bat            (CPU-only torch)
REM   scripts\setup_env.bat cu121      (CUDA 12.1 build)
REM   scripts\setup_env.bat cu118      (CUDA 11.8 build)
REM ============================================================
setlocal enabledelayedexpansion

REM Move to project root (parent of this script's directory)
cd /d "%~dp0\.."

set "VENV_DIR=.venv"
set "CUDA_TAG=%~1"
if "%CUDA_TAG%"=="" set "CUDA_TAG=cpu"

echo ==^> Project root: %CD%
echo ==^> Torch build:  %CUDA_TAG%

where python >nul 2>nul
if errorlevel 1 (
  echo ERROR: python not found on PATH.
  exit /b 1
)
python --version

if not exist "%VENV_DIR%" (
  echo ==^> Creating virtual environment in %VENV_DIR%
  python -m venv "%VENV_DIR%"
) else (
  echo ==^> Reusing existing virtual environment %VENV_DIR%
)

call "%VENV_DIR%\Scripts\activate.bat"
if errorlevel 1 (
  echo ERROR: could not activate venv.
  exit /b 1
)

echo ==^> Upgrading pip / setuptools / wheel
python -m pip install --upgrade pip setuptools wheel

if /i "%CUDA_TAG%"=="cpu" (
  echo ==^> Installing CPU torch
  pip install torch torchvision
) else (
  echo ==^> Installing torch for %CUDA_TAG%
  pip install torch torchvision --index-url https://download.pytorch.org/whl/%CUDA_TAG%
)

echo ==^> Installing project requirements
pip install -r requirements.txt

if not exist ".env" if exist ".env.example" (
  copy ".env.example" ".env" >nul
  echo ==^> Created .env from .env.example ^(fill in your API keys^)
)

echo.
echo ============================================================
echo  Setup complete.
echo  Activate with:  %VENV_DIR%\Scripts\activate
echo  Run API with:   uvicorn api.main:app --reload
echo ============================================================
endlocal
