@echo off
cd /d "%~dp0"
echo ============================================
echo  AI Outdoor Security Video Analyzer
echo ============================================
echo.

rem Reuse the existing Python 3.10 + CUDA PyTorch environment
py -3.10 -c "import torch; print('Python OK'); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU mode')" 2>nul
if errorlevel 1 (
  echo.
  echo Python 3.10 or PyTorch was not found.
  echo Install Python 3.10 and a CUDA-enabled PyTorch build first.
  echo See README.md for setup instructions.
  pause
  exit /b 1
)

echo.
echo Installing / updating dependencies...
py -3.10 -m pip install -r requirements.txt
if errorlevel 1 (
  echo Dependency installation failed.
  pause
  exit /b 1
)

echo.
echo Verifying models...
py -3.10 verify_setup.py
if errorlevel 1 (
  echo Setup verification reported problems.
  pause
  exit /b 1
)

echo.
echo Launching application...
py -3.10 main.py
if errorlevel 1 (
  echo Application exited with an error.
  pause
  exit /b 1
)
