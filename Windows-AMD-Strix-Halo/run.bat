@echo off
setlocal
cd /d "%~dp0"
set "VENV=.venv\Scripts\python.exe"
if not exist "%VENV%" (
  echo Creating Python 3.12 virtual environment...
  py -3.12 -m venv .venv
  if errorlevel 1 goto python_error
)
"%VENV%" -c "import fastapi, uvicorn, paddle, paddleocr, pypdfium2" >nul 2>&1
if errorlevel 1 (
  echo Installing requirements offline from packages\ ...
  dir /b packages\*.whl >nul 2>&1
  if errorlevel 1 goto wheels_error
  "%VENV%" -m pip install --no-index --find-links "%CD%\packages" -r requirements-offline.txt
  if errorlevel 1 goto install_error
)
set PADDLEOCR_DEFAULT_DEVICE=cpu
set PADDLEOCR_DEFAULT_ENGINE=llama-server
"%VENV%" app.py
if errorlevel 1 goto app_error
goto end
:python_error
echo Could not create the environment. Install Python 3.12 for Windows first.
goto failed
:wheels_error
echo No .whl files found in packages\. Copy the full Windows Python 3.12 wheelhouse here.
goto failed
:install_error
echo Offline installation failed. Check wheel OS/architecture/Python compatibility.
goto failed
:app_error
echo The app stopped. Check the terminal output and outputs folder.
goto failed
:failed
pause
:end
endlocal
