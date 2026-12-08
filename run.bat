@echo off
setlocal
cd /d "%~dp0"

if not exist "%~dp0.venv\Scripts\python.exe" (
    echo Creating Python environment...
    py -3.13 -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo Could not create the Python environment.
        pause
        exit /b 1
    )
)
set "PYTHON=%~dp0.venv\Scripts\python.exe"

"%PYTHON%" -c "import fastapi, uvicorn, pandas, sklearn, joblib; assert sklearn.__version__ == '1.6.1'" >nul 2>&1
if errorlevel 1 (
    echo Installing project dependencies...
    "%PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Dependency installation failed.
        pause
        exit /b 1
    )
)

echo Starting Weather Visibility Prediction...
echo Open http://127.0.0.1:8001 in your browser.
"%PYTHON%" -m uvicorn main:app --host 127.0.0.1 --port 8001
pause
