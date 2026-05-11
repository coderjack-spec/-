
@echo off
echo ======================================
echo Sand and Gravel Intelligent Detection System
echo ======================================
echo.

cd /d "%~dp0"

if not exist "venv" (
    echo Creating virtual environment...
    python -m venv venv
    echo Virtual environment created!
)

echo Activating virtual environment...
call venv\Scripts\activate.bat

echo Checking dependencies...
pip install -r requirements.txt -q

echo.
echo ======================================
echo Starting server...
echo Server URL: http://localhost:8000
echo Press Ctrl+C to stop server
echo ======================================
echo.

uvicorn app:app --host 0.0.0.0 --port 8000 --reload

pause
