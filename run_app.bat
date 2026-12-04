@echo off
setlocal
cd /d "%~dp0"

rem Optional: run_app.bat cpu  -> force CPU-only mode
if /I "%~1"=="cpu" set "CUDA_VISIBLE_DEVICES=-1"

if not exist ".venv\Scripts\python.exe" (
    echo [AgeVision] Python environment not found.
    echo.
    echo Create it first from this folder:
    echo   python -m venv .venv
    echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
    echo   .venv\Scripts\python.exe -m pip install -e .
    echo.
    pause
    exit /b 1
)

echo [AgeVision] Starting the Streamlit demo...
echo [AgeVision] URL: http://localhost:8501
echo [AgeVision] Press Ctrl+C in this window to stop.
echo.

".venv\Scripts\python.exe" -m streamlit run "app\streamlit_app.py" ^
    --server.port 8501 ^
    --server.address 127.0.0.1 ^
    --server.headless false ^
    --browser.gatherUsageStats false

set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [AgeVision] Streamlit stopped with exit code %EXIT_CODE%.
    pause
)

endlocal & exit /b %EXIT_CODE%
