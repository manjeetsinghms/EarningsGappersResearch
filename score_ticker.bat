@echo off
setlocal

if "%~1"=="" (
    set /p TICKER="Enter ticker: "
) else (
    set TICKER=%~1
)

if "%TICKER%"=="" (
    echo No ticker provided.
    exit /b 1
)

echo.
echo Running Earnings Quality Scorer for %TICKER%...
echo.
python "%~dp0scripts\earnings_scorer.py" %TICKER%
echo.
pause
