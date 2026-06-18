@echo off
setlocal

echo.
echo Russell 3000 Day 0 (Earnings Reaction Day) Analysis
echo Day 0 = same day for AM, next day for PM
echo.
python "%~dp0scripts\r3000_day0_analysis.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
