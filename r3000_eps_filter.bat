@echo off
setlocal

echo.
echo Russell 3000 EPS Beat/Miss Filter Analysis
echo Compares gap-up + EPS beat vs all gap-ups
echo Compares gap-down + EPS miss vs all gap-downs
echo.
python "%~dp0scripts\r3000_eps_filter.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
