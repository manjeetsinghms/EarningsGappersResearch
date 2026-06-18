@echo off
setlocal

echo.
echo Russell 3000 VIX Regime Analysis
echo.
python "%~dp0scripts\r3000_vix_regime.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
