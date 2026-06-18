@echo off
setlocal

echo.
echo Russell 3000 ATR Stop Strategy (Long + Short)
echo.
python "%~dp0scripts\r3000_atr_stop.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
