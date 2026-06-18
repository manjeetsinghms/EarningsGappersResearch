@echo off
setlocal

echo.
echo Russell 3000 Open-to-Close vs Close-to-Close Analysis
echo.
python "%~dp0scripts\r3000_o2c_vs_c2c.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
