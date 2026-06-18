@echo off
setlocal

echo.
echo Russell 3000 Follow-Through Analysis (Long + Short)
echo.
python "%~dp0scripts\r3000_followthrough.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
