@echo off
setlocal

echo.
echo Russell 3000 Summary Slide Generator
echo.
python "%~dp0scripts\r3000_create_slide.py"
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
