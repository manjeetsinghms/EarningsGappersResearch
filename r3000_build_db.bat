@echo off
setlocal

echo.
echo Russell 3000 Earnings Gappers Database Builder
echo.

set ARGS=
:parse
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto parse

:run
if "%ARGS%"=="" (
    echo Running full R3000 build (with resume)...
) else (
    echo Running with args:%ARGS%
)
echo.
python "%~dp0scripts\r3000_gappers.py" %ARGS%
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
