@echo off
setlocal

echo.
echo ======================================================================
echo   Russell 3000 Earnings Gap Analysis - FULL PIPELINE
echo ======================================================================
echo.

set ARGS=
:parse
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto parse

:run
if "%ARGS%"=="" (
    echo Running full pipeline...
) else (
    echo Running with args:%ARGS%
)
echo.
python "%~dp0scripts\r3000_run_all.py" %ARGS%
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
