@echo off
setlocal

echo.
echo S&P 100 Earnings Gappers Database Builder
echo.

set ARGS=
:parse
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto parse

:run
if "%ARGS%"=="" (
    echo Running full S&P 100 build (with resume)...
) else (
    echo Running with args:%ARGS%
)
echo.
python "%~dp0scripts\earnings_gappers_db.py" %ARGS%
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
