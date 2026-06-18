@echo off
setlocal

echo.
echo Russell 3000 - Fetch Day 1 to Day 5 OHLCV
echo Bullish qualifying: gap >= +5pct, positive close, volume > 2x
echo.

set ARGS=
:parse
if "%~1"=="" goto run
set ARGS=%ARGS% %1
shift
goto parse

:run
python "%~dp0scripts\r3000_fetch_day1to5.py" %ARGS%
echo.
echo Exit code: %ERRORLEVEL%
echo.
echo Press any key to close...
pause >nul
