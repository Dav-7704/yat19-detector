@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "source=test_pages"
if "%~1"=="" goto setup
if "%~1"=="1" goto setup
if "%~1"=="2" goto setup
set "source=%~f1"
shift /1

:setup
cd /d "%~dp0" || exit /b 1

if not exist ".venv\Scripts\python.exe" (
    echo Python environment is missing. See README.md for setup.
    goto failed
)
if not exist "%source%" (
    echo Input not found: "%source%"
    goto failed
)

if "%~1"=="1" goto baseline
if "%~1"=="2" goto sensitive
echo 1 - Round 3: balanced
echo 2 - Round 3: more signature candidates
choice /c 12 /n /m "Select mode [1/2]: "
if errorlevel 2 goto sensitive
if errorlevel 1 goto baseline
exit /b 1

:baseline
set "mode=round3-balanced"
set "options=--conf 0.052 --signature-conf 0.034 --signature-max-width 0.21"
goto run

:sensitive
set "mode=round3-sensitive"
set "options=--conf 0.052 --signature-conf 0.004 --signature-max-width 0.21"

:run
set "YOLO_CONFIG_DIR=%CD%\.runtime\settings"
if not exist "%YOLO_CONFIG_DIR%" mkdir "%YOLO_CONFIG_DIR%"
for /f %%T in ('powershell.exe -NoProfile -Command "Get-Date -Format yyyyMMdd-HHmmssfff"') do set "run_id=%%T"
if not defined run_id goto failed
set "result=runs\%mode%-%run_id%"
".venv\Scripts\python.exe" detect.py --weights YAT19_round3.pt --stamp-weights YAT19_best.pt --source "%source%" --output "%result%" --imgsz 768 --device cpu --annotate --no-rect --batch 1 %options%
if errorlevel 1 goto failed

echo Results: "%CD%\%result%\annotated"
if /i "%~2"=="--no-open" exit /b 0
start "" explorer.exe "%CD%\%result%\annotated"
exit /b 0

:failed
echo Review failed. Check the message above.
if /i not "%~2"=="--no-open" pause
exit /b 1
