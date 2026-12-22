@echo off
setlocal
cd /d "%~dp0"

title FinTrace Investigator

echo.
echo ==========================================
echo           FinTrace Investigator
echo ==========================================
echo.

if not exist ".venv\Scripts\python.exe" goto missing_env

set "PY=.venv\Scripts\python.exe"

echo Provjera aplikacije...

"%PY%" app\check_ready.py
if errorlevel 1 goto fail

echo.
echo Pokretanje aplikacije...
echo.

"%PY%" app\app.py
if errorlevel 1 goto fail

exit /b 0

:missing_env
echo Virtualno okruzenje nije pronadjeno.
echo Prvo pokreni install.bat.
pause
exit /b 1

:fail
echo.
echo Aplikacija se nije mogla pokrenuti.
echo Provjeri prethodno prikazane poruke.
pause
exit /b 1