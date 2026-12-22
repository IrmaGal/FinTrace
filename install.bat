@echo off
setlocal
cd /d "%~dp0"

title FinTrace - Instalacija

echo.
echo ==========================================
echo          FinTrace - Instalacija
echo ==========================================
echo.

if exist ".venv\Scripts\python.exe" goto dependencies

echo Kreiranje virtualnog okruzenja...

where py >nul 2>nul
if errorlevel 1 goto use_python

py -3.11 -m venv .venv
if errorlevel 1 goto fail
goto dependencies

:use_python
python -c "import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)"
if errorlevel 1 goto python_missing

python -m venv .venv
if errorlevel 1 goto fail

:dependencies
set "PY=.venv\Scripts\python.exe"

echo.
echo Instalacija potrebnih biblioteka...

"%PY%" -m pip install -r requirements-app.txt
if errorlevel 1 goto fail

echo.
echo Instalacija PyTorch CPU verzije...

"%PY%" -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto fail

"%PY%" -m pip check
if errorlevel 1 goto fail

echo.
echo Provjera aplikacije...

"%PY%" app\check_ready.py
if errorlevel 1 goto fail

echo.
echo ==========================================
echo       Instalacija uspjesno zavrsena
echo ==========================================
echo.
echo Za pokretanje aplikacije otvori start.bat.
pause
exit /b 0

:python_missing
echo.
echo Potreban je Python 3.11.
echo Instaliraj Python 3.11 i pokreni ovaj fajl ponovo.
pause
exit /b 1

:fail
echo.
echo Instalacija ili provjera nije uspjesno zavrsena.
echo Provjeri prethodno prikazane poruke.
pause
exit /b 1