@echo off
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  python -m venv .venv
) else (
  py -3 -m venv .venv
)
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto fail
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
echo Kurulum tamamlandi. BASLAT.bat dosyasini calistirin.
pause
exit /b 0
:fail
echo Kurulum basarisiz. Python 3.10-3.13 ve internet baglantisini kontrol edin.
pause
exit /b 1
