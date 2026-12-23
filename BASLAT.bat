@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Once KURULUM.bat dosyasini calistirin.
  pause
  exit /b 1
)
echo Tarayicinizdan http://127.0.0.1:8000 adresini acin.
".venv\Scripts\python.exe" app.py
pause
