@echo off
cd /d "%~dp0"
py -3.12 -m venv venv || py -3.11 -m venv venv
if not exist venv\Scripts\python.exe goto brak
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt || goto blad
echo.
echo GOTOWE. Uruchom teraz plik uruchom.bat
pause
exit /b 0
:brak
echo Nie znaleziono Pythona 3.12 ani 3.11. Zainstaluj 3.12 64-bit z python.org
pause
exit /b 1
:blad
echo Instalacja nie powiodla sie. Skopiuj tekst bledu powyzej.
pause
exit /b 1
