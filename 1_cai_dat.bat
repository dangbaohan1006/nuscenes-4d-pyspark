@echo off
setlocal
cd /d "%~dp0"
echo === Cai dat moi truong cho demo nuScenes 4D ===
where java >nul 2>nul
if errorlevel 1 if not defined JAVA_HOME goto khong_java
set "PY="
py -3.13 -c "1" >nul 2>nul && set "PY=py -3.13"
if not defined PY py -3.12 -c "1" >nul 2>nul && set "PY=py -3.12"
if not defined PY python -c "import sys; sys.exit(sys.version_info[:2] not in ((3,12),(3,13)))" >nul 2>nul && set "PY=python"
if not defined PY goto khong_python
if not exist .venv\Scripts\python.exe %PY% -m venv .venv
if errorlevel 1 goto loi
set LAN=0
:cai
set /a LAN+=1
.venv\Scripts\python.exe -m pip install --disable-pip-version-check --retries 10 --timeout 60 -r requirements.txt
if not errorlevel 1 goto cai_xong
if %LAN% GEQ 3 goto loi
echo Mang chap chon, thu lai lan %LAN%...
goto cai
:cai_xong
.venv\Scripts\python.exe -X utf8 kiem_tra.py
if errorlevel 1 goto loi
echo.
echo Xong. Chay tiep 2_chay_demo.bat
if not defined KHONG_CHO pause
exit /b 0
:khong_java
echo [LOI] Chua co Java. Mo PowerShell va chay lenh nay, roi mo lai cua so:
echo     winget install EclipseAdoptium.Temurin.17.JDK
goto het
:khong_python
echo [LOI] Chua co Python 3.12 hoac 3.13. Mo PowerShell va chay:
echo     winget install Python.Python.3.13
goto het
:loi
echo [LOI] Cai dat chua xong. Xem dong loi o tren va muc "Loi thuong gap" trong HUONG_DAN.md
:het
if not defined KHONG_CHO pause
exit /b 1
