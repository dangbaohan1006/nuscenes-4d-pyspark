@echo off
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Hay chay 1_cai_dat.bat truoc & pause & exit /b 1)
.venv\Scripts\python.exe -m jupyter lab
