@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Hay chay 1_cai_dat.bat truoc & pause & exit /b 1)
echo Dang chay demo tren 150 canh validation, mat vai phut...
.venv\Scripts\python.exe -X utf8 run_notebook.py 00_demo.ipynb --out ket_qua\00_demo.ipynb
if errorlevel 1 (echo [LOI] Demo dung giua chung, xem dong loi o tren & if not defined KHONG_CHO pause & exit /b 1)
if not defined KHONG_CHO start "" ket_qua\00_demo.html
exit /b 0
