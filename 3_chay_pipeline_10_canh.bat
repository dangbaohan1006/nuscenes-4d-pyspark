@echo off
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (echo Hay chay 1_cai_dat.bat truoc & pause & exit /b 1)
echo Chay pipeline tu du lieu goc cua 10 canh. Ket qua nam trong thu muc ket_qua
for %%n in (02_silver 03_gold 03b_eda 04_ml 05_radar) do (
  echo === %%n
  .venv\Scripts\python.exe -X utf8 run_notebook.py %%n.ipynb --set N_SCENES=10 --out ket_qua\%%n_10.ipynb
  if errorlevel 1 (echo [LOI] %%n dung giua chung & if not defined KHONG_CHO pause & exit /b 1)
)
echo Xong ca nam notebook.
if not defined KHONG_CHO pause
exit /b 0
