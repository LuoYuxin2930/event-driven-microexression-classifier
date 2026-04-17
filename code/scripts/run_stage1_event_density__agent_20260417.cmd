@echo off
setlocal
set PYTHONUTF8=1
set MPLBACKEND=Agg
"C:\Users\win11\miniconda3\envs\minima\python.exe" "D:\path2\preprocess\event_density.py" %*
