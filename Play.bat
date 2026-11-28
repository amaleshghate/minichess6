@echo off
title MiniChess6
cd /d "%~dp0"
call :findpy
if not defined PY goto :nopy
"%PY%" play.py %*
pause
exit /b

:findpy
for %%P in ("%USERPROFILE%\anaconda3\python.exe" "%USERPROFILE%\miniconda3\python.exe" "%ProgramData%\anaconda3\python.exe" "%LOCALAPPDATA%\anaconda3\python.exe" "%ProgramData%\miniconda3\python.exe") do if exist %%P if not defined PY set "PY=%%~P"
if not defined PY for /f "delims=" %%P in ('where python 2^>nul ^| findstr /v /i "WindowsApps"') do if not defined PY set "PY=%%P"
exit /b

:nopy
echo Python 3 was not found. Install Anaconda or Python from python.org, then run this file again.
pause
exit /b
