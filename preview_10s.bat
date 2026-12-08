@echo off
rem Arraste um ou mais videos sobre este arquivo.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
:loop
if "%~1"=="" goto :fim
python -m vrconv "%~1" --mode 180 --max-frames 300
shift
goto :loop
:fim
pause
