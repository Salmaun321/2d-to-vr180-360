@echo off
rem Arraste um ou mais videos sobre este arquivo.
rem FLUX.1 Fill: 1a vez exige aceitar a licenca no Hugging Face e fazer login (veja o README).
cd /d "%~dp0"
call .venv\Scripts\activate.bat
:loop
if "%~1"=="" goto :fim
python -m vrconv "%~1" --mode 180 --outpaint flux
shift
goto :loop
:fim
pause
