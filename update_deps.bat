@echo off
rem Atualiza as dependencias depois de baixar uma versao nova do projeto.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
pip install -r requirements.txt
pause
