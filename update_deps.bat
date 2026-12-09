@echo off
rem Atualiza as dependencias depois de baixar uma versao nova do projeto.
cd /d "%~dp0"
call .venv\Scripts\activate.bat
pip install -r requirements.txt || goto :err
rem MoGe-2 (FOV por cena): sem dependencias opcionais (o flex-gemm precisa compilar e nao e usado)
pip install --no-deps "moge @ git+https://github.com/microsoft/MoGe.git" || goto :err
pip install scipy "utils3d_moge @ git+https://github.com/EasternJournalist/utils3d-moge.git@62f09d58509485564e24d5d9f6aac9ee9ebc0c37" || goto :err
echo Dependencias atualizadas.
pause
exit /b 0
:err
echo FALHOU. Veja a mensagem acima.
pause
exit /b 1
