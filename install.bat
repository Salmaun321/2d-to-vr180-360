@echo off
rem Instala tudo numa venv local (.venv). Precisa de Python 3.11/3.12, git e ffmpeg no PATH.
cd /d "%~dp0"
where ffmpeg >nul 2>nul || (echo ffmpeg nao encontrado. Rode: winget install Gyan.FFmpeg & pause & exit /b 1)
if not exist .venv (py -3.12 -m venv .venv || python -m venv .venv)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :err
pip install -r requirements.txt || goto :err
if not exist third_party mkdir third_party
if not exist third_party\Video-Depth-Anything git clone --depth 1 https://github.com/DepthAnything/Video-Depth-Anything third_party\Video-Depth-Anything || goto :err
python tools\download_models.py || goto :err
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
echo.
echo Instalado. Arraste um video sobre convert_vr180.bat
pause
exit /b 0
:err
echo FALHOU. Veja a mensagem acima.
pause
exit /b 1
