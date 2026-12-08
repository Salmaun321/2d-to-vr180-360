# 2d-to-vr180-360 — arquivo de contexto

Use este arquivo para retomar o trabalho sem o histórico da conversa.
Repositório: `Salmaun321/2d-to-vr180-360` (branch `main`). Projeto irmão: `Salmaun321/depth3d` (streamer em tempo real C++/CUDA para o Pico 4).

## 1. O que é

Conversor **offline** de vídeo 2D para **VR180 SBS** ou **VR360 TB**, em Python/PyTorch.
- **PC do usuário:** Windows 11, RTX 4090, i5-13600KF. Usuário fala português do Brasil; console sem acentos, docs com acentos.
- **Headset:** Pico 4.

## 2. Pipeline (`vrconv/pipeline.py`)

1. **Cenas** (`scenes.py`): miniaturas 64x36 cinza, corte = histograma + diferença de imagem. Cache em `scenes.json`.
2. **Profundidade** (`depth.py`): Video Depth Anything (repo em `third_party/`), por cena, blocos de 96 frames com 16 sobrepostos e alinhamento afim entre blocos. Nos cortes, o alinhamento recomeça. Cache em memmap `depth.npy` float16 (N, dh, 512).
   - **Normalização:** percentis 2–98 por cena (fixos na cena, sem "respirar") e `--depth-curve`.
   - **Upsample:** guiado pela cor, porte do `kUpsample` do depth3d.
3. **Fundos SD** (`outpaint.py`, só `--outpaint sd`): SDXL inpainting (diffusers) em ~1,5 MP no frame do meio de cada cena, iniciado pela extensão ambiente com strength 0.99. A profundidade do fundo vem do VDA e é alinhada à do frame numa faixa junto à borda (`canvas.align_disp`).
4. **Render:**
   - **Canvas** (`canvas.py`): `Geometry.build` calcula o tamanho do canvas pela densidade que o equiretangular precisa no centro (eye_res/π px por radiano). O frame fica no centro com costura suave; a periferia é ambiente, SD ou preta.
   - **DIBR** (`stereo.py`): porte vetorizado de `kWarp`/`kFill` (z-buffer int64 com `scatter_reduce amax`, buracos pelo lado do fundo com `cummax`/`cummin`, correção do contorno escuro de 2,5 px, desfoque vertical de 5 taps).
   - **Projeção** (`projection.py`): plano → equiretangular. Fora do canvas entra o ambiente angular, que escurece com `--falloff`.
   - **Encode** (`video_io.py`): YUV feito na GPU (yuv420p ou p010le), pipe para `ffmpeg hevc_nvenc` com o áudio do original copiado.

## 3. Convenções de estéreo

- `s = 0.5 * max_disp * (d - conv)`; olho esquerdo em `x + s`, direito em `x - s` (paralaxe cruzada para o que está perto).
- Em VR, `conv = 0`: o mais distante fica no infinito (disparidade 0). Valores maiores geram divergência.
- `max_disp = divergence% * largura do frame no canvas`.

## 4. Arquivos

- `vrconv/config.py`: dataclass `Config` + argparse (todas as opções e padrões).
- `install.bat`, `convert_vr180.bat`, `convert_vr180_sd.bat`, `convert_vr360.bat`, `preview_10s.bat`: CRLF via `.gitattributes`.
- `tools/download_models.py`: checkpoints vitl/vits do Hugging Face.
- `tests/`: CPU. `test_e2e.py` usa VDA falso + libx265.
- `.github/workflows/tests.yml`: pytest na CPU.

## 5. Ambiente de desenvolvimento

Linux sem GPU: só os testes de CPU rodam aqui. Nunca foi executado numa GPU real; o primeiro teste no PC do usuário deve ser com `preview_10s.bat`.

## 6. Ideias ainda não feitas

- TensorRT para o VDA (o depth3d já tem export ONNX e build de engine para o DA V2).
- Kernels CUDA/Triton para o DIBR, se o render ficar lento.
- Fundo SD reprojetado pelo movimento de câmera (homografia por optical flow) em vez de fundo parado.
- Batch de frames no render; decodificação direto para a GPU (PyNvVideoCodec) para tirar o pipe da entrada.
- Injeção de metadados esféricos (sv3d/st3d) no MP4.
