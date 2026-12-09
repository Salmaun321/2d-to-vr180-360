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
   - **Teto de fps:** `--depth-fps 30`: em vídeo de 60 fps, calcula 1 a cada 2 frames (filtro `select` no ffmpeg) e interpola no render, sem misturar cenas (`_plan_depth`/`_raw_at`).
   - **Normalização:** percentis 2–98 por cena (fixos na cena, sem "respirar") e `--depth-curve`.
   - **Upsample:** guiado pela cor, porte do `kUpsample` do depth3d.
2b. **FOV por cena** (`fov.py`): MoGe-2 (`Ruicheng/moge-2-vitl-normal`), FOV_x = 2·atan(0,5/fx) com fx normalizado. 5 frames por cena (sem os 10% das pontas), frames escuros descartados, mediana, limitado a [40, 120]. Cache `fov.json`. `--src-fov N` fixa. Instalado com `pip --no-deps` (o `flex-gemm` é extensão compilada e a inferência não precisa dele) + `utils3d_moge` + scipy. Sem o MoGe: aviso e 90°.
3. **Periferia gerada** (`sphere.py` + `outpaint.py`, `--outpaint flux` ou `sd`): **uma passada só, no equiretangular** (meia esfera 1:1 no 180, esfera 2:1 no 360), ~0,6 MP, frame projetado com o FOV da cena. O plano de 130° em duas passadas foi removido a pedido do usuário (pesado demais).
   - **Frequência:** gerada a cada frame até `--outpaint-fps` 30 (60 fps → 1 a cada 2, misturados no render).
   - **Cadeia** (`SphereChain`): 1o frame da cena do zero; os seguintes em img2img (`--outpaint-strength` 0,5, que também corta os passos pela metade). Recomeça depois de frame escuro (< 0,06) e de mudança grande (miniatura > 0,15); frames escuros não vão para o gerador. **Bug real:** o clipe de teste começa preto, e o FLUX gerou um túnel escuro que a cadeia propagou.
   - **Em fluxo:** uma passada de decodificação; gera, salva o PNG e, a cada 48 frames, roda o VDA no bloco de periferias e alinha cada uma à disparidade do frame projetada (`align_to_frame`). FLUX e VDA ficam carregados juntos.
   - **Render** (`BgEyes`): DIBR no equiretangular da periferia (paralaxe pelo FOV da cena), cache de 3, mistura entre os vizinhos; `Projector(..., bg=...)`. Geometria (canvas, máscara, projetor) por FOV, cacheada.
4. **Render:**
   - **Canvas** (`canvas.py`): `Geometry.build` calcula o tamanho do canvas pela densidade que o equiretangular precisa no centro (eye_res/π px por radiano). O frame fica no centro com costura suave; a periferia é ambiente, SD ou preta.
   - **DIBR CUDA** (`stereo_cuda.py`): kWarp/kFill em CUDA C compilados pelo NVRTC (CuPy). `get_dibr("auto")` faz um auto-teste contra o PyTorch na 1a chamada. `tests/test_cuda_emu.py` compila o mesmo código como C++ na CPU e compara (garante a lógica sem GPU).
   - **DIBR referência** (`stereo.py`): porte vetorizado de `kWarp`/`kFill` (z-buffer int64 com `scatter_reduce amax`, buracos pelo lado do fundo com `cummax`/`cummin`, correção do contorno escuro de 2,5 px, desfoque vertical de 5 taps).
   - **Projeção** (`projection.py`): plano → equiretangular. Fora do canvas entra o ambiente angular, que escurece com `--falloff`.
   - **Encode** (`video_io.py`): YUV feito na GPU (yuv420p ou p010le), pipe para `ffmpeg hevc_nvenc` com o áudio do original copiado (sem `-shortest`, que cortava frames; no preview o áudio é cortado com `-t`).
   - **Metadados** (`spatial.py`): caixas `st3d` + `sv3d/equi` (180: limites esquerdo/direito de 25%) injetadas no MP4 depois do encode, ajustando `stco`/`co64`.
   - **depth3d:** o usuário alterou o app do Pico para tocar VR180/360; antes, `LR` + proporção 2:1 era tratado como Half-SBS.

## 3. Convenções de estéreo

- `s = 0.5 * max_disp * (d - conv)`; olho esquerdo em `x + s`, direito em `x - s` (paralaxe cruzada para o que está perto).
- Em VR, `conv = 0`: o mais distante fica no infinito (disparidade 0). Valores maiores geram divergência.
- `max_disp = divergence% * largura do frame no canvas`.

## 3b. TensorRT (`trt_vda.py`)

Troca `model.forward` do VDA por uma engine TensorRT FP16 estática (1, 32, 3, H, W), criada sob demanda na 1a janela: export ONNX (opset 17, atenção SDPA) → build FP16 → `third_party/engines/vda_<enc>_trt<versão>_<forma>.engine`. Comparação com o PyTorch na 1a janela; erro relativo > 3% → volta ao PyTorch. O export foi validado aqui com onnxruntime (erro de 2e-6); o build e a execução TensorRT só rodam no PC do usuário.
- **NaN no TensorRT 10 (FP16 fraco):** o DINOv2-L tem ativações enormes no fluxo residual, e as somas em FP16 estouravam (frames 64–96 do clipe de teste saíram NaN; a 1a janela passou na verificação). Correção: camadas ELEMENTWISE/NORMALIZATION/SOFTMAX/REDUCE/UNARY de tipo float ficam em FP32 (`OBEY_PRECISION_CONSTRAINTS`), só MatMul/Conv em FP16; toda saída com NaN/inf é refeita no PyTorch (3 vezes → TRT desligado); engines com sufixo `_v2`. `VDA.infer` troca NaN restante pela mediana (`_finite`), e um cache de profundidade com NaN é recalculado.
- **`CUDA error: device not ready`:** o TensorRT no stream padrão deixa `cudaErrorNotReady` como último erro do runtime, e o PyTorch o acusa na operação seguinte. Correção: `TRTRunner` usa um `torch.cuda.Stream` próprio e `clear_cuda_error()` chama `cudaGetLastError` via ctypes (`torch/lib/cudart64_12.dll`).
- **TensorRT 11.5** falha no build com `Assertion !stronglyTyped failed` (bug interno na fusão Conv+pointwise). O `requirements.txt` fixa `tensorrt-cu12<11`. O caminho TRT 11 (ONNX exportado sob autocast FP16, rede *strongly typed*) continua no código. No TensorRT 10: export FP32 + flag FP16.
- O export usa `_Export` (chama `type(model).forward`), porque `model.forward` da instância é o substituto TensorRT (antes dava recursão: `GLOBALS.in_onnx_export must be False`).
- O `onnxconverter-common` (float16) quebra neste grafo; não usar.
- Primeira medição no PC (PyTorch, sem TensorRT): profundidade vitl 5,7 fps (11,5 fps do vídeo de 60). Render VR180 5760x2880 com DIBR CUDA: 27,6 fps.

**Atenção do VDA:** sem xFormers, a atenção original monta a matriz inteira e estoura a VRAM (o Windows usa a RAM pelo PCIe, ~50× mais lento). `depth._patch_vda` troca por `scaled_dot_product_attention`.

## 4. Arquivos

- `vrconv/config.py`: dataclass `Config` + argparse (todas as opções e padrões).
- `install.bat`, `update_deps.bat`, `convert_vr180.bat`, `convert_vr180_sd.bat`, `convert_vr180_flux.bat`, `convert_vr360.bat`, `preview_10s.bat`: CRLF via `.gitattributes`.
- `tools/download_models.py`: checkpoints vitl/vits do Hugging Face.
- `tests/`: CPU. `test_e2e.py` usa VDA falso + libx265.
- `.github/workflows/tests.yml`: pytest na CPU.

## 5. Ambiente de desenvolvimento

Linux sem GPU: só os testes de CPU rodam aqui. Nunca foi executado numa GPU real; o primeiro teste no PC do usuário deve ser com `preview_10s.bat`.

## 6. Ideias ainda não feitas

- Legenda automática da cena (Florence-2) como prompt do FLUX.
- Suavizar a troca de FOV entre cenas (hoje o tamanho da tela muda no corte).
- Canvas e projeção também em kernel CUDA.

- Fundo SD reprojetado pelo movimento de câmera (homografia por optical flow) em vez de fundo parado.
- Batch de frames no render; decodificação direto para a GPU (PyNvVideoCodec) para tirar o pipe da entrada.
- Injeção de metadados esféricos (sv3d/st3d) no MP4.
