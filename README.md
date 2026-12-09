# 2D → VR180 / VR360

Converte vídeos 2D comuns em vídeo **estéreo VR180** (lado a lado) ou **VR360** (em cima/embaixo), offline, otimizado para **Windows 11 + RTX 4090**.

```
vídeo 2D ─► cortes de cena ─► Video Depth Anything (por cena, em blocos alinhados) ─► cache de profundidade
        ─► canvas ampliado (frame no centro + periferia: ambiente ou SDXL por cena)
        ─► DIBR com z-buffer (porte do depth3d) ─► projeção equiretangular ─► NVENC HEVC
```

O DIBR é o mesmo algoritmo do [depth3d](https://github.com/Salmaun321/depth3d) (`kWarp`/`kFill`), portado para PyTorch: z-buffer por chave profundidade|deslocamento, amostragem sub-pixel, oclusões preenchidas pelo lado do fundo com desfoque vertical e correção do contorno escuro. O upsample guiado da profundidade é o `kUpsample`.

## Instalação

Pré-requisitos: **Python 3.12**, **git** e **ffmpeg** com NVENC no PATH (`winget install Gyan.FFmpeg`).

```
install.bat
```

O script cria `.venv`, instala PyTorch CUDA 12.8, clona o Video-Depth-Anything em `third_party/` e baixa os checkpoints Large e Small.

## Uso

Arraste o vídeo sobre um dos `.bat`:

| Arquivo | O que faz |
|---|---|
| `preview_10s.bat` | VR180, só os primeiros 300 frames: use para calibrar |
| `convert_vr180.bat` | VR180 5760x2880, periferia ambiente (sem IA) |
| `convert_vr180_sd.bat` | VR180 com periferia gerada pelo SDXL (um fundo por cena) |
| `convert_vr180_flux.bat` | VR180 com a periferia inteira gerada pelo **FLUX.1 Fill** (melhor qualidade) |
| `convert_vr360.bat` | VR360 4096x4096 em cima/embaixo (experimental) |

Ou pela linha de comando:

```
.venv\Scripts\activate
python -m vrconv filme.mkv --mode 180 --divergence 3 --src-fov 90 --canvas-fov 130
```

A saída se chama `filme_180_LR.mp4` / `filme_360_TB.mp4`. DeoVR, HereSphere, Skybox e o player do Pico reconhecem o formato pelo nome. Em `.mkv` também é gravado `stereo_mode`.

### Opções principais

| Opção | Padrão | Efeito |
|---|---|---|
| `--mode 180\|360` | 180 | Formato de saída |
| `--eye-res` | 2880 | Altura por olho. 180: 2×N × N; 360: 2N × 2N |
| `--src-fov` | auto | FOV horizontal da câmera. `auto` estima um valor por cena com o MoGe-2; um número fixa para o vídeo todo |
| `--fov-min` / `--fov-max` | 40 / 120 | Limites do FOV estimado (evita "telas" minúsculas em teleobjetivas) |
| `--canvas-fov` | 130 | Só no modo ambiente: até onde vão as bordas esticadas |
| `--outpaint none\|ambient\|sd\|flux` | ambient | Periferia preta, ambiente (só bordas esticadas e desfocadas, sem IA), SDXL ou FLUX.1 Fill |
| `--prompt` | | Descreve o cenário para ajudar o SD/FLUX (ex.: "show ao vivo, palco com luzes") |
| `--outpaint-mp` | 0.6 | Megapixels do equiretangular gerado (768x768 no 180). Mais = mais detalhe, mais lento |
| `--outpaint-fps` | 30 | Periferia gerada a cada frame até esse fps (24/30 fps: todo frame; 60 fps: 1 a cada 2) |
| `--outpaint-strength` | 0.5 | Quanto cada frame da periferia muda em relação ao anterior. Menor = mais estável e mais rápido |
| `--flux-steps` / `--flux-quant` | 20 / nf4 | Passos do FLUX / quantização (nf4 cabe na 4090) |
| `--no-trt` | | Profundidade em PyTorch puro, sem TensorRT |
| `--dibr auto\|cuda\|torch` | auto | DIBR em kernel CUDA ou PyTorch |
| `--divergence` | 3.0 | Força 3D: paralaxe máxima em % da largura do frame |
| `--convergence` | 0.0 | 0 = fundo no infinito. Em VR, deixe 0 (valores >0 jogam o fundo "além do infinito" e cansam a vista) |
| `--depth-curve` | 1.0 | <1 realça o fundo, >1 realça o primeiro plano |
| `--encoder vits\|vitl` | vitl | Modelo de profundidade |
| `--10bit` | | HEVC Main10 |
| `--cq` / `--maxrate` | 20 / 150 | Qualidade NVENC (menor cq = melhor) / teto em Mbps |
| `--max-frames N` | | Renderiza só os N primeiros frames |
| `--sd-lightning` | | LoRA SDXL-Lightning (8 passos); experimental com o modelo de inpainting |
| `--sd-prompt` | | Descreve o cenário para ajudar o SD |
| `--sd-max-scene N` | 0 | Gera um fundo novo a cada N frames em cenas longas |

## FLUX.1 Fill (outpaint de alta qualidade)

O FLUX.1 Fill [dev] tem acesso restrito no Hugging Face. Uma vez só:

1. Aceite a licença em https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev (é não comercial).
2. Crie um token de leitura em https://huggingface.co/settings/tokens.
3. Rode `.venv\Scripts\hf auth login` e cole o token.

O primeiro uso baixa ~30 GB. O transformer roda em NF4, e o T5 reveza com ele na GPU (offload), então cabe nos 24 GB.

**Como a periferia é gerada (SD e FLUX):** direto no equiretangular, cobrindo a meia esfera inteira (ou a esfera no 360), com o frame projetado no centro no tamanho do FOV estimado. É gerada a cada frame (até 30 fps). O primeiro frame da cena sai do zero; os seguintes partem do anterior em img2img (`--outpaint-strength 0.5`), o que dá continuidade e roda só metade dos passos. Frames quase pretos não vão para o gerador, e a cadeia recomeça depois de fades e mudanças bruscas. A periferia também ganha profundidade e passa pelo DIBR.

**Custo:** é a parte mais pesada. Um clipe de 4 min a 60 fps tem ~7.200 frames de periferia. Meça no preview (o console mostra "s por frame de periferia") e, se precisar, use `--outpaint-mp 0.4`, `--flux-steps 12` ou `--outpaint-fps 15`.

## FOV por cena (MoGe-2)

Com `--src-fov auto` (padrão), o MoGe-2 (Microsoft) estima o FOV horizontal da câmera em 5 frames de cada cena, descartando frames escuros, e usa a mediana, limitada entre `--fov-min` e `--fov-max`. O resultado fica em `fov.json` no cache e é impresso no console. Com isso, o tamanho da "tela" no VR e a geometria da periferia seguem a lente real de cada plano. Para um tamanho fixo, use `--src-fov 90`.

## Aceleração

- **TensorRT FP16 no Video Depth Anything:** na primeira vez para cada resolução, exporta para ONNX e gera a engine em `third_party/engines/` (alguns minutos para o vitl). Depois é carregada direto. Antes de usar, a engine é comparada com o PyTorch; se divergir mais de 3%, o programa avisa e continua no PyTorch.
- **DIBR em kernel CUDA:** o algoritmo do `kWarp`/`kFill` do depth3d, compilado em tempo de execução pelo NVRTC (via CuPy, sem precisar de Visual Studio). Na primeira chamada é comparado com a versão PyTorch; se divergir, usa o PyTorch.

Depois de baixar uma versão nova do projeto, rode `update_deps.bat`.

## Cache: ajustar sem recalcular

Tudo fica em `filme_180_LR.vrcache/`:

- `scenes.json`: cortes de cena;
- `depth.npy`: profundidade de todos os frames (float16, 512 px de largura). Um filme de 2 h ocupa ~50 GB; use `--depth-width 384` para ~28 GB;
- `bg/`: fundos do SD/FLUX e suas profundidades (um conjunto por modelo e parâmetros).

Mudou força 3D, FOV, resolução, outpaint ou 180/360? Só o render roda de novo. Para reaproveitar o cache com outro nome de saída, use `--cache pasta`.

## Desempenho esperado (4090, 1080p → VR180 5760x2880)

- **Profundidade** (passada única, Large): da ordem de dezenas de fps. A Small é ~3× mais rápida.
- **Render:** limitado pelo DIBR + projeção em ~4K de canvas e pelo pipe para o ffmpeg. Tipicamente perto do tempo real ou um pouco abaixo.
- **SD:** ~2–4 s por cena (20 passos, ~1,5 MP). Um filme com 1.500 cenas leva ~1 h a mais.

Os números reais dependem do vídeo; rode `preview_10s.bat` e veja o fps no fim.

## Limitações

- **Periferia em baixa resolução:** é gerada em ~0,6 MP e ampliada, então fica mais suave que o centro, de propósito.
- **VR360:** sem outpaint, a parte de trás é só uma luz ambiente escura. Com SD/FLUX ela é inventada pelo gerador.
- **Metadados esféricos:** só pelo nome do arquivo (e `stereo_mode` no MKV). Para o YouTube, injete com o Spatial Media Metadata Injector.
- **VFR:** vídeos com taxa de quadros variável são convertidos para a taxa média.

## Testes

```
python -m pytest -q tests
```

Rodam na CPU (inclusive um teste ponta a ponta com VDA falso e libx265). O CI roda os mesmos testes.
