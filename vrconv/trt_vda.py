"""Video Depth Anything em TensorRT FP16.

O VDA processa janelas fixas de 32 frames numa resolucao fixa por video, entao cabe numa
engine estatica. Na 1a vez para cada (modelo, resolucao): export ONNX -> build TensorRT
(alguns minutos para o vitl) -> engine salva em third_party/engines/. Depois, carrega direto.

Seguranca: logo depois de carregar, compara a saida da engine com a do PyTorch na 1a janela.
Se divergir (erro relativo > 3%), avisa e continua no PyTorch.
"""
from __future__ import annotations

import os
import time

import torch


_cudart = None


def clear_cuda_error():
    """Le (e zera) o ultimo erro do runtime CUDA. O TensorRT deixa um cudaErrorNotReady 'pendurado'
    (de uma consulta interna de stream) e o PyTorch o pega na proxima operacao como se fosse falha."""
    global _cudart
    if _cudart is None:
        import ctypes
        import glob
        names = []
        lib = os.path.join(os.path.dirname(torch.__file__), "lib")
        names += glob.glob(os.path.join(lib, "cudart64_*.dll")) + glob.glob(os.path.join(lib, "libcudart.so*"))
        try:
            import nvidia.cuda_runtime as ncr  # roda do pip (nvidia-cuda-runtime-cu12)
            base = os.path.dirname(ncr.__file__)
            names += glob.glob(os.path.join(base, "bin", "cudart64_*.dll")) + \
                glob.glob(os.path.join(base, "lib", "libcudart.so*"))
        except Exception:
            pass
        names += ["cudart64_12.dll", "libcudart.so.12", "libcudart.so"]
        _cudart = False
        for n in names:
            try:
                _cudart = ctypes.CDLL(n)
                break
            except OSError:
                continue
    if _cudart:
        _cudart.cudaGetLastError()


def available() -> bool:
    try:
        import tensorrt  # noqa: F401
        return torch.cuda.is_available()
    except Exception:
        return False


class TRTRunner:
    def __init__(self, engine_path: str):
        import tensorrt as trt
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("engine invalida (versao do TensorRT mudou? apague o arquivo)")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        self.in_shape = tuple(self.engine.get_tensor_shape(self.inp))
        self.out_shape = tuple(self.engine.get_tensor_shape(self.out))
        dt = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        self.in_dtype = dt[self.engine.get_tensor_dtype(self.inp)]
        self.out_dtype = dt[self.engine.get_tensor_dtype(self.out)]
        self.stream = torch.cuda.Stream()   # stream proprio: o stream padrao forca sincronizacoes no TensorRT

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.in_dtype).contiguous()
        assert tuple(x.shape) == self.in_shape, f"engine {self.in_shape} != entrada {tuple(x.shape)}"
        y = torch.empty(self.out_shape, device=x.device, dtype=self.out_dtype)
        cur = torch.cuda.current_stream()
        self.stream.wait_stream(cur)
        self.ctx.set_tensor_address(self.inp, x.data_ptr())
        self.ctx.set_tensor_address(self.out, y.data_ptr())
        ok = self.ctx.execute_async_v3(self.stream.cuda_stream)
        x.record_stream(self.stream)
        y.record_stream(self.stream)
        cur.wait_stream(self.stream)
        clear_cuda_error()
        if not ok:
            raise RuntimeError("execucao TensorRT falhou")
        return y.float()


class _Export(torch.nn.Module):
    """Chama o forward ORIGINAL da classe: model.forward da instancia e o substituto TensorRT."""

    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, x):
        return type(self.m).forward(self.m, x)


def build_engine(model, x: torch.Tensor, onnx_path: str, engine_path: str, workspace_gb: int = 8):
    import warnings

    import tensorrt as trt
    t0 = time.time()
    # TensorRT 10: rede FP32 + flag FP16 (o TensorRT escolhe a precisao por camada).
    # TensorRT 11+: a flag FP16 nao existe mais (rede "strongly typed"): a precisao vem do ONNX,
    # que entao e exportado com autocast FP16 (FP16 nas multiplicacoes, FP32 em LayerNorm/Softmax),
    # a mesma precisao mista que o VDA usa no PyTorch.
    weak = hasattr(trt.BuilderFlag, "FP16")
    shape = tuple(int(v) for v in x.shape)
    print(f"      TensorRT {trt.__version__}: exportando ONNX {shape} (1a vez, alguns minutos)...")
    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with torch.autocast("cuda", dtype=torch.float16, enabled=not weak):
            torch.onnx.export(_Export(model), x.float(), onnx_path, input_names=["frames"],
                              output_names=["depth"], opset_version=17, dynamo=False)
    torch.cuda.empty_cache()
    print("      TensorRT: gerando engine FP16...")
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 0
    if not weak and hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
        flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(onnx_path):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX invalido para o TensorRT:\n{errs}")
    cfg = builder.create_builder_config()
    if weak:
        cfg.set_flag(trt.BuilderFlag.FP16)
        # O DINOv2-L tem ativacoes enormes no fluxo residual: em FP16 as somas estouram (inf -> NaN).
        # Mantem somas/normalizacoes/softmax/reducoes em FP32 (como o autocast do PyTorch);
        # so as multiplicacoes de matriz e convolucoes ficam em FP16.
        keep = {trt.LayerType.ELEMENTWISE, trt.LayerType.NORMALIZATION, trt.LayerType.SOFTMAX,
                trt.LayerType.REDUCE, trt.LayerType.UNARY}
        n = 0
        for i in range(network.num_layers):
            layer = network.get_layer(i)
            if layer.type not in keep or layer.num_outputs == 0:
                continue
            if layer.get_output(0).dtype not in (trt.float32, trt.float16):   # ops de forma (int) ficam como estao
                continue
            layer.precision = trt.float32
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.float32)
            n += 1
        cfg.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        print(f"      TensorRT: {n} camadas mantidas em FP32 (somas/normalizacoes)")
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb << 30)
    ser = builder.build_serialized_network(network, cfg)
    if ser is None:
        raise RuntimeError("build da engine falhou")
    with open(engine_path, "wb") as f:
        f.write(ser)
    for p in (onnx_path, onnx_path + ".data"):
        try:
            os.remove(p)
        except OSError:
            pass
    print(f"      TensorRT: engine pronta em {time.time() - t0:.0f} s -> {engine_path}")


def attach(model, engine_dir: str, tag: str, check_tol: float = 0.03):
    """Troca model.forward por uma versao TensorRT criada sob demanda (na 1a janela)."""
    torch_forward = model.forward
    state = {"runner": None, "failed": False}

    def forward(x):
        if state["failed"]:
            return torch_forward(x)
        if state["runner"] is None:
            try:
                os.makedirs(engine_dir, exist_ok=True)
                shape = "x".join(str(int(v)) for v in x.shape[1:])
                eng = os.path.join(engine_dir, f"vda_{tag}_{shape}.engine")
                if not os.path.isfile(eng):
                    build_engine(model, x, eng[:-7] + ".onnx", eng)
                runner = TRTRunner(eng)
                with torch.autocast("cuda", enabled=False):
                    ref = torch_forward(x.float()).float()
                out = runner(x)
                if not torch.isfinite(out).all():
                    raise RuntimeError("engine gerou NaN/inf")
                err = ((out - ref).abs().mean() / (ref.abs().mean() + 1e-6)).item()
                if not err < check_tol:
                    raise RuntimeError(f"saida diverge do PyTorch (erro relativo {err:.3f})")
                print(f"      TensorRT FP16 ativo (erro relativo vs PyTorch: {err:.4f})")
                state["runner"] = runner
                return out
            except Exception as e:
                clear_cuda_error()
                print(f"AVISO: TensorRT indisponivel, usando PyTorch. Motivo: {str(e).splitlines()[0]}")
                state["failed"] = True
                torch.cuda.empty_cache()
                return torch_forward(x)
        out = state["runner"](x)
        if not torch.isfinite(out).all():   # estouro numerico nesta janela: refaz no PyTorch
            state["bad"] = state.get("bad", 0) + 1
            if state["bad"] >= 3:
                print("AVISO: TensorRT gerou valores invalidos 3 vezes; desligado, seguindo no PyTorch.")
                state["failed"] = True
            return torch_forward(x)
        return out

    model.forward = forward
