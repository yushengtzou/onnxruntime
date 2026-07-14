"""Shared ONNX Runtime session builder for the GR00T-N1.7 backbone on AGX Orin.

Encodes the provider chain and TensorRT-EP options from the approved plan:

    [TensorrtExecutionProvider  -> CUDAExecutionProvider -> CPUExecutionProvider]

The chain is the whole point of using ORT here: on Orin (JetPack 6.x / TRT 10.3)
raw monolithic TensorRT cannot build the Qwen3-VL backbone engine, so NVIDIA's
pipeline leaves the backbone in PyTorch eager. ORT's TRT EP *partitions* the graph
-- it runs the TRT-supported subgraphs on engines and falls the unsupported
remainder back to the CUDA EP (then CPU), so the backbone runs accelerated instead
of failing the build.

Precision is conservative FP16/BF16. On TRT < 11 (JetPack 6 ships 10.x) the EP
honors `trt_fp16_enable` / `trt_bf16_enable` via setFlag (verified in
onnxruntime/core/providers/tensorrt/tensorrt_execution_provider_info.cc).

Stock ONNX Runtime only -- no source changes required.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import onnxruntime as ort


@dataclass
class TrtOptions:
    """TensorRT-EP options. Keys verified against tensorrt_execution_provider_info.cc."""

    # Precision (conservative). Pick exactly one of fp16/bf16; leave both False for FP32.
    fp16: bool = True
    bf16: bool = False

    # Engine + timing caches: avoid rebuilding engines every process start.
    engine_cache_enable: bool = True
    engine_cache_path: str = "./trt_engine_cache"
    timing_cache_enable: bool = True
    timing_cache_path: str = "./trt_timing_cache"

    # Builder effort (0-5, default 3 in ORT).
    builder_optimization_level: int = 3

    # Dynamic-shape optimization profiles. Format is ORT's shape-string, e.g.
    #   "input_ids:1x1,pixel_values:1x3x224x224"
    # Fill these from the shapes NVIDIA's exporter records from sample trajectories.
    profile_min_shapes: str = ""
    profile_opt_shapes: str = ""
    profile_max_shapes: str = ""

    # EP-context model: embed the prebuilt engine inside an ONNX wrapper so the robot
    # loads a ready engine with zero build latency. Set a path to enable dumping.
    ep_context_file_path: str = ""
    ep_context_embed_mode: int = 1

    # Diagnostics: dump subgraphs + verbose build log to see TRT vs CUDA-fallback split.
    dump_subgraphs: bool = False
    detailed_build_log: bool = False

    def to_provider_options(self) -> dict:
        opts: dict[str, object] = {
            "trt_fp16_enable": self.fp16,
            "trt_bf16_enable": self.bf16,
            "trt_engine_cache_enable": self.engine_cache_enable,
            "trt_timing_cache_enable": self.timing_cache_enable,
            "trt_builder_optimization_level": self.builder_optimization_level,
            "trt_dump_subgraphs": self.dump_subgraphs,
            "trt_detailed_build_log": self.detailed_build_log,
        }
        if self.engine_cache_enable:
            os.makedirs(self.engine_cache_path, exist_ok=True)
            opts["trt_engine_cache_path"] = self.engine_cache_path
        if self.timing_cache_enable:
            opts["trt_timing_cache_path"] = self.timing_cache_path
        if self.profile_min_shapes:
            opts["trt_profile_min_shapes"] = self.profile_min_shapes
        if self.profile_opt_shapes:
            opts["trt_profile_opt_shapes"] = self.profile_opt_shapes
        if self.profile_max_shapes:
            opts["trt_profile_max_shapes"] = self.profile_max_shapes
        if self.ep_context_file_path:
            opts["trt_ep_context_file_path"] = self.ep_context_file_path
            opts["trt_ep_context_embed_mode"] = self.ep_context_embed_mode
        return opts


@dataclass
class SessionConfig:
    device_id: int = 0
    trt: TrtOptions = field(default_factory=TrtOptions)
    # Set False to isolate/measure the CUDA-only path (no TRT), or to A/B the EPs.
    use_tensorrt: bool = True
    use_cuda: bool = True
    intra_op_num_threads: int = 0  # 0 = ORT default


def build_providers(cfg: SessionConfig) -> list:
    providers: list = []
    if cfg.use_tensorrt:
        providers.append(("TensorrtExecutionProvider", cfg.trt.to_provider_options()))
    if cfg.use_cuda:
        providers.append(("CUDAExecutionProvider", {"device_id": cfg.device_id}))
    providers.append("CPUExecutionProvider")
    return providers


def build_session(model_path: str, cfg: SessionConfig | None = None) -> ort.InferenceSession:
    """Create an InferenceSession for one backbone module (ViT / LLM / VL-selfattn)."""
    cfg = cfg or SessionConfig()

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if cfg.intra_op_num_threads:
        so.intra_op_num_threads = cfg.intra_op_num_threads

    providers = build_providers(cfg)
    sess = ort.InferenceSession(model_path, sess_options=so, providers=providers)

    active = sess.get_providers()
    print(f"[ort_backbone] {os.path.basename(model_path)} -> providers active: {active}")
    if cfg.use_tensorrt and "TensorrtExecutionProvider" not in active:
        print(
            "[ort_backbone] WARNING: TensorRT EP not active. Falling back to CUDA/CPU. "
            "Check that ORT was built with --use_tensorrt and TRT libs are on the path."
        )
    return sess


def report_partitioning(sess: ort.InferenceSession) -> None:
    """Print how the graph was split across EPs (needs trt_dump_subgraphs / verbose log
    for full node-level detail; this reports the coarse active-provider view)."""
    print("[ort_backbone] active providers (priority order):", sess.get_providers())
