# GR00T-N1.7 backbone on AGX Orin via ONNX Runtime — toolkit

Ready-to-run scaffolding for the approved plan: run the **Qwen3-VL 2B backbone**
(ViT + LLM + VL-self-attn) through ONNX Runtime at **FP16/BF16** on **AGX Orin
(JetPack 6.x / TRT 10.x)**, where NVIDIA's raw-TensorRT pipeline can't build the
backbone engine and falls back to PyTorch eager.

**Why ORT works here:** its TensorRT EP *partitions* the graph — TRT-supported
subgraphs run on engines, the rest falls back to CUDA → CPU automatically. So the
backbone runs accelerated instead of failing the monolithic engine build.

All scripts use **stock ONNX Runtime** — no source changes.

## Files
- `ort_backbone.py` — shared `build_session()`; encodes the `[TensorRT → CUDA → CPU]`
  chain and TRT-EP options (keys verified against
  `core/providers/tensorrt/tensorrt_execution_provider_info.cc`).
- `optimize_backbone_onnx.py` — Phase 2: `quant_pre_process` + `optimize_model`
  (`qwen3` for the LLM, `vit`/`clip` for the vision encoder) + optional FP16.
- `run_backbone_ort.py` — Phase 3: run one module; dump the TRT-vs-CUDA split.
- `validate_parity.py` — Phase 5: cosine-sim / rel-L2 vs a PyTorch reference dump.
- `bench_e2e.py` — Phase 5: latency / Hz / VRAM (use `--no-tensorrt` for a CUDA-only A/B).

## Prerequisites
1. **ORT with CUDA + TensorRT EPs on the Orin** (Phase 0). Prefer a JetPack-6 wheel;
   else build: `python tools/ci_build/build.py --build_wheel --use_cuda
   --cuda_home=/usr/local/cuda --use_tensorrt --tensorrt_home=/usr` with
   `CMAKE_CUDA_ARCHITECTURES=87`. Verify:
   `python -c "import onnxruntime as ort; print(ort.get_available_providers())"`.
2. **Backbone ONNX** (Phase 1): run Isaac-GR00T's
   `scripts/deployment/build_trt_pipeline.py --export-mode full_pipeline` on an x86
   box (full export succeeds there), copy the ViT/LLM/VL-self-attn `.onnx` to the Orin.
3. **Sample feed dumps**: from GR00T's PyTorch backbone, save each module's inputs and
   reference outputs as `.npz` (keys = ONNX input/output names).

## Workflow
```bash
# Phase 2 — optimize (run on x86, copy results to Orin)
python optimize_backbone_onnx.py --input llm.onnx --output llm.opt.onnx \
    --model-type qwen3 --num-heads 16 --hidden-size 2048 --external-data
python optimize_backbone_onnx.py --input vit.onnx --output vit.opt.onnx --model-type vit

# Phase 3 — run on Orin, inspect the TRT vs CUDA-fallback split on first build
python run_backbone_ort.py --model llm.opt.onnx --inputs llm_feed.npz \
    --outputs llm_out.npz --precision fp16 --dump-subgraphs --detailed-log

# Phase 5 — parity vs PyTorch, then benchmark
python validate_parity.py --ref llm_out_pytorch.npz --test llm_out.npz --min-cos 0.999
python bench_e2e.py --model llm.opt.onnx --inputs llm_feed.npz --precision fp16 --iters 50
python bench_e2e.py --model llm.opt.onnx --inputs llm_feed.npz --no-tensorrt   # CUDA-only A/B
```

## Acceptance gates
- `get_available_providers()` shows TensorRT + CUDA on the Orin.
- Each session builds & runs; logs show TRT subgraphs + CUDA fallback (no hard failure).
- Parity: embedding cosine-sim ≥ ~0.999 vs PyTorch.
- Latency: backbone off eager; end-to-end beats the 300 ms eager / 173 ms dit-only baseline.

## Notes / gotchas
- **BF16 vs FP16:** start with `--precision fp16`. If BF16 misbehaves through the EP,
  FP16 (via `--fp16` in the optimize step, or `--precision fp16` at run) is the safe path.
- **Dynamic shapes:** fill `--profile-min/opt/max` from the shapes NVIDIA's exporter
  records, or the LLM/ViT will rebuild engines on every new shape.
- **Robot deploy:** pass `--ep-context path.onnx` to dump an EP-context model (embedded
  prebuilt engine) so the robot loads with zero build latency.
- **First run is slow:** it builds TRT engines. The engine + timing caches make later
  runs fast; the benchmark warmup absorbs the build.
- Integration into GR00T's `standalone_inference_script.py` / `trt_model_forward.py`
  (Phase 4) is done in the Isaac-GR00T repo, feeding these ORT embeddings to the existing
  Orin DiT TRT engine — see the plan file for hook points.
