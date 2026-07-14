"""Phase 2 -- preprocess & optimize a GR00T backbone ONNX graph with ORT tooling.

Pipeline per module:
  1. quant_pre_process  (symbolic shape inference + ONNX optimizer + cleanup)
  2. transformers.optimizer.optimize_model  (Attention/LayerNorm/RoPE fusions)
       - LLM (Qwen3-VL decoder)        -> model_type="qwen3"
       - ViT vision encoder            -> model_type="vit"  (try "clip" if it fits better)
  3. optional FP16 cast (only if BF16 through the TRT EP misbehaves)

ORT already ships optimizer support for exactly these families -- MODEL_TYPES in
onnxruntime/python/tools/transformers/optimizer.py includes "qwen3", "vit", "clip".

Run on an x86 box (where the full NVIDIA export succeeds), then copy the optimized
graphs to the Orin. Stock ONNX Runtime only.

Example:
  python optimize_backbone_onnx.py --input llm.onnx  --output llm.opt.onnx  \
      --model-type qwen3 --num-heads 16 --hidden-size 2048
  python optimize_backbone_onnx.py --input vit.onnx  --output vit.opt.onnx  \
      --model-type vit --fp16
"""

from __future__ import annotations

import argparse
import os
import tempfile

from onnxruntime.quantization.shape_inference import quant_pre_process
from onnxruntime.transformers.optimizer import optimize_model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", required=True, help="Input backbone ONNX (from NVIDIA export).")
    ap.add_argument("--output", required=True, help="Optimized ONNX output path.")
    ap.add_argument(
        "--model-type",
        required=True,
        choices=["qwen3", "vit", "clip", "bert", "gpt2"],
        help="Backbone family. LLM=qwen3, vision encoder=vit (or clip).",
    )
    ap.add_argument("--num-heads", type=int, default=0, help="Attention heads (0 = let ORT infer).")
    ap.add_argument("--hidden-size", type=int, default=0, help="Hidden size (0 = let ORT infer).")
    ap.add_argument("--opt-level", type=int, default=None, help="ORT opt level override.")
    ap.add_argument("--fp16", action="store_true", help="Cast to FP16 (keeps I/O types).")
    ap.add_argument(
        "--skip-pre-process",
        action="store_true",
        help="Skip quant_pre_process (use if it errors on dynamic-shape graphs).",
    )
    ap.add_argument(
        "--external-data",
        action="store_true",
        help="Save weights as external data (needed for >2GB graphs like the LLM).",
    )
    args = ap.parse_args()

    src = args.input
    tmp_pre = None
    if not args.skip_pre_process:
        tmp_pre = tempfile.NamedTemporaryFile(suffix=".onnx", delete=False).name
        print(f"[optimize] quant_pre_process: {src} -> {tmp_pre}")
        # symbolic shape inference is important for transformer graphs with dynamic dims.
        quant_pre_process(
            input_model=src,
            output_model_path=tmp_pre,
            skip_optimization=False,
            skip_onnx_shape=False,
            skip_symbolic_shape=False,
        )
        src = tmp_pre

    print(f"[optimize] optimize_model(model_type={args.model_type}) on {src}")
    opt = optimize_model(
        src,
        model_type=args.model_type,
        num_heads=args.num_heads,
        hidden_size=args.hidden_size,
        opt_level=args.opt_level,
        use_gpu=True,
    )

    if args.fp16:
        print("[optimize] converting to FP16 (keep_io_types=True)")
        opt.convert_float_to_float16(keep_io_types=True)

    # get_fused_operator_statistics exists on BertOnnxModel and subclasses (qwen3->Gpt2,
    # vit->Bert); fall back to the base operator histogram otherwise.
    if hasattr(opt, "get_fused_operator_statistics"):
        fused = opt.get_fused_operator_statistics()
        if fused:
            print("[optimize] fused op statistics:", fused)
    else:
        print("[optimize] operator statistics:", opt.get_operator_statistics())

    opt.save_model_to_file(args.output, use_external_data_format=args.external_data)
    print(f"[optimize] wrote {args.output}")

    if tmp_pre and os.path.exists(tmp_pre):
        os.unlink(tmp_pre)


if __name__ == "__main__":
    main()
