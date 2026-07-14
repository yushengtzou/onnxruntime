"""Phase 3 -- run a GR00T backbone module through ONNX Runtime on the Orin.

Loads a feed dict from a .npz (keys = ONNX input names, values = numpy arrays --
dump these from GR00T's PyTorch backbone on a sample trajectory), runs the session
with the TRT->CUDA->CPU chain, and writes the outputs to a .npz.

Use --dump-subgraphs / --detailed-log the first time to see which nodes ran on TRT
vs fell back to CUDA -- that split is the mechanism that makes the backbone run on
Orin where raw TRT can't.

Example:
  python run_backbone_ort.py --model llm.opt.onnx --inputs llm_feed.npz \
      --outputs llm_out.npz --precision fp16 --dump-subgraphs
"""

from __future__ import annotations

import argparse

import numpy as np

from ort_backbone import SessionConfig, TrtOptions, build_session, report_partitioning


def load_feed(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def make_config(args) -> SessionConfig:
    trt = TrtOptions(
        fp16=(args.precision == "fp16"),
        bf16=(args.precision == "bf16"),
        engine_cache_path=args.engine_cache,
        profile_min_shapes=args.profile_min,
        profile_opt_shapes=args.profile_opt,
        profile_max_shapes=args.profile_max,
        ep_context_file_path=args.ep_context,
        dump_subgraphs=args.dump_subgraphs,
        detailed_build_log=args.detailed_log,
    )
    return SessionConfig(
        device_id=args.device_id,
        trt=trt,
        use_tensorrt=not args.no_tensorrt,
        use_cuda=not args.no_cuda,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", required=True, help=".npz feed dict (input_name -> array).")
    ap.add_argument("--outputs", default="", help="Optional .npz path to write outputs.")
    ap.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--engine-cache", default="./trt_engine_cache")
    ap.add_argument("--ep-context", default="", help="Dump an EP-context model here.")
    ap.add_argument("--profile-min", default="")
    ap.add_argument("--profile-opt", default="")
    ap.add_argument("--profile-max", default="")
    ap.add_argument("--no-tensorrt", action="store_true", help="CUDA-only (A/B baseline).")
    ap.add_argument("--no-cuda", action="store_true")
    ap.add_argument("--dump-subgraphs", action="store_true")
    ap.add_argument("--detailed-log", action="store_true")
    args = ap.parse_args()

    cfg = make_config(args)
    sess = build_session(args.model, cfg)
    report_partitioning(sess)

    feed = load_feed(args.inputs)
    out_names = [o.name for o in sess.get_outputs()]
    outs = sess.run(out_names, feed)

    for name, arr in zip(out_names, outs):
        print(f"[run] {name}: shape={arr.shape} dtype={arr.dtype}")

    if args.outputs:
        np.savez(args.outputs, **{n: a for n, a in zip(out_names, outs)})
        print(f"[run] wrote {args.outputs}")


if __name__ == "__main__":
    main()
