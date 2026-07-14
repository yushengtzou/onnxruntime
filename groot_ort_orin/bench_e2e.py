"""Phase 5 -- latency / throughput / VRAM benchmark for an ORT backbone module.

Warms up (engine build + cache), then times steady-state runs. Reports mean/p50/p90
latency, Hz, and peak GPU memory. Compare the backbone number against GR00T's Orin
baseline (~300 ms eager) and the end-to-end target vs the 173 ms dit-only path.

Use --no-tensorrt to get the CUDA-only number for an apples-to-apples A/B.

Example:
  python bench_e2e.py --model llm.opt.onnx --inputs llm_feed.npz --iters 50 --precision fp16
"""

from __future__ import annotations

import argparse
import statistics
import time

import numpy as np

from ort_backbone import SessionConfig, TrtOptions, build_session

try:
    import onnxruntime as ort

    _HAS_ORT = True
except Exception:  # pragma: no cover
    _HAS_ORT = False


def peak_gpu_mem_bytes(device_id: int) -> int | None:
    """Best-effort peak VRAM via pynvml (JetPack ships it). Returns None if unavailable."""
    try:
        import pynvml

        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(device_id)
        info = pynvml.nvmlDeviceGetMemoryInfo(h)
        pynvml.nvmlShutdown()
        return int(info.used)
    except Exception:
        return None


def load_feed(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    return {k: data[k] for k in data.files}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default="fp16")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--engine-cache", default="./trt_engine_cache")
    ap.add_argument("--no-tensorrt", action="store_true", help="CUDA-only A/B baseline.")
    args = ap.parse_args()

    if not _HAS_ORT:
        raise SystemExit("onnxruntime not importable in this environment.")

    trt = TrtOptions(
        fp16=(args.precision == "fp16"),
        bf16=(args.precision == "bf16"),
        engine_cache_path=args.engine_cache,
    )
    cfg = SessionConfig(device_id=args.device_id, trt=trt, use_tensorrt=not args.no_tensorrt)
    sess = build_session(args.model, cfg)

    feed = load_feed(args.inputs)
    out_names = [o.name for o in sess.get_outputs()]

    print(f"[bench] warmup x{args.warmup} (includes engine build on first run)...")
    for _ in range(args.warmup):
        sess.run(out_names, feed)

    mem_before = peak_gpu_mem_bytes(args.device_id)

    lat_ms: list[float] = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        sess.run(out_names, feed)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

    mem_after = peak_gpu_mem_bytes(args.device_id)

    lat_ms.sort()
    mean = statistics.mean(lat_ms)
    p50 = lat_ms[len(lat_ms) // 2]
    p90 = lat_ms[min(len(lat_ms) - 1, int(len(lat_ms) * 0.9))]

    print(f"[bench] providers: {sess.get_providers()}")
    print(f"[bench] iters={args.iters} precision={args.precision}")
    print(f"[bench] latency  mean={mean:.2f} ms  p50={p50:.2f} ms  p90={p90:.2f} ms")
    print(f"[bench] throughput ~{1000.0 / mean:.1f} Hz (this module in isolation)")
    if mem_after is not None:
        used = mem_after if mem_before is None else max(mem_before, mem_after)
        print(f"[bench] GPU mem used ~{used / (1024**3):.2f} GiB")
    else:
        print("[bench] GPU mem: pynvml unavailable (install nvidia-ml-py for VRAM reporting)")


if __name__ == "__main__":
    main()
