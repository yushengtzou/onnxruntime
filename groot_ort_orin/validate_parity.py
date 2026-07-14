"""Phase 5 -- numerical parity of the ORT backbone vs the PyTorch reference.

Compares two .npz output dumps (produced by run_backbone_ort.py and by GR00T's
PyTorch backbone on the same input). FP16/BF16 should be near-lossless: expect
per-tensor cosine similarity >= ~0.999. This is the first gate before task-level eval.

Example:
  python validate_parity.py --ref llm_out_pytorch.npz --test llm_out.npz --min-cos 0.999
"""

from __future__ import annotations

import argparse
import sys

import numpy as np


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.astype(np.float64).ravel()
    b = b.astype(np.float64).ravel()
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    if denom == 0.0:
        return 1.0 if np.array_equal(a, b) else 0.0
    return float(np.dot(a, b) / denom)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True, help="Reference outputs (.npz), e.g. PyTorch.")
    ap.add_argument("--test", required=True, help="Test outputs (.npz), e.g. ORT.")
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--max-rel", type=float, default=1e-2, help="Max allowed relative L2 error.")
    args = ap.parse_args()

    ref = np.load(args.ref, allow_pickle=True)
    test = np.load(args.test, allow_pickle=True)

    keys = sorted(set(ref.files) & set(test.files))
    missing = sorted(set(ref.files) ^ set(test.files))
    if missing:
        print(f"[parity] WARNING: keys not in both files: {missing}")
    if not keys:
        print("[parity] ERROR: no common output keys to compare.")
        sys.exit(2)

    ok = True
    for k in keys:
        r, t = ref[k], test[k]
        if r.shape != t.shape:
            print(f"[parity] {k}: SHAPE MISMATCH ref={r.shape} test={t.shape}")
            ok = False
            continue
        cos = cosine(r, t)
        rel = float(
            np.linalg.norm(t.astype(np.float64) - r.astype(np.float64))
            / (np.linalg.norm(r.astype(np.float64)) + 1e-12)
        )
        max_abs = float(np.max(np.abs(t.astype(np.float64) - r.astype(np.float64))))
        status = "OK" if (cos >= args.min_cos and rel <= args.max_rel) else "FAIL"
        if status == "FAIL":
            ok = False
        print(f"[parity] {k}: cos={cos:.6f} relL2={rel:.4e} maxabs={max_abs:.4e} -> {status}")

    print("[parity] RESULT:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
