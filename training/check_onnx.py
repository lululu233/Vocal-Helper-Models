"""Verify ONNX parity vs PyTorch reference (from export_onnx.py npz) and benchmark latency.

Run with the ORT Python 3.12 runtime:
  PYTHONPATH=D:/tmp/ort-py312 "/d/soft/Pymss Studio/python-runtime/python.exe" \
    research/singtech/frame/check_onnx.py --onnx .../tech_recognition.onnx \
    --ref .../onnx_ref_inputs.npz --out .../onnx_check.json
"""
import argparse
import json
import os
import time

import numpy as np
import onnxruntime as ort


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--ref', required=True)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.onnx, sess_options=so,
                                providers=['CPUExecutionProvider'])
    ref = np.load(args.ref)
    feeds = {}
    for i in sess.get_inputs():
        key = {'mel': 'mel', 'f0_hz': 'f0', 'note_feat': 'note_feat'}.get(i.name, i.name)
        if key not in ref.files:
            raise SystemExit(f'missing ref key {key} for input {i.name}')
        feeds[i.name] = ref[key].astype(np.float32)
    out_name = sess.get_outputs()[0].name
    out = sess.run(None, feeds)[0]
    ref_probs = ref['probs'].astype(np.float32)
    max_diff = float(np.max(np.abs(out - ref_probs)))
    mean_diff = float(np.mean(np.abs(out - ref_probs)))
    for _ in range(20):
        sess.run(None, feeds)
    ts = []
    for _ in range(args.iters):
        t = time.perf_counter()
        sess.run(None, feeds)
        ts.append((time.perf_counter() - t) * 1000.0)
    ts = np.asarray(ts)
    res = {
        'onnx': args.onnx,
        'onnx_size': os.path.getsize(args.onnx),
        'inputs': {i.name: list(i.shape) for i in sess.get_inputs()},
        'outputs': {o.name: list(o.shape) for o in sess.get_outputs()},
        'parity_max_abs_diff': max_diff,
        'parity_mean_abs_diff': mean_diff,
        'parity_pass_1e-5': bool(max_diff <= 1e-5),
        'ort_version': ort.__version__,
        'median_ms': round(float(np.median(ts)), 3),
        'mean_ms': round(float(np.mean(ts)), 3),
        'p95_ms': round(float(np.percentile(ts, 95)), 3),
        'p99_ms': round(float(np.percentile(ts, 99)), 3),
        'min_ms': round(float(np.min(ts)), 3),
        'iters': args.iters,
    }
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)


if __name__ == '__main__':
    main()
