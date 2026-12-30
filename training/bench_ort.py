"""Single-thread ONNX Runtime latency benchmark (plugin-identical session options).

Run with the ORT Python 3.12 runtime:
  PYTHONPATH=D:/tmp/ort-py312 "/d/soft/Pymss Studio/python-runtime/python.exe" \
    research/singtech/frame/bench_ort.py --onnx path/to/tech_recognition.onnx --iters 120
"""
import argparse
import json
import time

import numpy as np
import onnxruntime as ort


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--onnx', required=True)
    ap.add_argument('--iters', type=int, default=120)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--ref', default='')
    ap.add_argument('--out', default='')
    args = ap.parse_args()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(args.onnx, sess_options=so,
                                providers=['CPUExecutionProvider'])
    ins = sess.get_inputs()
    feeds = {}
    for i in ins:
        shape = [d if isinstance(d, int) and d > 0 else (282 if k == 0 else 1)
                 for k, d in enumerate(i.shape)]
        if i.name == 'mel':
            feeds[i.name] = np.random.randn(*shape).astype(np.float32) * 1.5 - 2.5
        elif i.name == 'f0_hz':
            feeds[i.name] = np.random.uniform(100, 500, shape).astype(np.float32)
        elif i.name == 'note_feat':
            feeds[i.name] = np.random.uniform(0, 1, shape).astype(np.float32)
        else:
            feeds[i.name] = np.zeros(shape, dtype=np.float32)
    for _ in range(args.warmup):
        sess.run(None, feeds)
    ts = []
    for _ in range(args.iters):
        t = time.perf_counter()
        sess.run(None, feeds)
        ts.append((time.perf_counter() - t) * 1000.0)
    ts = np.asarray(ts)
    shapes = {i.name: list(i.shape) for i in ins}
    res = {
        'onnx': args.onnx,
        'inputs': shapes,
        'outputs': {o.name: list(o.shape) for o in sess.get_outputs()},
        'iters': args.iters,
        'median_ms': round(float(np.median(ts)), 3),
        'mean_ms': round(float(np.mean(ts)), 3),
        'p95_ms': round(float(np.percentile(ts, 95)), 3),
        'p99_ms': round(float(np.percentile(ts, 99)), 3),
        'min_ms': round(float(np.min(ts)), 3),
        'max_ms': round(float(np.max(ts)), 3),
    }
    print(json.dumps(res, indent=2))
    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(res, f, indent=2)


if __name__ == '__main__':
    main()
