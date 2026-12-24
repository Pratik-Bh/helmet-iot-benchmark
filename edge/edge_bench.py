#!/usr/bin/env python3
# Latency benchmark of the paper's ONNX models on a small edge device (Raspberry Pi / Jetson CPU).
import os, sys, glob, time, json, platform, resource, subprocess, csv
import numpy as np, cv2, onnxruntime as ort
IMGSZ = 640
HERE = os.path.dirname(os.path.abspath(__file__))
imgs = sorted(glob.glob(os.path.join(HERE, 'images', '*')))[:100]
models = sorted(glob.glob(os.path.join(HERE, 'onnx', '*.onnx')))
def letterbox(img, size=IMGSZ):
    h, w = img.shape[:2]; r = min(size/h, size/w); nh, nw = int(round(h*r)), int(round(w*r))
    c = np.full((size, size, 3), 114, np.uint8); t, l = (size-nh)//2, (size-nw)//2
    c[t:t+nh, l:l+nw] = cv2.resize(img, (nw, nh)); return c
def prep(img, size=IMGSZ): return (letterbox(img, size)[:, :, ::-1].transpose(2, 0, 1).astype(np.float32)/255.0)[None]
def cpu_temp():
    for p in ('/sys/class/thermal/thermal_zone0/temp',):
        try: return float(open(p).read())/1000.0
        except Exception: pass
    return None
def model_name():
    for p in ('/proc/device-tree/model', '/proc/cpuinfo'):
        try:
            t = open(p, errors='ignore').read()
            if p.endswith('model'): return t.strip('\x00\n ')
            for l in t.splitlines():
                if l.lower().startswith(('model name', 'hardware')): return l.split(':')[1].strip()
        except Exception: pass
    return platform.machine()
print('device:', model_name(), '| python', platform.python_version(), '| onnxruntime', ort.__version__, '| cores', os.cpu_count())
raw = [cv2.imread(f) for f in imgs]; cache = {}
rows = []
for th in (1, 2, 4):
    if th > (os.cpu_count() or 1): continue
    for m in models:
        so = ort.SessionOptions(); so.intra_op_num_threads = th; so.inter_op_num_threads = 1
        sess = ort.InferenceSession(m, so, providers=['CPUExecutionProvider']); inp = sess.get_inputs()[0].name
        sz = int(sess.get_inputs()[0].shape[2]); xs = cache.setdefault(sz, [prep(i, sz) for i in raw])
        for i in range(10): sess.run(None, {inp: xs[i % len(xs)]})
        t = []; temp0 = cpu_temp()
        for i in range(100):
            t0 = time.perf_counter(); sess.run(None, {inp: xs[i % len(xs)]}); t.append((time.perf_counter()-t0)*1e3)
        rows.append(dict(device=model_name(), model=os.path.basename(m), threads=th, lat_med_ms=round(float(np.median(t)), 1), lat_p95_ms=round(float(np.percentile(t, 95)), 1),
                         temp_start_C=temp0, temp_end_C=cpu_temp(), peak_rss_MB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 0)))
        print(rows[-1])
# preprocessing overhead on this device (single thread, 640x640 frames)
cv2.setNumThreads(1); small = [letterbox(i) for i in raw[:50]]
def timeit(fn):
    t0 = time.perf_counter(); [fn(s) for s in small]; return round((time.perf_counter()-t0)/len(small)*1e3, 1)
def clahe(img):
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB)); l = cv2.createCLAHE(2.0, (8, 8)).apply(l); return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
pre = dict(bilateral=timeit(lambda x: cv2.bilateralFilter(x, 5, 30, 5)), clahe=timeit(clahe))
rows.append(dict(device=model_name(), model='preprocessing_ms_per_frame', threads=1, lat_med_ms=json.dumps(pre)))
with open(os.path.join(HERE, 'edge_latency.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r})); w.writeheader(); w.writerows(rows)
print('saved edge_latency.csv  -> upload it back')
