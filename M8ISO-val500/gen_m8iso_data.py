#!/usr/bin/env python3
"""Host-side: build m7 inputs + FP32 m8 reference outputs for the 500 val images.
Writes fp16 chunks of 100 images: m7_in_XX.npy, m8_ref_XX.npy (N,256,20,20).
Run: python gen_m8iso_data.py FRONT_ONNX M8_BASE_FP32_ONNX IMAGES_DIR IMAGE_SET_TXT OUTDIR
"""
import sys
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image

front, base, imgdir, imgset, out = sys.argv[1:6]
files = [l.strip() for l in Path(imgset).read_text().splitlines() if l.strip()]
sf = ort.InferenceSession(front, providers=["CPUExecutionProvider"])
sb = ort.InferenceSession(base, providers=["CPUExecutionProvider"])
Path(out).mkdir(parents=True, exist_ok=True)
CH = 100
for c in range(0, len(files), CH):
    xin, xref = [], []
    for fn in files[c:c + CH]:
        im = np.asarray(Image.open(Path(imgdir) / fn).convert("RGB"), dtype=np.float32) / 255.0
        x = np.ascontiguousarray(im.transpose(2, 0, 1))[None]
        m7 = sf.run(None, {"input_0": x})[0]
        m8 = sb.run(None, {"input_0": m7})[0]
        xin.append(m7[0].astype(np.float16)); xref.append(m8[0].astype(np.float16))
    np.save(Path(out) / f"m7_in_{c // CH:02d}.npy", np.stack(xin))
    np.save(Path(out) / f"m8_ref_{c // CH:02d}.npy", np.stack(xref))
    print("chunk", c // CH, "done", flush=True)
