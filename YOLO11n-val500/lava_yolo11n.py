#!/usr/bin/env python3
"""Board-side helper for the YOLO11n (raw heads) COCO val500 benchmark on ARA240.

Needs only numpy + Pillow.

  prep    DATASET OUTDIR DTYPE QSCALE ZP START COUNT
  detect  LOG DATASET START COUNT DETS_JSON STATE_JSON OUT_PARAMS
  latency CSV TAG LOG [LOG ...]
  metrics DATASET DETS_JSON REPORT LATENCY_TXT MODEL_NAME

The model outputs 3 raw head tensors [1,H,W,144] (64 DFL logits + 80 class
logits) at strides 8/16/32. Decode, NMS and COCO mAP are done on the host CPU.
"""
import base64
import hashlib
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

CATS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33,
        34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
        62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
NP = 640
GRIDS = {6400: 8, 1600: 16, 400: 32}   # H*W -> stride
CH = 144


# ----------------------------------------------------------------- quant utils
def np_dtype(name):
    return {"int8": np.int8, "uint8": np.uint8, "int16": np.int16, "uint16": np.uint16,
            "float32": np.float32}[name]


def quant(x, dtype, qs, zp):
    if dtype == "float32":
        return x.astype(np.float32)
    t = np_dtype(dtype)
    info = np.iinfo(t)
    return np.clip(np.rint(x / qs + zp), info.min, info.max).astype(t)


# ------------------------------------------------------------------------ prep
def prep(dataset, outdir, dtype, qs, zp, start, count):
    from PIL import Image
    d = Path(dataset)
    files = [l.strip() for l in (d / "image_set.txt").read_text().splitlines() if l.strip()]
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("input_*.dat"):
        f.unlink()
    sel = files[start:start + count]
    for i, fn in enumerate(sel):
        im = np.asarray(Image.open(d / "images_640" / fn).convert("RGB"), dtype=np.float32) / 255.0
        x = im.transpose(2, 0, 1)  # CHW
        x = x - float(__import__("os").environ.get("IN_SHIFT", "0"))  # IN_SHIFT=0.5 for *_shift models
        x = x * float(__import__("os").environ.get("IN_SCALE", "1"))  # IN_SCALE=0.5 for *_half models
        quant(np.ascontiguousarray(x), dtype, qs, zp).tofile(out / f"input_{i:04d}.dat")
    print(f"prep: wrote {len(sel)} inputs ({dtype}, qs={qs}, zp={zp}) to {out}")


# ----------------------------------------------------------------- log parsing
def parse_params(log):
    params = {}
    with open(log, errors="replace") as fh:
        for line in fh:
            if line.startswith("=== OUTPUT_"):
                break
            m = re.match(r"^PARAM output=(\d+) (.*)$", line)
            if m:
                kv = dict(re.findall(r"(\w+)=(\S*)", m.group(2)))
                params[int(m.group(1))] = kv
    return params


def iter_outputs(log):
    """Yield (r, k, raw_bytes) for every OUTPUT block."""
    cur, buf, md5 = None, [], None
    with open(log, errors="replace") as fh:
        for line in fh:
            if cur is None:
                m = re.match(r"^=== OUTPUT_(\d+)_(\d+)_START(.*?)===", line)
                if m:
                    cur = (int(m.group(1)), int(m.group(2)))
                    mm = re.search(r"md5=(\w+)", m.group(3))
                    md5 = mm.group(1) if mm else None
                    buf = []
            else:
                if line.startswith("=== OUTPUT_") and "_END" in line:
                    raw = base64.b64decode("".join(buf))
                    if md5 and hashlib.md5(raw).hexdigest() != md5:
                        print(f"WARNING: md5 mismatch for OUTPUT_{cur[0]}_{cur[1]}")
                    yield cur[0], cur[1], raw
                    cur = None
                else:
                    buf.append(line.strip())


def out_layout(params, k, nbytes):
    """Return (dtype, stride, H, W, qs, zp) for output k from PARAM line + block size."""
    kv = params.get(k, {})
    qs = float(kv.get("qn", "1") or 1)
    zp = int(float(kv.get("offset", "0") or 0))
    signed = kv.get("signed", "1") == "1"
    for hw, s in GRIDS.items():
        for bpe in (1, 2, 4):
            if hw * CH * bpe == nbytes:
                if kv.get("float", "0") == "1" or bpe == 4:
                    dt = "float32"
                elif bpe == 2:
                    dt = "int16" if signed else "uint16"
                else:
                    dt = "int8" if signed else "uint8"
                h = NP // s
                return dt, s, h, h, qs, zp
    raise SystemExit(f"output {k}: {nbytes} bytes does not match any head size")


# ---------------------------------------------------------------- decode + NMS
def head_to_nhwc(arr, h, w, layout):
    if layout == "chw":
        return arr.reshape(CH, h, w).transpose(1, 2, 0)
    return arr.reshape(h, w, CH)


def decode(heads):
    """heads: list of (stride, [H,W,144] float32). Returns boxes xywh (N,4) in 640 px, scores (N,80)."""
    boxes, scores = [], []
    for s, r in sorted(heads, key=lambda t: t[0]):
        h, w, _ = r.shape
        r = r.reshape(h * w, CH)
        d, c = r[:, :64], r[:, 64:]
        d = d.reshape(-1, 4, 16)
        d = np.exp(d - d.max(-1, keepdims=True))
        d /= d.sum(-1, keepdims=True)
        dist = (d * np.arange(16, dtype=np.float32)).sum(-1)
        gy, gx = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
        a = np.stack([gx.ravel() + .5, gy.ravel() + .5], -1)
        x1y1, x2y2 = a - dist[:, :2], a + dist[:, 2:]
        boxes.append(np.concatenate([(x1y1 + x2y2) / 2, x2y2 - x1y1], -1) * s)
        scores.append(1 / (1 + np.exp(-c)))
    return np.concatenate(boxes, 0), np.concatenate(scores, 0)


def nms(boxes, scores, thr=0.7):
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= thr]
    return keep


def postprocess(b, s, r, l, t, conf=0.001, maxdet=300):
    idx, c = np.where(s > conf)
    sc = s[idx, c]
    if sc.size > 3000:
        top = np.argsort(-sc)[:3000]
        idx, c, sc = idx[top], c[top], sc[top]
    bb = b[idx]
    xyxy = np.stack([bb[:, 0] - bb[:, 2] / 2, bb[:, 1] - bb[:, 3] / 2,
                     bb[:, 0] + bb[:, 2] / 2, bb[:, 1] + bb[:, 3] / 2], 1)
    keep = nms(xyxy + c[:, None] * 4096.0, sc)[:maxdet]
    xyxy, sc, c = xyxy[keep], sc[keep], c[keep]
    xyxy[:, [0, 2]] = (xyxy[:, [0, 2]] - l) / r
    xyxy[:, [1, 3]] = (xyxy[:, [1, 3]] - t) / r
    return xyxy, sc, c


NA = 8400


def zoo_layout(params, k, nbytes):
    """Zoo export: out A = sigmoid scores [80,8400], out B = xywh boxes [4,8400] (640px). Returns (kind, dtype, qs, zp) or None."""
    kv = params.get(k, {})
    qs = float(kv.get("qn", "1") or 1)
    zp = int(float(kv.get("offset", "0") or 0))
    signed = kv.get("signed", "1") == "1"
    for bpe in (1, 2, 4):
        for kind, ch in (("cls", 80), ("box", 4)):
            if ch * NA * bpe == nbytes:
                if kv.get("float", "0") == "1" or bpe == 4:
                    dt = "float32"
                elif bpe == 2:
                    dt = "int16" if signed else "uint16"
                else:
                    dt = "int8" if signed else "uint8"
                return kind, dt, qs, zp
    return None


def zoo_dets(raws, params, meta, image_id):
    parts = {}
    for k, raw in raws.items():
        kind, dt, qs, zp = zoo_layout(params, k, len(raw))
        a = np.frombuffer(raw, dtype=np_dtype(dt)).astype(np.float32)
        if dt != "float32":
            a = (a - zp) * qs
        parts[kind] = a
    scores = parts["cls"].reshape(80, NA).T          # already sigmoid
    boxes = parts["box"].reshape(4, NA).T            # cx, cy, w, h in 640 px
    xyxy, scs, cls = postprocess(boxes, scores, meta["r"], meta["l"], meta["t"])
    return [{"image_id": image_id, "category_id": CATS[int(c)],
             "bbox": [float(q[0]), float(q[1]), float(q[2] - q[0]), float(q[3] - q[1])], "score": float(s)}
            for q, s, c in zip(xyxy, scs, cls)]


def image_dets(raws, params, meta, sign, layout, image_id):
    if len(raws) == 2 and all(zoo_layout(params, k, len(r)) for k, r in raws.items()):
        return zoo_dets(raws, params, meta, image_id)
    heads = []
    for k, raw in sorted(raws.items()):
        dt, s, h, w, qs, zp = out_layout(params, k, len(raw))
        a = np.frombuffer(raw, dtype=np_dtype(dt)).astype(np.float32)
        if dt != "float32":
            a = (a - sign * zp) * qs
        heads.append((s, head_to_nhwc(a, h, w, layout)))
    b, sc = decode(heads)
    xyxy, scs, cls = postprocess(b, sc, meta["r"], meta["l"], meta["t"])
    return [{"image_id": image_id, "category_id": CATS[int(c)],
             "bbox": [float(q[0]), float(q[1]), float(q[2] - q[0]), float(q[3] - q[1])], "score": float(s)}
            for q, s, c in zip(xyxy, scs, cls)]


# ------------------------------------------------------------------- COCO mAP
def _iou(d, g, crowd):
    """d,g: [n,4] xywh. crowd: bool [m]. Returns [n,m] (COCO semantics)."""
    out = np.zeros((len(d), len(g)))
    for j in range(len(g)):
        gx, gy, gw, gh = g[j]
        iw = np.clip(np.minimum(d[:, 0] + d[:, 2], gx + gw) - np.maximum(d[:, 0], gx), 0, None)
        ih = np.clip(np.minimum(d[:, 1] + d[:, 3], gy + gh) - np.maximum(d[:, 1], gy), 0, None)
        inter = iw * ih
        union = d[:, 2] * d[:, 3] if crowd[j] else d[:, 2] * d[:, 3] + gw * gh - inter
        out[:, j] = inter / np.maximum(union, 1e-12)
    return out


def coco_map(gt, dets, img_ids=None):
    """Pure numpy equivalent of pycocotools COCOeval bbox, area=all, maxDets=100.
    Returns (mAP50-95, mAP50)."""
    ids = set(img_ids) if img_ids is not None else {im["id"] for im in gt["images"]}
    cat_ids = sorted(c["id"] for c in gt["categories"])
    gts, dts = {}, {}
    for a in gt["annotations"]:
        if a["image_id"] in ids:
            gts.setdefault((a["image_id"], a["category_id"]), []).append(a)
    for d in dets:
        if d["image_id"] in ids:
            dts.setdefault((d["image_id"], d["category_id"]), []).append(d)
    T = np.linspace(.5, .95, 10)
    R = np.linspace(0, 1, 101)
    precs = []  # per category: [T, R] or None
    for cid in cat_ids:
        scores_all, tp_all, npig = [], [], 0
        for iid in ids:
            G = gts.get((iid, cid), [])
            D = sorted(dts.get((iid, cid), []), key=lambda x: -x["score"])[:100]
            if not G and not D:
                continue
            gig = np.array([int(g.get("iscrowd", 0) or g.get("ignore", 0)) for g in G], dtype=bool)
            order = np.argsort(gig, kind="mergesort")
            G = [G[i] for i in order]
            gig = gig[order]
            crowd = np.array([bool(g.get("iscrowd", 0)) for g in G], dtype=bool)
            npig += int((~gig).sum())
            if not D:
                continue
            ious = _iou(np.array([d["bbox"] for d in D]), np.array([g["bbox"] for g in G]).reshape(-1, 4), crowd) \
                if G else np.zeros((len(D), 0))
            tp = np.zeros((len(T), len(D)), dtype=bool)
            dig = np.zeros((len(T), len(D)), dtype=bool)
            for ti, thr in enumerate(T):
                gm = np.zeros(len(G), dtype=bool)
                for di in range(len(D)):
                    iou = min(thr, 1 - 1e-10)
                    m = -1
                    for gi in range(len(G)):
                        if gm[gi] and not crowd[gi]:
                            continue
                        if m > -1 and not gig[m] and gig[gi]:
                            break
                        if ious[di, gi] < iou:
                            continue
                        iou = ious[di, gi]
                        m = gi
                    if m == -1:
                        continue
                    dig[ti, di] = gig[m]
                    tp[ti, di] = True
                    gm[m] = True
            for ti in range(len(T)):
                keep = ~dig[ti]
                scores_all.append((ti, np.array([d["score"] for d in D])[keep], tp[ti][keep]))
        if npig == 0:
            precs.append(None)
            continue
        pr = np.zeros((len(T), len(R)))
        for ti in range(len(T)):
            sc = [s for t_, s, _ in scores_all if t_ == ti]
            tpl = [t_ for t__, _, t_ in scores_all if t__ == ti]
            sc = np.concatenate(sc) if sc else np.zeros(0)
            tpv = np.concatenate(tpl) if tpl else np.zeros(0, dtype=bool)
            o = np.argsort(-sc, kind="mergesort")
            tpv = tpv[o]
            tpc = np.cumsum(tpv)
            fpc = np.cumsum(~tpv)
            if len(tpc) == 0:
                continue
            rc = tpc / npig
            pc = (tpc / (fpc + tpc + np.spacing(1))).tolist()
            for i in range(len(pc) - 1, 0, -1):
                if pc[i] > pc[i - 1]:
                    pc[i - 1] = pc[i]
            inds = np.searchsorted(rc, R, side="left")
            for ri, pi in enumerate(inds):
                if pi < len(pc):
                    pr[ti, ri] = pc[pi]
        precs.append(pr)
    valid = [p for p in precs if p is not None]
    allp = np.stack(valid)  # [C,T,R]
    return float(allp.mean()), float(allp[:, 0].mean())


# ---------------------------------------------------------------------- detect
def detect(log, dataset, start, count, dets_json, state_json, out_params):
    d = Path(dataset)
    meta = json.loads((d / "meta.json").read_text())
    params = parse_params(log)
    Path(out_params).write_text(json.dumps(params))
    per = {}
    for r, k, raw in iter_outputs(log):
        per.setdefault(r, {})[k] = raw
    nout = len(params)
    got = sorted(r for r, o in per.items() if len(o) == nout)
    print(f"detect: {len(got)}/{count} inputs decoded, outputs per input = {nout}")
    state_p = Path(state_json)
    if state_p.exists():
        state = json.loads(state_p.read_text())
    else:
        has_zp = any(int(float(p.get("offset", "0") or 0)) != 0 for p in params.values())
        cands = [(1, "nhwc"), (-1, "nhwc"), (1, "chw"), (-1, "chw")] if has_zp else [(1, "nhwc"), (1, "chw")]
        gt = json.loads((d / "gt.json").read_text())
        probe = got[:20]
        ids = [meta[start + r]["id"] for r in probe]
        best, best_sc = cands[0], -1
        for sign, layout in cands:
            dets = []
            for r in probe:
                dets += image_dets(per[r], params, meta[start + r], sign, layout, meta[start + r]["id"])
            m = coco_map(gt, dets, ids)[1]
            print(f"  probe sign={sign:+d} layout={layout}: mAP50 on {len(probe)} imgs = {m:.4f}")
            if m > best_sc:
                best, best_sc = (sign, layout), m
        state = {"sign": best[0], "layout": best[1]}
        state_p.write_text(json.dumps(state))
        print(f"  chosen: {state}")
    dets = []
    for r in got:
        m = meta[start + r]
        dets += image_dets(per[r], params, m, state["sign"], state["layout"], m["id"])
    p = Path(dets_json)
    old = json.loads(p.read_text()) if p.exists() else []
    p.write_text(json.dumps(old + dets))
    print(f"detect: {len(dets)} detections added (total {len(old) + len(dets)})")
    if len(got) != count:
        sys.exit(1)


# --------------------------------------------------------------------- latency
def latency(csv, tag, logs):
    rows = []
    for log in logs:
        for line in Path(log).read_text(errors="replace").splitlines():
            if line.startswith("TIMING"):
                v = dict(re.findall(r"([A-Za-z_]+)=([-+]?[0-9]*\.?[0-9]+)", line))
                if "hw_ms" in v:
                    rows.append((float(v["hw_ms"]), float(v.get("app_ms", "nan"))))
    assert rows, "no TIMING rows"
    hw = sorted(r[0] for r in rows)
    print(f"[{tag}] n={len(rows)} HW min {hw[0]:.4f} mean {statistics.mean(hw):.4f} "
          f"median {statistics.median(hw):.4f} max {hw[-1]:.4f} ms  {1000 / statistics.mean(hw):.2f} IPS")
    Path(csv).write_text("hw_ms,app_ms\n" + "".join(f"{a:.6f},{b:.6f}\n" for a, b in rows))


# --------------------------------------------------------------------- metrics
def metrics(dataset, dets_json, report, latency_txt, name):
    gt = json.loads((Path(dataset) / "gt.json").read_text())
    dets = json.loads(Path(dets_json).read_text())
    m5095, m50 = coco_map(gt, dets)
    lat = Path(latency_txt).read_text().strip() if Path(latency_txt).exists() else "n/a"
    text = (f"model={name}\nimages={len(gt['images'])}\ndetections={len(dets)}\n"
            f"ara_mAP50-95={m5095:.4f}\nara_mAP50={m50:.4f}\nlatency: {lat}\n")
    Path(report).write_text(text)
    print(text)


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "prep":
        prep(a[0], a[1], a[2], float(a[3]), int(a[4]), int(a[5]), int(a[6]))
    elif c == "detect":
        detect(a[0], a[1], int(a[2]), int(a[3]), a[4], a[5], a[6])
    elif c == "latency":
        latency(a[0], a[1], a[2:])
    elif c == "metrics":
        metrics(*a[:5])
    else:
        sys.exit("unknown command " + c)
