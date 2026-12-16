#!/usr/bin/env python3
"""Board-side helper: isolated-m8 DVM accuracy vs FP32 m8 reference (numpy only).

  prep    DATASET OUTDIR DTYPE QSCALE ZP START COUNT
  score   LOG DATASET START COUNT STATS_JSON
  report  DATASET STATS_JSON REPORT NAME LATENCY_TXT
  latency TAG LOG [LOG ...]
  probe   LOG IN_COUNT   (prints IN_DTYPE/IN_QSCALE/IN_ZP shell vars)

Input  : m7 feature map [256,20,20] (CHW), from m7_in_XX.npy (fp16, 100 imgs/file)
Output : m8 feature map [256,20,20], compared to m8_ref_XX.npy (FP32 m8 of base model)
"""
import base64, hashlib, json, re, statistics, sys
from pathlib import Path
import numpy as np

C, H, W = 256, 20, 20
N = C * H * W
PER = 100  # images per npy file


def np_dtype(n):
    return {"int8": np.int8, "uint8": np.uint8, "int16": np.int16, "uint16": np.uint16, "float32": np.float32}[n]


def load_rows(d, prefix, start, count):
    rows = []
    for i in range(start, start + count):
        f, j = divmod(i, PER)
        rows.append(np.load(Path(d) / f"{prefix}_{f:02d}.npy", mmap_mode="r")[j].astype(np.float32))
    return np.stack(rows)


def prep(dataset, outdir, dtype, qs, zp, start, count):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("input_*.dat"):
        f.unlink()
    x = load_rows(dataset, "m7_in", start, count)
    for i in range(count):
        if dtype == "float32":
            q = x[i].astype(np.float32)
        else:
            info = np.iinfo(np_dtype(dtype))
            q = np.clip(np.rint(x[i] / qs + zp), info.min, info.max).astype(np_dtype(dtype))
        np.ascontiguousarray(q).tofile(out / f"input_{i:04d}.dat")
    print(f"prep: {count} inputs ({dtype}, qs={qs}, zp={zp})")


def parse_params(log):
    params = {}
    for line in open(log, errors="replace"):
        if line.startswith("=== OUTPUT_"):
            break
        m = re.match(r"^PARAM output=(\d+) (.*)$", line)
        if m:
            params[int(m.group(1))] = dict(re.findall(r"(\w+)=(\S*)", m.group(2)))
    return params


def iter_outputs(log):
    cur, buf, md5 = None, [], None
    for line in open(log, errors="replace"):
        if cur is None:
            m = re.match(r"^=== OUTPUT_(\d+)_(\d+)_START(.*?)===", line)
            if m:
                cur = (int(m.group(1)), int(m.group(2)))
                mm = re.search(r"md5=(\w+)", m.group(3)); md5 = mm.group(1) if mm else None
                buf = []
        elif line.startswith("=== OUTPUT_") and "_END" in line:
            raw = base64.b64decode("".join(buf))
            if md5 and hashlib.md5(raw).hexdigest() != md5:
                print(f"WARNING md5 mismatch OUTPUT_{cur[0]}_{cur[1]}")
            yield cur[0], cur[1], raw
            cur = None
        else:
            buf.append(line.strip())


def decode_out(raw, kv):
    qs = float(kv.get("qn", "1") or 1)
    zp = int(float(kv.get("offset", "0") or 0))
    signed = kv.get("signed", "1") == "1"
    bpe = len(raw) // N
    if kv.get("float", "0") == "1" or bpe == 4:
        return np.frombuffer(raw, dtype=np.float32).astype(np.float32), zp
    dt = {2: "int16" if signed else "uint16", 1: "int8" if signed else "uint8"}[bpe]
    a = np.frombuffer(raw, dtype=np_dtype(dt)).astype(np.float32)
    return a, zp, qs


def to_float(raw, kv, sign):
    qs = float(kv.get("qn", "1") or 1)
    zp = int(float(kv.get("offset", "0") or 0))
    signed = kv.get("signed", "1") == "1"
    bpe = len(raw) // N
    if kv.get("float", "0") == "1" or bpe == 4:
        return np.frombuffer(raw, dtype=np.float32).astype(np.float32)
    dt = {2: "int16" if signed else "uint16", 1: "int8" if signed else "uint8"}[bpe]
    a = np.frombuffer(raw, dtype=np_dtype(dt)).astype(np.float32)
    return (a - sign * zp) * qs


def as_chw(a, layout):
    return a.reshape(C, H, W) if layout == "chw" else a.reshape(H, W, C).transpose(2, 0, 1)


def metrics(out, ref):
    o, r = out.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    cos = float(o @ r / (np.linalg.norm(o) * np.linalg.norm(r) + 1e-12))
    err = float(((o - r) ** 2).sum())
    snr = 10 * np.log10((r ** 2).sum() / max(err, 1e-30))
    return cos, float(snr), float(np.abs(o - r).max())


def score(log, dataset, start, count, stats_json):
    params = parse_params(log)
    kv = params.get(0, {})
    per = {}
    for r, k, raw in iter_outputs(log):
        if k == 0:
            per[r] = raw
    got = sorted(per)
    print(f"score: {len(got)}/{count} outputs decoded; PARAM {kv}")
    ref = load_rows(dataset, "m8_ref", start, count)
    sp = Path(stats_json)
    st = json.loads(sp.read_text()) if sp.exists() else {"rows": []}
    if "state" not in st:
        has_zp = int(float(kv.get("offset", "0") or 0)) != 0
        cands = [(s, l) for l in ("chw", "hwc") for s in ((1, -1) if has_zp else (1,))]
        best, bs = cands[0], -9
        for s, l in cands:
            c = np.mean([metrics(as_chw(to_float(per[r], kv, s), l), ref[r])[0] for r in got[:10]])
            print(f"  probe sign={s:+d} layout={l}: mean cosine {c:.4f}")
            if c > bs:
                best, bs = (s, l), c
        st["state"] = {"sign": best[0], "layout": best[1]}
        print("  chosen", st["state"])
    s, l = st["state"]["sign"], st["state"]["layout"]
    for r in got:
        st["rows"].append(metrics(as_chw(to_float(per[r], kv, s), l), ref[r]))
    sp.write_text(json.dumps(st))
    if len(got) != count:
        sys.exit(1)


def latency(tag, logs):
    hw = []
    for log in logs:
        for line in Path(log).read_text(errors="replace").splitlines():
            if line.startswith("TIMING"):
                v = dict(re.findall(r"([A-Za-z_]+)=([-+]?[0-9]*\.?[0-9]+)", line))
                if "hw_ms" in v:
                    hw.append(float(v["hw_ms"]))
    if not hw:
        print(f"[{tag}] no TIMING rows"); return
    print(f"[{tag}] n={len(hw)} HW mean {statistics.mean(hw):.4f} median {statistics.median(hw):.4f} ms")


def report(dataset, stats_json, report_path, name, latency_txt):
    st = json.loads(Path(stats_json).read_text())
    a = np.array(st["rows"])
    lat = Path(latency_txt).read_text().strip() if Path(latency_txt).exists() else "n/a"
    txt = (f"variant={name}\nimages={len(a)}\n"
           f"mean_cosine={a[:,0].mean():.5f}\nmin_cosine={a[:,0].min():.5f}\n"
           f"mean_snr_db={a[:,1].mean():.3f}\nmedian_snr_db={np.median(a[:,1]):.3f}\n"
           f"mean_max_abs_err={a[:,2].mean():.4f}\nlatency: {lat}\n")
    Path(report_path).write_text(txt)
    print(txt)


def probe(log, in_count):
    txt = open(log, errors="replace").read()
    m = re.search(r"^PARAM input=0 .*$", txt, re.M)
    if m is None:
        sys.exit("no PARAM input line")
    kv = dict(re.findall(r"(\w+)=(\S*)", m.group(0)))
    bpe = int(kv.get("size", "0")) // int(in_count)
    signed = kv.get("signed", "1") == "1"
    if kv.get("float", "0") == "1" or bpe == 4:
        dt = "float32"
    elif bpe == 2:
        dt = "int16" if signed else "uint16"
    else:
        dt = "int8" if signed else "uint8"
    print("IN_DTYPE=%s" % dt)
    print("IN_QSCALE=%s" % float(kv.get("qn", "1")))
    print("IN_ZP=%d" % int(float(kv.get("offset", "0") or 0)))


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "prep": prep(a[0], a[1], a[2], float(a[3]), int(a[4]), int(a[5]), int(a[6]))
    elif c == "score": score(a[0], a[1], int(a[2]), int(a[3]), a[4])
    elif c == "report": report(*a[:5])
    elif c == "probe": probe(a[0], a[1])
    elif c == "latency": latency(a[0], a[1:])
    else: sys.exit("unknown command " + c)
