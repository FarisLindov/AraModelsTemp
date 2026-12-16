#!/usr/bin/env python3
"""Board-side helper: isolated-m8 DVM accuracy vs FP32 m8 reference (numpy only).

  probe    LOG IN_COUNT                     print IN_DTYPE/IN_QSCALE/IN_ZP shell vars
  prep     DATASET OUTDIR DTYPE QSCALE ZP START COUNT     (env IN_LAYOUT=chw|hwc)
  selftest LOG DATASET START COUNT STATE_JSON             search output layouts, write state json
  pick     JSON_CHW JSON_HWC OUT_JSON                     print IN_LAYOUT=..., copy best state
  score    LOG DATASET START COUNT STATS_JSON             score all images with chosen state
  dump     LOG OUTFILE N                                  save first N raw outputs (int8/16) as npy
  report   DATASET STATS_JSON REPORT NAME LATENCY_TXT
  latency  TAG LOG [LOG ...]

Input  : m7 feature map [256,20,20] (CHW), from m7_in_XX.npy (fp16, 100 imgs/file)
Output : m8 feature map [256,20,20], compared to m8_ref_XX.npy (FP32 m8 of base model)
"""
import base64, hashlib, itertools, json, os, re, shutil, statistics, sys
from pathlib import Path
import numpy as np

C, H, W = 256, 20, 20
N = C * H * W
SHAPE = (C, H, W)
PER = 100  # images per npy file


def np_dtype(n):
    return {"int8": np.int8, "uint8": np.uint8, "int16": np.int16, "uint16": np.uint16,
            "float32": np.float32}[n]


def load_rows(d, prefix, start, count):
    rows = []
    for i in range(start, start + count):
        f, j = divmod(i, PER)
        rows.append(np.load(Path(d) / f"{prefix}_{f:02d}.npy", mmap_mode="r")[j].astype(np.float32))
    return np.stack(rows)


# ------------------------------------------------------------------ input prep
def prep(dataset, outdir, dtype, qs, zp, start, count):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("input_*.dat"):
        f.unlink()
    layout = os.environ.get("IN_LAYOUT", "chw")
    x = load_rows(dataset, "m7_in", start, count)
    for i in range(count):
        xi = x[i].transpose(1, 2, 0) if layout == "hwc" else x[i]
        if dtype == "float32":
            q = xi.astype(np.float32)
        else:
            info = np.iinfo(np_dtype(dtype))
            q = np.clip(np.rint(xi / qs + zp), info.min, info.max).astype(np_dtype(dtype))
        np.ascontiguousarray(q).tofile(out / f"input_{i:04d}.dat")
    print(f"prep: {count} inputs ({dtype}, qs={qs}, zp={zp}, layout={layout})")


# ----------------------------------------------------------------- log parsing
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


def read_outputs(log):
    params = parse_params(log)
    kv = params.get(0, {})
    per = {}
    for r, k, raw in iter_outputs(log):
        if k == 0:
            per[r] = raw
    return kv, per


def raw_to_ints(raw, kv):
    bpe = len(raw) // N
    signed = kv.get("signed", "1") == "1"
    if kv.get("float", "0") == "1" or bpe == 4:
        return np.frombuffer(raw, dtype=np.float32).astype(np.float32), True
    dt = {2: "int16" if signed else "uint16", 1: "int8" if signed else "uint8"}[bpe]
    return np.frombuffer(raw, dtype=np_dtype(dt)).astype(np.float32), False


def to_float(raw, kv, sign):
    a, is_float = raw_to_ints(raw, kv)
    if is_float:
        return a
    qs = float(kv.get("qn", "1") or 1)
    zp = int(float(kv.get("offset", "0") or 0))
    return (a - sign * zp) * qs


# ------------------------------------------------------------ layout hypotheses
def make_decoders():
    """List of (name, fn(flat)->CHW). Covers all axis permutations and channel-tiled layouts."""
    decs = []
    for p in itertools.permutations(range(3)):
        stored = tuple(SHAPE[i] for i in p)
        inv = tuple(int(i) for i in np.argsort(p))
        decs.append((f"perm{''.join('CHW'[i] for i in p)}",
                     lambda a, stored=stored, inv=inv: a.reshape(stored).transpose(inv)))
    for t in (4, 8, 16, 32, 64):
        co = C // t
        decs.append((f"tile{t}_CoHWCi", lambda a, co=co, t=t: a.reshape(co, H, W, t).transpose(0, 3, 1, 2).reshape(C, H, W)))
        decs.append((f"tile{t}_HCoWCi", lambda a, co=co, t=t: a.reshape(H, co, W, t).transpose(1, 3, 0, 2).reshape(C, H, W)))
        decs.append((f"tile{t}_HWCoCi", lambda a, co=co, t=t: a.reshape(H, W, co, t).transpose(2, 3, 0, 1).reshape(C, H, W)))
    return decs


DECODERS = dict(make_decoders())


def metrics(out, ref):
    o, r = out.ravel().astype(np.float64), ref.ravel().astype(np.float64)
    cos = float(o @ r / (np.linalg.norm(o) * np.linalg.norm(r) + 1e-12))
    err = float(((o - r) ** 2).sum())
    snr = 10 * np.log10((r ** 2).sum() / max(err, 1e-30))
    return cos, float(snr), float(np.abs(o - r).max())


def pearson(a, b):
    a = a.ravel().astype(np.float64); b = b.ravel().astype(np.float64)
    a = a - a.mean(); b = b - b.mean()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def best_decode(per, kv, ref, got, n=6, top=5):
    """Layout search with a scale/zero-point invariant score (Pearson on raw ints), then pick the
    zero-point sign by cosine on the dequantized data."""
    raws = {r: raw_to_ints(per[r], kv)[0] for r in got[:n]}
    res = []
    for name, fn in DECODERS.items():
        c = float(np.mean([pearson(fn(raws[r]), ref[r]) for r in got[:n]]))
        res.append((c, name))
    res.sort(key=lambda t: -t[0])
    for c, name in res[:top]:
        print(f"  layout {name}: mean Pearson(raw, ref) {c:.4f}")
    pc, name = res[0]
    fn = DECODERS[name]
    has_zp = int(float(kv.get("offset", "0") or 0)) != 0
    best = None
    for sg in ((1, -1) if has_zp else (1,)):
        c = float(np.mean([metrics(fn(to_float(per[r], kv, sg)), ref[r])[0] for r in got[:n]]))
        print(f"  layout {name} zp-sign {sg:+d}: mean cosine {c:.4f}")
        if best is None or c > best[0]:
            best = (c, sg)
    # linear fit ref ~ a*q + b, to compare against declared qn/offset
    r0 = got[0]
    q = fn(raws[r0]).ravel().astype(np.float64)
    A = np.stack([q, np.ones_like(q)], 1)
    (a_, b_), *_ = np.linalg.lstsq(A, ref[r0].ravel().astype(np.float64), rcond=None)
    print(f"  fit ref = {a_:.5f}*q + {b_:.4f}  => qn~{a_:.5f}, zp~{-b_ / a_ if a_ else float('nan'):.1f}"
          f" | declared qn={kv.get('qn')} offset={kv.get('offset')}")
    return best[0], best[1], name, pc


def selftest(log, dataset, start, count, state_json):
    kv, per = read_outputs(log)
    got = sorted(per)
    print(f"selftest: {len(got)}/{count} outputs; PARAM {kv}")
    if not got:
        Path(state_json).write_text(json.dumps({"rows": [], "cos": -1.0}))
        return
    ref = load_rows(dataset, "m8_ref", start, count)
    a = to_float(per[got[0]], kv, 1)
    rr = ref[got[0]]
    print(f"  out0 stats(sign+1): mean {a.mean():.4f} std {a.std():.4f} min {a.min():.4f} max {a.max():.4f}"
          f" | ref0 mean {rr.mean():.4f} std {rr.std():.4f} min {rr.min():.4f} max {rr.max():.4f}")
    c, s, name, pc = best_decode(per, kv, ref, got)
    Path(state_json).write_text(json.dumps({"rows": [], "cos": pc, "dq_cos": c,
                                            "state": {"sign": s, "decoder": name}}))
    print(f"  BEST layout={name} pearson={pc:.4f} dequant cosine={c:.4f} sign={s:+d}")


def pick(j_chw, j_hwc, out_json):
    a = json.loads(Path(j_chw).read_text()); b = json.loads(Path(j_hwc).read_text())
    best, layout = (a, "chw") if a.get("cos", -1) >= b.get("cos", -1) else (b, "hwc")
    print(f"# input chw cos={a.get('cos'):.4f}  hwc cos={b.get('cos'):.4f}")
    print(f"IN_LAYOUT={layout}")
    Path(out_json).write_text(json.dumps(best))
    if best.get("cos", -1) < 0.9:
        print("# WARNING: best cosine < 0.9 - decode still wrong, results will be SUSPECT")


def score(log, dataset, start, count, stats_json):
    kv, per = read_outputs(log)
    got = sorted(per)
    print(f"score: {len(got)}/{count} outputs decoded")
    ref = load_rows(dataset, "m8_ref", start, count)
    sp = Path(stats_json)
    st = json.loads(sp.read_text()) if sp.exists() else {"rows": []}
    if "state" not in st:
        c, s, name, pc = best_decode(per, kv, ref, got)
        st["state"] = {"sign": s, "decoder": name}
    s, fn = st["state"]["sign"], DECODERS[st["state"]["decoder"]]
    for r in got:
        st["rows"].append(metrics(fn(to_float(per[r], kv, s)), ref[r]))
    sp.write_text(json.dumps(st))
    if len(got) != count:
        sys.exit(1)


def dump(log, outfile, n):
    kv, per = read_outputs(log)
    got = sorted(per)[:n]
    arr = np.stack([raw_to_ints(per[r], kv)[0] for r in got]) if got else np.zeros((0, N))
    np.save(outfile, arr.astype(np.int16))
    print(f"dump: {len(got)} raw outputs -> {outfile}; PARAM {kv}")


# --------------------------------------------------------------------- latency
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
    ok = "OK" if a[:, 0].mean() > 0.9 else "SUSPECT_decode_or_input_layout_wrong"
    txt = (f"variant={name}\nsanity={ok}\nimages={len(a)}\ndecode={st.get('state')}\n"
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
    elif c == "probe": probe(a[0], a[1])
    elif c == "selftest": selftest(a[0], a[1], int(a[2]), int(a[3]), a[4])
    elif c == "pick": pick(a[0], a[1], a[2])
    elif c == "score": score(a[0], a[1], int(a[2]), int(a[3]), a[4])
    elif c == "dump": dump(a[0], a[1], int(a[2]))
    elif c == "report": report(*a[:5])
    elif c == "latency": latency(a[0], a[1:])
    else: sys.exit("unknown command " + c)
