#!/usr/bin/env python3
"""Board-side helper (layerlab): isolated-block DVM accuracy vs FP32 block reference (numpy only).
Shapes/prefixes via env LL_IN_SHAPE LL_OUT_SHAPE LL_IN_PREFIX LL_REF_PREFIX LL_QN LL_ZP (from variants.tsv).

  probe    LOG IN_COUNT                     print IN_DTYPE/IN_QSCALE/IN_ZP shell vars
  prep     DATASET OUTDIR DTYPE QSCALE ZP START COUNT     (env IN_LAYOUT=chw|hwc)
  selftest LOG DATASET START COUNT STATE_JSON             search output layouts, write state json
  pick     OUT_JSON JSON [JSON ...]                       print IN_LAYOUT=..., copy best state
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

IN_SHAPE = tuple(int(v) for v in os.environ.get("LL_IN_SHAPE", "256,20,20").split(","))
OUT_SHAPE = tuple(int(v) for v in os.environ.get("LL_OUT_SHAPE", "256,20,20").split(","))
IN_PREFIX = os.environ.get("LL_IN_PREFIX", "t07")
REF_PREFIX = os.environ.get("LL_REF_PREFIX", "t08")
C, H, W = OUT_SHAPE
N = C * H * W            # output element count
NIN = int(np.prod(IN_SHAPE))
SHAPE = OUT_SHAPE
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
    layout = {"chw": "permCHW", "hwc": "permHWC"}.get(layout, layout)
    idx = IN_DECODERS[layout](np.arange(NIN)).ravel().astype(np.int64)  # flat position of each CHW element
    x = load_rows(dataset, IN_PREFIX, start, count)
    for i in range(count):
        xi = x[i]
        if dtype == "float32":
            q = xi.astype(np.float32)
        else:
            info = np.iinfo(np_dtype(dtype))
            q = np.clip(np.rint(xi / qs + zp), info.min, info.max).astype(np_dtype(dtype))
        flat = np.empty(NIN, dtype=q.dtype)
        flat[idx] = q.ravel()
        flat.tofile(out / f"input_{i:04d}.dat")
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
def make_decoders(shape):
    """List of (name, fn(flat)->CHW). Covers all axis permutations and channel-tiled layouts."""
    C_, H_, W_ = shape
    decs = []
    for p in itertools.permutations(range(3)):
        stored = tuple(shape[i] for i in p)
        inv = tuple(int(i) for i in np.argsort(p))
        decs.append((f"perm{''.join('CHW'[i] for i in p)}",
                     lambda a, stored=stored, inv=inv: a.reshape(stored).transpose(inv)))
    for t in (4, 8, 16, 32, 64):
        if C_ % t:
            continue
        co = C_ // t
        decs.append((f"tile{t}_CoHWCi", lambda a, co=co, t=t: a.reshape(co, H_, W_, t).transpose(0, 3, 1, 2).reshape(C_, H_, W_)))
        decs.append((f"tile{t}_HCoWCi", lambda a, co=co, t=t: a.reshape(H_, co, W_, t).transpose(1, 3, 0, 2).reshape(C_, H_, W_)))
        decs.append((f"tile{t}_HWCoCi", lambda a, co=co, t=t: a.reshape(H_, W_, co, t).transpose(2, 3, 0, 1).reshape(C_, H_, W_)))
    return decs


DECODERS = dict(make_decoders(OUT_SHAPE))
IN_DECODERS = dict(make_decoders(IN_SHAPE))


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


def _norm_rows(x):
    x = x.astype(np.float64)
    x = x - x.mean(1, keepdims=True)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def best_decode(per, kv, ref, got, n=10, top=5, max_shift=12):
    """Search output layout AND image-order shift (vectorized). Score = Pearson on raw ints."""
    got = got[:n]
    raws = np.stack([raw_to_ints(per[r], kv)[0] for r in got])
    nref = len(ref)
    uniq = len({hashlib.md5(per[r]).hexdigest() for r in got})
    print(f"  distinct outputs among first {len(got)}: {uniq}")
    refn = _norm_rows(ref.reshape(nref, -1))
    res = []
    for name, fn in DECODERS.items():
        dec = np.stack([fn(raws[a]).reshape(-1) for a in range(len(got))])
        P = _norm_rows(dec) @ refn.T
        for sft in range(-max_shift, max_shift + 1):
            vals = [P[a, r + sft] for a, r in enumerate(got) if 0 <= r + sft < nref]
            if len(vals) >= 3:
                res.append((float(np.mean(vals)), name, sft, P))
    res.sort(key=lambda t: -t[0])
    for c, name, sft, _ in res[:top]:
        print(f"  layout {name} shift {sft:+d}: mean Pearson(raw, ref) {c:.4f}")
    pc, name, shift, P = res[0]
    print(f"  best-match ref index per output: {[int(np.argmax(P[a])) for a in range(len(got))]}"
          f" max {[round(float(P[a].max()), 2) for a in range(len(got))]}")
    fn = DECODERS[name]
    has_zp = int(float(kv.get("offset", "0") or 0)) != 0
    best = None
    for sg in ((1, -1) if has_zp else (1,)):
        cs = [metrics(fn(to_float(per[r], kv, sg)), ref[r + shift])[0]
              for r in got if 0 <= r + shift < nref]
        c = float(np.mean(cs))
        print(f"  layout {name} shift {shift:+d} zp-sign {sg:+d}: mean cosine {c:.4f}")
        if best is None or c > best[0]:
            best = (c, sg)
    return best[0], best[1], name, pc, shift


def selftest(log, dataset, start, count, state_json):
    kv, per = read_outputs(log)
    got = sorted(per)
    print(f"selftest: {len(got)}/{count} outputs; PARAM {kv}")
    if not got:
        Path(state_json).write_text(json.dumps({"rows": [], "cos": -1.0}))
        return
    ref = load_rows(dataset, REF_PREFIX, start, min(count + 20, PER * 5 - start))
    a = to_float(per[got[0]], kv, 1)
    rr = ref[got[0]]
    print(f"  out0 stats(sign+1): mean {a.mean():.4f} std {a.std():.4f} min {a.min():.4f} max {a.max():.4f}"
          f" | ref0 mean {rr.mean():.4f} std {rr.std():.4f} min {rr.min():.4f} max {rr.max():.4f}")
    c, s, name, pc, sh = best_decode(per, kv, ref, got)
    Path(state_json).write_text(json.dumps({"rows": [], "cos": pc, "dq_cos": c,
                                            "in_layout": os.environ.get("IN_LAYOUT", "chw"),
                                            "state": {"sign": s, "decoder": name, "shift": sh}}))
    print(f"  BEST layout={name} shift={sh:+d} pearson={pc:.4f} dequant cosine={c:.4f} sign={s:+d}")


def pick(out_json, *jsons):
    cands = [json.loads(Path(j).read_text()) for j in jsons]
    for c in cands:
        print(f"# input layout {c.get('in_layout')}: cos={c.get('cos', -1):.4f}")
    best = max(cands, key=lambda c: c.get("cos", -1))
    print(f"IN_LAYOUT={best.get('in_layout', 'chw')}")
    Path(out_json).write_text(json.dumps(best))
    if best.get("cos", -1) < 0.9:
        print("# WARNING: best cosine < 0.9 - decode still wrong, results will be SUSPECT")


def score(log, dataset, start, count, stats_json):
    kv, per = read_outputs(log)
    got = sorted(per)
    print(f"score: {len(got)}/{count} outputs decoded")
    ref = load_rows(dataset, REF_PREFIX, start, count)
    sp = Path(stats_json)
    st = json.loads(sp.read_text()) if sp.exists() else {"rows": []}
    if "state" not in st:
        c, s, name, pc, sh = best_decode(per, kv, ref, got)
        st["state"] = {"sign": s, "decoder": name, "shift": sh}
    s, fn = st["state"]["sign"], DECODERS[st["state"]["decoder"]]
    sh = st["state"].get("shift", 0)
    total = PER * 5
    for r in got:
        gi = start + r + sh
        if not (0 <= gi < total):
            continue
        refi = load_rows(dataset, REF_PREFIX, gi, 1)[0]
        st["rows"].append(metrics(fn(to_float(per[r], kv, s)), refi))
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
    # per-variant input scale / zero point come from variants.tsv (read from ioparams.json at compile time)
    qn = os.environ.get("LL_QN") or kv.get("qn", "1")
    print("IN_QSCALE=%s" % float(qn))
    print("IN_ZP=%d" % int(float(os.environ.get("LL_ZP", kv.get("offset") or 0))))


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "prep": prep(a[0], a[1], a[2], float(a[3]), int(a[4]), int(a[5]), int(a[6]))
    elif c == "probe": probe(a[0], a[1])
    elif c == "selftest": selftest(a[0], a[1], int(a[2]), int(a[3]), a[4])
    elif c == "pick": pick(a[0], *a[1:])
    elif c == "score": score(a[0], a[1], int(a[2]), int(a[3]), a[4])
    elif c == "dump": dump(a[0], a[1], int(a[2]))
    elif c == "report": report(*a[:5])
    elif c == "latency": latency(a[0], a[1:])
    else: sys.exit("unknown command " + c)
