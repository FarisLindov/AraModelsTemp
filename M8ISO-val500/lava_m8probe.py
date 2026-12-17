#!/usr/bin/env python3
"""Board-side controlled-input probe for the isolated-m8 DVMs (numpy only).

  make    DATASET OUTDIR QSCALE NAMES_TXT [REVERSE]   write probe inputs input_NNNN.dat (int8, CHW) + names
  analyze LOG NAMES_TXT TAG OUT_JSON [ECHO]           print per-input output statistics, md5 map, base64 dump
  cross   JSON_A JSON_B ...                            compare md5 of the same-named input across runs

Inputs are int8, x=(q-zp)*qs with zp=IN_ZP env (default -117). Named cases:
  zeros, const_p10, const_m10, img0, img0_again, img1, img0_half, img0_x2, hot_c0, hot_c5, noise
"""
import base64, hashlib, json, os, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lava_m8iso as H  # noqa: E402

C, Hh, W = H.C, H.H, H.W


def cases(dataset, qs, zp=-117):
    x = H.load_rows(dataset, "m7_in", 0, 2)  # float32 [2,256,20,20]

    def q(a):
        return np.clip(np.rint(a / qs + zp), -128, 127).astype(np.int8)

    def full(v):
        return np.full((C, Hh, W), int(np.clip(v, -128, 127)), np.int8)

    hot0 = full(zp); hot0[0, 0, 0] = min(127, zp + 100)
    hot5 = full(zp); hot5[5, 10, 10] = min(127, zp + 100)
    rng = np.random.RandomState(1234)
    noise = np.clip(np.rint(rng.randn(C, Hh, W) * 20 + zp), -128, 127).astype(np.int8)
    return [
        ("zeros", full(zp)),
        ("const_p10", full(zp + 10)),
        ("const_m10", full(zp - 10)),
        ("img0", q(x[0])),
        ("img0_again", q(x[0])),
        ("img1", q(x[1])),
        ("img0_half", q(x[0] * 0.5)),
        ("img0_x2", q(x[0] * 2.0)),
        ("hot_c0", hot0),
        ("hot_c5", hot5),
        ("noise", noise),
        ("img0_x4", q(x[0] * 4.0)),
        ("img0_x8", q(x[0] * 8.0)),
        ("img0_qdev_x2", np.clip(np.rint((q(x[0]).astype(np.float32) - zp) * 2 + zp), -128, 127).astype(np.int8)),
        ("rawzero_q0", np.zeros((C, Hh, W), np.int8)),
    ]


def make(dataset, outdir, qs, names_txt, reverse=False, zp=-117):
    out = Path(outdir); out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("input_*.dat"):
        f.unlink()
    cs = cases(dataset, qs, zp)
    if reverse:
        cs = cs[::-1]
    for i, (n, a) in enumerate(cs):
        a.reshape(-1).tofile(out / f"input_{i:04d}.dat")  # plain CHW
    Path(names_txt).write_text("\n".join(n for n, _ in cs) + "\n")
    print(f"make: {len(cs)} probe inputs, qs={qs}, zp={zp}, reverse={reverse}: {[n for n, _ in cs]}")


def analyze(log, names_txt, tag, out_json, echo=False):
    names = Path(names_txt).read_text().split()
    kv, per = H.read_outputs(log)
    print(f"[{tag}] PARAM output: {kv}; outputs parsed: {len(per)}/{len(names)}")
    md5s, deq = {}, {}
    print(f"[{tag}] {'name':12s} {'md5':8s} {'n_uniq':>6s} {'imin':>5s} {'imax':>5s} {'imean':>8s} {'istd':>7s}"
          f" | {'dq_mean':>8s} {'dq_std':>7s} {'dq_min':>7s} {'dq_max':>7s}")
    for r, n in enumerate(names):
        if r not in per:
            print(f"[{tag}] {n}: MISSING"); continue
        a, _ = H.raw_to_ints(per[r], kv)
        d = H.to_float(per[r], kv, 1)
        md5s[n] = hashlib.md5(per[r]).hexdigest()
        deq[n] = d
        print(f"[{tag}] {n:12s} {md5s[n][:8]} {len(np.unique(a)):6d} {a.min():5.0f} {a.max():5.0f} {a.mean():8.3f} {a.std():7.3f}"
              f" | {d.mean():8.4f} {d.std():7.4f} {d.min():7.3f} {d.max():7.3f}")
    ks = list(deq)
    print(f"[{tag}] cosine matrix of dequantized outputs (rows/cols: {ks})")
    for a in ks:
        row = []
        for b in ks:
            x, y = deq[a].astype(np.float64), deq[b].astype(np.float64)
            row.append(float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12)))
        print(f"[{tag}] {a:12s} " + " ".join(f"{v:6.2f}" for v in row))
    # compare img0 / img1 outputs with the FP32 reference (identity layout, plus zero-point sign variants)
    try:
        ref = H.load_rows(str(Path(__file__).resolve().parent), "m8_ref", 0, 2)
        for n, ri in (("img0", 0), ("img1", 1)):
            if n in per_idx(names, per):
                for sg in (1, -1):
                    c, snr, mx = H.metrics(H.to_float(per[names.index(n)], kv, sg).reshape(H.SHAPE), ref[ri])
                    print(f"[{tag}] {n} vs m8_ref[{ri}] zp-sign {sg:+d}: cos {c:.4f} snr {snr:.2f} dB maxabs {mx:.3f}")
    except Exception as e:  # noqa
        print(f"[{tag}] ref compare skipped: {e}")
    # first raw bytes of selected outputs
    for n in ("zeros", "const_p10", "hot_c0"):
        if n in names and names.index(n) in per:
            a, _ = H.raw_to_ints(per[names.index(n)], kv)
            print(f"[{tag}] first 32 raw ints of {n}: {a[:32].astype(int).tolist()}")
    Path(out_json).write_text(json.dumps(md5s))
    if echo:
        for r, n in enumerate(names):
            if r in per:
                b = base64.b64encode(per[r]).decode()
                print(f"=== PROBE_OUT {tag} {n} md5={md5s[n]} ===")
                for i in range(0, len(b), 4096):
                    print(b[i:i + 4096])
                print(f"=== PROBE_END {tag} {n} ===")


def per_idx(names, per):
    return {n for i, n in enumerate(names) if i in per}


def cross(*jsons):
    ds = [json.loads(Path(j).read_text()) for j in jsons]
    allk = sorted(set().union(*[set(d) for d in ds]))
    for k in allk:
        ms = [d.get(k, "-")[:8] for d in ds]
        print(f"cross {k:12s} {' '.join(ms)}  {'SAME' if len(set(ms)) == 1 else 'DIFF'}")


if __name__ == "__main__":
    c, a = sys.argv[1], sys.argv[2:]
    if c == "make": make(a[0], a[1], float(a[2]), a[3], len(a) > 4 and a[4] == "reverse", int(os.environ.get("IN_ZP", "-117")))
    elif c == "analyze": analyze(a[0], a[1], a[2], a[3], len(a) > 4 and a[4] == "echo")
    elif c == "cross": cross(*a)
    else: sys.exit("unknown command " + c)
