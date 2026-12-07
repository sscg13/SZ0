"""Audit datagen .data output.

Reports target statistics, and with --net compares them against the generating
network's own raw output on the same positions.

    py -3 testing/datagen_audit.py run3_old.data run4_rl1.data
    py -3 testing/datagen_audit.py --net sz0_run4_epochN.onnx run4_rl1.data
    py -3 testing/datagen_audit.py --net M.onnx --engine ./SZ0 --nodes 300 x.data

Why --net matters: it re-runs the network on the exact board tokens each record
stores, so root_q and the visit target can be compared against the network's own
static q and prior on the identical position. Both are side-to-move perspective,
so the tempo advantage cancels and any systematic gap is what the search added.
A collapse in "argmax agreement" means the stored visit targets are not
consistent with the priors that should have produced them -- which is what a
miscompiled batch-N export looks like from the data side.

--engine adds a search-contempt on/off A/B. FENs are rebuilt from the records
(tokens are already side-to-move canonical, so the mover is emitted as White)
and the engine is asked for the root value with SearchContemptNodeLimit 0 vs 1,
everything else held fixed. The engine prints score cp = 182*atanh(root_q), so
q = tanh(cp/182).
"""
import argparse
import math
import struct
import subprocess
import sys

import numpy as np

HDR = "<f B B b 64B"
HSZ = struct.calcsize(HDR)
LETTER = {1: "P", 2: "B", 3: "Q", 4: "N", 5: "R", 6: "K"}


def load(path):
    recs = []
    with open(path, "rb") as f:
        while True:
            hb = f.read(HSZ)
            if len(hb) < HSZ:
                break
            q, nm, half, z = struct.unpack_from("<f B B b", hb)
            board = np.frombuffer(hb[7:71], dtype=np.uint8).copy()
            idx = np.frombuffer(f.read(nm * 2), dtype=np.uint16).astype(np.int64)
            pr = np.frombuffer(f.read(nm * 4), dtype=np.float32).astype(np.float64)
            if len(pr) != nm:
                break
            recs.append((q, half, z, board, idx, pr))
    return recs


def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()


def se(a):
    return a.std(ddof=1) / math.sqrt(len(a)) if len(a) > 1 else float("nan")


def to_fen(board, half):
    rows = []
    for r in range(7, -1, -1):
        row, empty = "", 0
        for fl in range(8):
            c = int(board[r * 8 + fl])
            if c == 0:
                empty += 1
                continue
            if empty:
                row += str(empty)
                empty = 0
            row += LETTER[c] if c <= 6 else LETTER[c - 6].lower()
        if empty:
            row += str(empty)
        rows.append(row)
    return "/".join(rows) + " w - - " + str(half) + " 1"


def target_stats(recs):
    ent, top1, nmoves = [], [], []
    for _, _, _, _, _, pr in recs:
        s = pr.sum()
        p = pr / s if s > 0 else pr
        nz = p[p > 0]
        ent.append(float(-(nz * np.log(nz)).sum()) if len(nz) else 0.0)
        top1.append(float(p.max()))
        nmoves.append(len(pr))
    ent, top1 = np.array(ent), np.array(top1)
    rq = np.array([r[0] for r in recs])
    z = np.array([r[2] for r in recs], dtype=float)
    print("  legal moves       mean %6.2f" % np.mean(nmoves))
    print("  policy entropy    mean %6.4f +/- %.4f nats" % (ent.mean(), se(ent)))
    print("  eff. #moves       mean %6.3f   (exp entropy)" % np.exp(ent).mean())
    print("  top-1 mass        mean %6.4f   frac>0.90 %.3f"
          % (top1.mean(), (top1 > 0.90).mean()))
    print("  root_q            mean %+6.4f  sd %.4f  frac|q|>0.5 %.3f"
          % (rq.mean(), rq.std(), (np.abs(rq) > 0.5).mean()))
    print("  outcome z         W %.3f  D %.3f  L %.3f"
          % ((z > 0).mean(), (z == 0).mean(), (z < 0).mean()))
    print("  corr(root_q, z)   %+.3f   |root_q - z| mean %.4f"
          % (np.corrcoef(rq, z)[0, 1], np.abs(rq - z).mean()))


def net_compare(recs, model, chunk=512):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
    inames = [i.name for i in sess.get_inputs()]
    offs = np.arange(64, dtype=np.int32) * 13

    static_q, kl, agree, prior_top1 = [], [], [], []
    for s in range(0, len(recs), chunk):
        blk = recs[s:s + chunk]
        boards = np.stack([r[3].astype(np.int32) + offs for r in blk])
        halfs = np.array([min(r[1], 139) for r in blk], dtype=np.int32)
        pol, val = sess.run(None, {inames[0]: boards, inames[1]: halfs})
        pol = np.asarray(pol, dtype=np.float64).reshape(len(blk), 4096)
        val = np.asarray(val, dtype=np.float64).reshape(len(blk), 3)
        vp = np.exp(val - val.max(1, keepdims=True))
        vp /= vp.sum(1, keepdims=True)
        static_q.extend(vp[:, 0] - vp[:, 2])
        for i in range(len(blk)):
            idx, pr = blk[i][4], blk[i][5]
            prior = softmax(pol[i, idx])
            v = pr / pr.sum() if pr.sum() > 0 else pr
            m = v > 0
            kl.append(float((v[m] * np.log(v[m] / np.maximum(prior[m], 1e-12))).sum()))
            agree.append(int(np.argmax(v) == np.argmax(prior)))
            prior_top1.append(float(prior.max()))

    static_q = np.array(static_q)
    rq = np.array([r[0] for r in recs])
    z = np.array([r[2] for r in recs], dtype=float)
    d = rq - static_q
    kl, agree, prior_top1 = np.array(kl), np.array(agree), np.array(prior_top1)
    print("  static q (net)    mean %+.4f  sd %.4f" % (static_q.mean(), static_q.std()))
    print("  root_q - static   mean %+.4f +/- %.4f  median %+.4f  frac>0 %.3f"
          % (d.mean(), se(d), np.median(d), (d > 0).mean()))
    for lo, hi, lbl in [(-1.1, -0.15, "net says losing "),
                        (-0.15, 0.15, "net says level  "),
                        (0.15, 1.1, "net says winning")]:
        m = (static_q >= lo) & (static_q < hi)
        if m.sum() > 5:
            print("    %s n=%5d  shift %+.4f +/- %.4f"
                  % (lbl, m.sum(), d[m].mean(), se(d[m])))
    print("  corr(static_q, z) %+.3f   |static_q - z| mean %.4f"
          % (np.corrcoef(static_q, z)[0, 1], np.abs(static_q - z).mean()))
    print("  prior top-1 mass  mean %.4f" % prior_top1.mean())
    print("  KL(visits||prior) mean %.4f +/- %.4f" % (kl.mean(), se(kl)))
    print("  argmax agreement  %.3f   <- near chance means the data's priors "
          "disagree with this net" % agree.mean())


def engine_ab(recs, exe, nodes, limit, stride):
    picked = recs[::stride][:limit]
    fens = [to_fen(r[3], r[1]) for r in picked]
    out = {}
    for nscl in (0, 1):
        cmds = ["uci",
                "setoption name ParticleSearch value false",
                "setoption name CPuct value 200",
                "setoption name SearchContemptNodeLimit value " + str(nscl),
                "isready"]
        for fen in fens:
            cmds.append("position fen " + fen)
            cmds.append("go nodes " + str(nodes))
        cmds.append("quit")
        txt = subprocess.run([exe], input="\n".join(cmds) + "\n",
                             capture_output=True, text=True, timeout=7200).stdout
        scores, last = [], None
        for line in txt.splitlines():
            if line.startswith("info depth") and " score cp " in line:
                last = int(line.split(" score cp ")[1].split()[0])
            elif line.startswith("bestmove"):
                scores.append(last)
                last = None
        out[nscl] = np.array([math.tanh(c / 182.0) for c in scores if c is not None])
    m = min(len(out[0]), len(out[1]))
    if m == 0:
        print("  engine returned no scores")
        return
    q0, q1 = out[0][:m], out[1][:m]
    d = q1 - q0
    print("  %d positions at %d nodes/move" % (m, nodes))
    print("  contempt OFF      mean %+.4f  sd %.4f" % (q0.mean(), q0.std()))
    print("  contempt ON       mean %+.4f  sd %.4f" % (q1.mean(), q1.std()))
    print("  contempt shift    mean %+.4f +/- %.4f  frac>0 %.3f"
          % (d.mean(), se(d), (d > 0).mean()))


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help=".data files to audit")
    ap.add_argument("--net", help="ONNX model that generated the data")
    ap.add_argument("--engine", help="engine binary, for the contempt on/off A/B")
    ap.add_argument("--nodes", type=int, default=300, help="nodes/move for --engine")
    ap.add_argument("--ab-positions", type=int, default=150)
    ap.add_argument("--ab-stride", type=int, default=3)
    ap.add_argument("--max-positions", type=int, default=0,
                    help="cap positions read per file (0 = all)")
    a = ap.parse_args()

    for path in a.data:
        recs = load(path)
        if a.max_positions:
            recs = recs[:a.max_positions]
        if not recs:
            print("\n=== %s: no records ===" % path)
            continue
        print("\n================ %s  (%d positions) ================"
              % (path, len(recs)))
        print("-- TARGETS --")
        target_stats(recs)
        if a.net:
            print("-- VS THE NET'S OWN OUTPUT --")
            net_compare(recs, a.net)
        if a.engine:
            print("-- CONTEMPT ON/OFF --")
            engine_ab(recs, a.engine, a.nodes, a.ab_positions, a.ab_stride)


if __name__ == "__main__":
    sys.exit(main())
