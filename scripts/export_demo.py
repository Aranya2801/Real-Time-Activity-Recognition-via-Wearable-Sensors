"""Build the files for the browser demo in docs/ (served by GitHub Pages).

    python scripts/run_experiment.py --models cnn --tag main --save-models
    python scripts/export_demo.py --tag main

Writes
  docs/models/cnn_fold{k}.onnx   one model per fold (normalisation included)
  docs/data/sub_{s}.bin          int16 stream for every subject
  docs/data/meta.json            folds, per-channel scales, labels, and a few
                                 reference decisions used by tests/test_demo.mjs

Each subject's stream is their recordings in random order (same seed as
replay.py), with every recording cut to its first --seconds seconds so the
whole set stays small. The page always runs a subject through the model of
the fold in which that subject was held out.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from stream_eval import load_ckpt  # noqa: E402

from wearhar.data import FS, MS_ACTIVITY_NAMES, load_motionsense  # noqa: E402
from wearhar.export import check_onnx, export_onnx  # noqa: E402
from wearhar.stream import Smoother  # noqa: E402

HOP = 25
STAY = 0.97


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="main")
    ap.add_argument("--model", default="cnn")
    ap.add_argument("--seconds", type=float, default=25.0, help="max length kept per recording")
    ap.add_argument("--ref-decisions", type=int, default=60)
    args = ap.parse_args()

    out = ROOT / "docs"
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)

    folds = []
    sessions = {}
    window = None
    for f in sorted((ROOT / "checkpoints" / args.tag).glob(f"{args.model}_fold*.pt")):
        model, ck = load_ckpt(f)
        k = int(f.stem.split("fold")[1])
        window = ck["window"]
        path = export_onnx(model, ck["in_ch"], window, out / "models" / f"{args.model}_fold{k}.onnx")
        diff = check_onnx(model, path, ck["in_ch"], window)
        print(f"fold {k}: {path.name}  test subjects {ck['test_subjects']}  max |torch-onnx| {diff:.2e}")
        folds.append({"fold": k, "model": f"models/{path.name}", "test_subjects": ck["test_subjects"]})
        sessions[k] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    if not folds:
        sys.exit(f"no checkpoints in checkpoints/{args.tag}; run run_experiment.py with --save-models")

    recs, cols = load_motionsense(ROOT / "data" / "motionsense")
    cap = int(args.seconds * FS)
    streams = {}
    for s in sorted({r.subject for r in recs}):
        mine = [r for r in recs if r.subject == s]
        order = np.random.default_rng(s).permutation(len(mine))
        streams[s] = ([mine[i].signal[:cap] for i in order], [mine[i].label for i in order])

    # one scale per channel for the whole set, so int16 keeps ~4 significant digits
    allsig = np.concatenate([np.concatenate(p) for p, _ in streams.values()])
    scale = (np.abs(allsig).max(0) / 32000.0).astype(np.float32)

    subjects = []
    for s, (parts, labels) in streams.items():
        q = np.round(np.concatenate(parts) / scale).astype("<i2")
        (out / "data" / f"sub_{s}.bin").write_bytes(q.tobytes())
        segs, t = [], 0
        for p, lab in zip(parts, labels):
            segs.append([t, int(lab)])
            t += len(p)
        fold = next(f["fold"] for f in folds if s in f["test_subjects"])

        # reference: what the page must output for the first few decisions
        sig = q[: window + HOP * (args.ref_decisions - 1)].astype(np.float32) * scale
        ends = np.arange(window, len(sig) + 1, HOP)
        x = np.stack([sig[e - window:e].T for e in ends]).astype(np.float32)
        logits = sessions[fold].run(None, {"imu_window": x})[0]
        p = np.exp(logits - logits.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        sm = Smoother(len(MS_ACTIVITY_NAMES), "hmm", stay=STAY)
        belief = np.stack([sm.update(pi)[1] for pi in p])

        subjects.append({"subject": s, "fold": fold, "n_samples": int(len(q)), "segments": segs,
                         "ref_probs": np.round(p, 6).tolist(), "ref_hmm": np.round(belief, 6).tolist()})
        print(f"subject {s:2d}: {len(q) / FS / 60:.1f} min, fold {fold}")

    meta = {"fs": FS, "window": window, "hop": HOP, "stay": STAY, "channels": cols,
            "classes": MS_ACTIVITY_NAMES, "scale": scale.tolist(), "folds": folds, "subjects": subjects}
    (out / "data" / "meta.json").write_text(json.dumps(meta, separators=(",", ":")))
    print("done ->", out)


if __name__ == "__main__":
    main()
