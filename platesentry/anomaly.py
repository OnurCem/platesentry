"""One-class anomaly scoring on frozen image embeddings (prototype).

The idea: embed every camera frame with a frozen, pretrained vision model
(DINOv2-small by default), keep the embeddings of known-good ("ok") frames as a
memory bank, and score a new frame by its mean cosine distance to the k nearest
good frames. A frame that looks unlike anything seen during good prints gets a
high score. No failure examples are needed to fit it; they are needed to
measure it.

It is not wired into the live monitor yet. See docs/TRAINING.md.

Optional dependencies (not part of the core install):

  pip install -e '.[anomaly]'      # numpy, pillow, torch, transformers

Usage:

  python -m platesentry.anomaly report \\
      --captures data/captures/bedside-phone-holder --dataset data/dataset \\
      --out data/anomaly
  python -m platesentry.anomaly score --model data/anomaly/model.npz frame1.jpg ...
  python -m platesentry.anomaly evaluate --captures data/captures/test-a-air-printing

`report` embeds all frames (cached in <out>/embeddings.npz), holds out
contiguous time blocks, fits on the rest, and prints the score distribution on
the held-out ok frames. It only reports what can be measured from ok frames.
"""

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover - exercised only without the extra
    np = None  # type: ignore[assignment]

DEFAULT_MODEL = "facebook/dinov2-small"
# Full 16:9 field of view, both sides a multiple of DINOv2's 14-pixel patches.
# A center crop would cut away the sides of the plate.
INPUT_SIZE = {"height": 224, "width": 392}


def _require_numpy() -> None:
    if np is None:
        raise RuntimeError("numpy is required: pip install -e '.[anomaly]'")


# ---------------------------------------------------------------------------
# Frames

def _time_from_name(name: str) -> Optional[float]:
    """20261201-133645.jpg or 20261201-133645-621.jpg -> epoch seconds (local time)."""
    stem = os.path.splitext(os.path.basename(name))[0]
    parts = stem.split("-")
    try:
        t = time.mktime(time.strptime(parts[0] + "-" + parts[1], "%Y%m%d-%H%M%S"))
    except (IndexError, ValueError):
        return None
    if len(parts) > 2 and parts[2].isdigit():
        t += int(parts[2]) / 1000.0
    return t


def _int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def load_captures(root: str, labels: Sequence[str] = ("ok",)) -> List[Dict[str, Any]]:
    """Frames listed in <root>/index.csv (file,time,layer,total_layers,percent[,label,problem]).

    Without a label column every frame counts as "ok" (a capture of a good
    print). With one, only rows whose label is in `labels` are returned.
    """
    out = []
    with open(os.path.join(root, "index.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = (row.get("label") or "ok").strip().lower() if "label" in row else "ok"
            if label not in labels:
                continue
            t = _int(row.get("time"))
            out.append({"path": os.path.join(root, row["file"]), "time": float(t) if t is not None
                        else _time_from_name(row["file"]), "layer": _int(row.get("layer")),
                        "total_layers": _int(row.get("total_layers")), "label": label,
                        "problem": (row.get("problem") or "").strip(), "source": "captures"})
    return out


def load_dataset(root: str, labels: Sequence[str] = ("ok",)) -> List[Dict[str, Any]]:
    """Rows of <root>/labels.csv (the record_frames format) whose label is in `labels`."""
    out = []
    with open(os.path.join(root, "labels.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = (row.get("label") or "").strip().lower()
            if label not in labels:
                continue
            out.append({"path": os.path.join(root, row["file"]), "time": _time_from_name(row["file"]),
                        "layer": _int(row.get("layer")), "total_layers": _int(row.get("total_layers")),
                        "label": label, "problem": (row.get("problem") or "").strip(), "source": "dataset"})
    return out


def time_block_split(times: Sequence[float], n_blocks: int = 10, holdout_every: int = 5,
                     gap_s: float = 120.0) -> Tuple[List[int], List[int]]:
    """Splits frames into train and held-out indices by contiguous time blocks.

    Frames 10 s apart are near duplicates, so a random split would put the
    twin of every test frame in the training set. Instead the time range is cut
    into `n_blocks` equal blocks and every `holdout_every`-th block (starting
    with block holdout_every // 2) is held out, which spreads the test set over
    the print (different part heights). Training frames closer than `gap_s` to
    any held-out frame are dropped.
    """
    if not times:
        return [], []
    lo, hi = min(times), max(times)
    width = (hi - lo) / n_blocks or 1.0
    held = []
    for i, t in enumerate(times):
        block = min(int((t - lo) / width), n_blocks - 1)
        if block % holdout_every == holdout_every // 2:
            held.append(i)
    held_set = set(held)
    held_times = [times[i] for i in held]
    train = []
    for i, t in enumerate(times):
        if i in held_set:
            continue
        if held_times and min(abs(t - h) for h in held_times) < gap_s:
            continue
        train.append(i)
    return train, held


# ---------------------------------------------------------------------------
# Scoring

def l2_normalize(x: "np.ndarray") -> "np.ndarray":
    _require_numpy()
    x = np.asarray(x, dtype=np.float32)
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norm, 1e-12)


class KnnScorer:
    """Mean cosine distance to the k nearest embeddings of good frames."""

    def __init__(self, k: int = 5):
        self.k = k
        self.bank: Optional["np.ndarray"] = None
        self.times: Optional["np.ndarray"] = None
        self.threshold: Optional[float] = None
        self.meta: Dict[str, Any] = {}

    def fit(self, embeddings: "np.ndarray", times: Optional[Sequence[float]] = None) -> "KnnScorer":
        _require_numpy()
        self.bank = l2_normalize(embeddings)
        if len(self.bank) < self.k:
            raise ValueError("need at least k=%d good frames, got %d" % (self.k, len(self.bank)))
        self.times = None if times is None else np.asarray(times, dtype=np.float64)
        return self

    def score(self, embeddings: "np.ndarray", times: Optional[Sequence[float]] = None,
              exclude_within_s: float = 0.0) -> "np.ndarray":
        """Scores (0 = identical to a good frame, up to 2). With `times` and
        `exclude_within_s`, bank frames closer in time than that are ignored
        (used to score the training frames themselves without their twins)."""
        assert self.bank is not None, "fit() first"
        q = l2_normalize(np.atleast_2d(embeddings))
        dist = 1.0 - q @ self.bank.T
        if exclude_within_s > 0 and times is not None and self.times is not None:
            near = np.abs(np.asarray(times, dtype=np.float64)[:, None] - self.times[None, :]) < exclude_within_s
            dist = np.where(near, np.inf, dist)
        k = min(self.k, dist.shape[1])
        nearest = np.sort(dist, axis=1)[:, :k]
        if not np.all(np.isfinite(nearest)):
            raise ValueError("not enough bank frames outside the exclusion window")
        return nearest.mean(axis=1)

    def calibrate(self, quantile: float = 0.99, exclude_within_s: float = 120.0) -> float:
        """Sets the threshold at a quantile of the training frames' own scores,
        each scored without bank frames from the surrounding `exclude_within_s`."""
        assert self.bank is not None and self.times is not None, "fit() with times first"
        scores = self.score(self.bank, self.times, exclude_within_s)
        self.threshold = float(np.quantile(scores, quantile))
        self.meta.update(calibration_quantile=quantile, calibration_exclude_s=exclude_within_s)
        return self.threshold

    def save(self, path: str) -> None:
        assert self.bank is not None
        np.savez_compressed(path, bank=self.bank, times=self.times if self.times is not None else np.zeros(0),
                            k=self.k, threshold=np.nan if self.threshold is None else self.threshold,
                            meta=json.dumps(self.meta))

    @classmethod
    def load(cls, path: str) -> "KnnScorer":
        _require_numpy()
        data = np.load(path, allow_pickle=False)
        s = cls(int(data["k"]))
        s.bank = data["bank"]
        s.times = data["times"] if data["times"].size else None
        thr = float(data["threshold"])
        s.threshold = None if np.isnan(thr) else thr
        s.meta = json.loads(str(data["meta"]))
        return s


def temporal_changes(embeddings: "np.ndarray", times: Sequence[float], lag_s: float,
                     tolerance_s: float = 15.0) -> List[Tuple[int, int, float]]:
    """Cosine distance between each frame and the frame about `lag_s` earlier.

    This is the two-frame feature for detachment (a sudden large change) and
    air printing (no change although layers keep advancing). Returns
    (earlier_index, later_index, distance) for pairs whose time difference is
    within `tolerance_s` of `lag_s`.
    """
    _require_numpy()
    e = l2_normalize(embeddings)
    t = np.asarray(times, dtype=np.float64)
    order = np.argsort(t)
    out = []
    for pos, j in enumerate(order):
        target = t[j] - lag_s
        best, best_diff = None, tolerance_s
        for i in order[:pos]:
            d = abs(t[i] - target)
            if d <= best_diff:
                best, best_diff = int(i), d
        if best is not None:
            out.append((best, int(j), float(1.0 - e[best] @ e[j])))
    return out


def summarize(values: Sequence[float]) -> Dict[str, Any]:
    _require_numpy()
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"n": 0}
    q = np.quantile(v, [0.0, 0.05, 0.5, 0.95, 0.99, 1.0])
    return {"n": int(v.size), "mean": round(float(v.mean()), 5), "min": round(float(q[0]), 5),
            "p05": round(float(q[1]), 5), "p50": round(float(q[2]), 5), "p95": round(float(q[3]), 5),
            "p99": round(float(q[4]), 5), "max": round(float(q[5]), 5)}


# ---------------------------------------------------------------------------
# Embedding (heavy dependencies, imported lazily)

class Dinov2Embedder:
    """Frozen DINOv2 features: [CLS token, mean of patch tokens], concatenated."""

    def __init__(self, model: str = DEFAULT_MODEL, device: Optional[str] = None, batch_size: int = 16):
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModel
        except ImportError as exc:
            raise RuntimeError("torch and transformers are required: pip install -e '.[anomaly]'") from exc
        self.torch = torch
        if device is None:
            device = "mps" if torch.backends.mps.is_available() else (
                "cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self.batch_size = batch_size
        self.name = model
        self.processor = AutoImageProcessor.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(device).eval()

    def embed_paths(self, paths: Sequence[str], progress: bool = False) -> "np.ndarray":
        from PIL import Image
        torch = self.torch
        out = []
        for start in range(0, len(paths), self.batch_size):
            images = []
            for p in paths[start:start + self.batch_size]:
                with Image.open(p) as im:
                    images.append(im.convert("RGB"))
            inputs = self.processor(images=images, return_tensors="pt", do_center_crop=False, size=INPUT_SIZE)
            with torch.inference_mode():
                hidden = self.model(pixel_values=inputs["pixel_values"].to(self.device)).last_hidden_state
            feats = torch.cat([hidden[:, 0], hidden[:, 1:].mean(dim=1)], dim=1)
            out.append(feats.float().cpu().numpy())
            if progress:
                print("  embedded %d/%d" % (min(start + self.batch_size, len(paths)), len(paths)),
                      file=sys.stderr, end="\r")
        if progress:
            print(file=sys.stderr)
        return np.concatenate(out, axis=0)


def embed_cached(frames: List[Dict[str, Any]], cache: str, model: str = DEFAULT_MODEL,
                 embedder: Any = None) -> "np.ndarray":
    """Embeds frames, reusing <cache> (npz keyed by path and model) when it matches."""
    paths = [f["path"] for f in frames]
    if os.path.isfile(cache):
        data = np.load(cache, allow_pickle=False)
        if str(data["model"]) == model and list(data["paths"]) == paths:
            return data["embeddings"]
    embedder = embedder or Dinov2Embedder(model)
    t = time.time()
    emb = embedder.embed_paths(paths, progress=True)
    print("Embedded %d frames in %.1f s (%.0f ms/frame)" % (len(paths), time.time() - t,
          1000 * (time.time() - t) / max(len(paths), 1)), file=sys.stderr)
    os.makedirs(os.path.dirname(os.path.abspath(cache)), exist_ok=True)
    np.savez_compressed(cache, embeddings=emb, paths=np.array(paths), model=model)
    return emb


# ---------------------------------------------------------------------------
# Report

def build_report(frames: List[Dict[str, Any]], emb: "np.ndarray", k: int = 5, quantile: float = 0.99,
                 gap_s: float = 120.0, lags: Sequence[float] = (60.0, 180.0)) -> Tuple[Dict[str, Any], KnnScorer]:
    times = [f["time"] for f in frames]
    train, held = time_block_split(times, gap_s=gap_s)
    scorer = KnnScorer(k).fit(emb[train], [times[i] for i in train])
    threshold = scorer.calibrate(quantile, exclude_within_s=gap_s)
    held_scores = scorer.score(emb[held]) if held else np.zeros(0)
    over = [i for i, s in zip(held, held_scores) if s > threshold]
    report: Dict[str, Any] = {
        "frames": len(frames),
        "sources": {s: sum(f["source"] == s for f in frames) for s in sorted({f["source"] for f in frames})},
        "train_frames": len(train), "held_out_frames": len(held),
        "dropped_gap_frames": len(frames) - len(train) - len(held),
        "k": k, "threshold": round(threshold, 5), "threshold_quantile": quantile,
        "held_out_scores": summarize(held_scores),
        "held_out_over_threshold": len(over),
        "held_out_over_threshold_rate": round(len(over) / len(held), 4) if held else None,
        "held_out_over_threshold_files": [os.path.basename(frames[i]["path"]) for i in over],
        "held_out_layers": [min(frames[i]["layer"] or 0 for i in held), max(frames[i]["layer"] or 0 for i in held)]
        if held else None,
        "temporal_change": {},
        "note": "All frames are ok frames from a single successful print. No failure frames exist yet, "
                "so detection rates cannot be measured.",
    }
    # Temporal changes within the captures only (regular 10 s spacing, no mixing of the two cameras' streams).
    cap = [i for i, f in enumerate(frames) if f["source"] == "captures"]
    if cap:
        for lag in lags:
            pairs = temporal_changes(emb[cap], [times[i] for i in cap], lag)
            report["temporal_change"]["lag_%ds" % lag] = summarize([d for _, _, d in pairs])
    scorer.meta.update(train_frames=len(train))
    return report, scorer


def auroc(positive: Sequence[float], negative: Sequence[float]) -> Optional[float]:
    """Probability that a random failure frame scores above a random ok frame (ties count half)."""
    if not positive or not negative:
        return None
    pos = np.asarray(positive, dtype=np.float64)[:, None]
    neg = np.asarray(negative, dtype=np.float64)[None, :]
    return round(float((pos > neg).mean() + 0.5 * (pos == neg).mean()), 4)


def extend_bank(scorer: KnnScorer, embeddings: "np.ndarray", times: Sequence[float],
                exclude_within_s: float = 120.0) -> KnnScorer:
    """A new scorer whose bank also holds `embeddings`, with the threshold
    recalibrated the same way as the original (same quantile)."""
    assert scorer.bank is not None and scorer.times is not None, "model saved without frame times"
    out = KnnScorer(scorer.k).fit(np.vstack([scorer.bank, embeddings]),
                                  np.concatenate([scorer.times, np.asarray(times, dtype=np.float64)]))
    out.meta = dict(scorer.meta)
    out.calibrate(float(scorer.meta.get("calibration_quantile", 0.99)), exclude_within_s)
    return out


def evaluate_labeled(frames: List[Dict[str, Any]], scores: Sequence[float], threshold: float,
                     run: int = 3) -> Dict[str, Any]:
    """Score statistics per label, flag rates, and the delay until the first
    flag and the first `run` flags in a row after the first failure frame."""
    scores = [float(x) for x in scores]
    out: Dict[str, Any] = {"threshold": round(threshold, 5), "run": run}
    for label in ("ok", "failure"):
        s = [sc for f, sc in zip(frames, scores) if f["label"] == label]
        flagged = int(sum(x > threshold for x in s))
        out[label] = {"scores": summarize(s), "flagged": flagged,
                      "flagged_rate": round(flagged / len(s), 4) if s else None}
    order = sorted(range(len(frames)), key=lambda i: frames[i]["time"])
    fail = [i for i in order if frames[i]["label"] == "failure"]
    onset = frames[fail[0]]["time"] if fail else None
    first = first_run = None
    streak = 0
    for i in order:
        if onset is None or frames[i]["time"] < onset:
            continue
        hit = scores[i] > threshold
        streak = streak + 1 if hit else 0
        if hit and first is None:
            first = frames[i]["time"] - onset
        if streak >= run and first_run is None:
            first_run = frames[i]["time"] - onset
    out["seconds_to_first_flag"] = None if first is None else round(first, 1)
    out["seconds_to_alert"] = None if first_run is None else round(first_run, 1)
    # Runs of `run` flagged ok frames in a row: alerts the live rule would have raised on good frames.
    streak, ok_alerts = 0, 0
    for i in order:
        if frames[i]["label"] != "ok":
            continue
        streak = streak + 1 if scores[i] > threshold else 0
        if streak == run:
            ok_alerts += 1
    out["ok_alerts"] = ok_alerts
    out["auroc"] = auroc([sc for f, sc in zip(frames, scores) if f["label"] == "failure"],
                         [sc for f, sc in zip(frames, scores) if f["label"] == "ok"])
    return out


def _cmd_evaluate(args: argparse.Namespace) -> int:
    scorer = KnnScorer.load(args.model)
    assert scorer.threshold is not None, "model has no threshold; run report first"
    model = scorer.meta.get("model") or DEFAULT_MODEL
    frames: List[Dict[str, Any]] = []
    for root in args.captures or []:
        frames += load_captures(root, labels=("ok", "failure"))
    if args.dataset:
        frames += load_dataset(args.dataset, labels=("ok", "failure"))
    frames = [f for f in frames if f["time"] is not None and os.path.isfile(f["path"])]
    if args.job_after:
        frames = [f for f in frames if f["time"] >= time.mktime(time.strptime(args.job_after, "%Y%m%d-%H%M%S"))]
    if not frames:
        print("No labeled frames", file=sys.stderr)
        return 1
    frames.sort(key=lambda f: f["time"])
    emb = embed_cached(frames, os.path.join(args.out, "eval-embeddings.npz"), model)
    bank_info: Dict[str, Any] = {"base_frames": int(len(scorer.bank))}
    extra_emb, extra_times = [], []
    for root in args.bank_extra or []:
        good = [f for f in load_captures(root) if f["time"] is not None and os.path.isfile(f["path"])]
        name = os.path.basename(os.path.normpath(root))
        extra_emb.append(embed_cached(good, os.path.join(args.out, "bank-%s.npz" % name), model))
        extra_times += [f["time"] for f in good]
        bank_info[name] = len(good)
    if args.self_bank_layers is not None:
        own = [i for i, f in enumerate(frames)
               if f["label"] == "ok" and f["layer"] is not None and f["layer"] <= args.self_bank_layers]
        extra_emb.append(emb[own])
        extra_times += [frames[i]["time"] for i in own]
        bank_info["own_frames_up_to_layer_%d" % args.self_bank_layers] = len(own)
        keep = [i for i in range(len(frames)) if i not in set(own)]
        frames, emb = [frames[i] for i in keep], emb[keep]
    if extra_emb:
        scorer = extend_bank(scorer, np.vstack(extra_emb), extra_times)
    scores = scorer.score(emb)
    result = {"model": model, "frames": len(frames), "bank": bank_info, **evaluate_labeled(frames, scores, scorer.threshold, args.run),
              "per_frame": [{"file": os.path.basename(f["path"]), "source": f["source"], "label": f["label"],
                             "layer": f["layer"], "score": round(float(sc), 5)} for f, sc in zip(frames, scores)]}
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "evaluate.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "per_frame"}, indent=2))
    print("Per-frame scores saved to", path)
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    frames: List[Dict[str, Any]] = []
    if args.captures:
        frames += load_captures(args.captures)
    if args.dataset:
        frames += load_dataset(args.dataset)
    frames = [f for f in frames if f["time"] is not None and os.path.isfile(f["path"])]
    if len(frames) < 20:
        print("Need at least 20 ok frames, found %d" % len(frames), file=sys.stderr)
        return 1
    frames.sort(key=lambda f: f["time"])
    emb = embed_cached(frames, os.path.join(args.out, "embeddings.npz"), args.model)
    report, scorer = build_report(frames, emb, k=args.k, quantile=args.quantile, gap_s=args.gap)
    report["model"] = args.model
    scorer.meta["model"] = args.model
    os.makedirs(args.out, exist_ok=True)
    scorer.save(os.path.join(args.out, "model.npz"))
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    return 0


def _cmd_score(args: argparse.Namespace) -> int:
    scorer = KnnScorer.load(args.model)
    embedder = Dinov2Embedder(scorer.meta.get("model") or DEFAULT_MODEL)
    scores = scorer.score(embedder.embed_paths(args.files))
    for path, s in zip(args.files, scores):
        flag = "" if scorer.threshold is None else ("  ANOMALY" if s > scorer.threshold else "")
        print("%.5f  %s%s" % (s, path, flag))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    _require_numpy()
    ap = argparse.ArgumentParser(prog="python -m platesentry.anomaly", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="embed ok frames, fit on train blocks, score held-out blocks")
    r.add_argument("--captures", help="directory with index.csv and frames (all ok)")
    r.add_argument("--dataset", help="record_frames dataset directory with labels.csv")
    r.add_argument("--out", default="data/anomaly", help="output directory (default: data/anomaly)")
    r.add_argument("--model", default=DEFAULT_MODEL)
    r.add_argument("-k", type=int, default=5)
    r.add_argument("--quantile", type=float, default=0.99, help="threshold quantile of train scores")
    r.add_argument("--gap", type=float, default=120.0, help="seconds kept between train and held-out frames")
    s = sub.add_parser("score", help="score image files with a saved model")
    s.add_argument("--model", default="data/anomaly/model.npz")
    s.add_argument("files", nargs="+")
    e = sub.add_parser("evaluate", help="score labeled ok/failure frames with a saved model")
    e.add_argument("--model", default="data/anomaly/model.npz")
    e.add_argument("--captures", action="append", help="capture directory with label column (repeatable)")
    e.add_argument("--dataset", help="record_frames dataset directory with labels.csv")
    e.add_argument("--job-after", metavar="YYYYmmdd-HHMMSS", help="only frames at or after this time")
    e.add_argument("--run", type=int, default=3, help="flags in a row for an alert (default 3)")
    e.add_argument("--bank-extra", action="append", metavar="DIR",
                   help="add the ok frames of another capture to the bank and recalibrate (repeatable)")
    e.add_argument("--self-bank-layers", type=int, metavar="N",
                   help="add the evaluated print's own ok frames up to layer N to the bank and leave them out "
                        "of the evaluation (per-print reference)")
    e.add_argument("--out", default="data/anomaly")
    args = ap.parse_args(argv)
    return {"report": _cmd_report, "score": _cmd_score, "evaluate": _cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
