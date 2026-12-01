"""Offline evaluation of models and prompts on a labeled frame dataset.

  platesentry --eval data/dataset --models gemma3:4b,qwen2.5vl:3b --ablate-reference

Each labeled frame is analyzed again with every model (and, with
--ablate-reference, both with and without the 3MF reference). A frame counts as
flagged when the verdict is "failure" with at least `min_confidence`, which is
exactly how the live monitor counts a failure.
"""

import json
import os
import statistics
import time
from typing import Any, Callable, Dict, List, Optional

from .project import expected_height, read_project


def _int(value: Any) -> Optional[int]:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _context(row: Dict[str, str]) -> Dict[str, Any]:
    return {"layer": _int(row.get("layer")), "total_layers": _int(row.get("total_layers")),
            "percent": _int(row.get("percent"))}


def run_variant(rows: List[Dict[str, str]], root: str, analyze: Callable[..., Dict[str, Any]],
                use_reference: bool) -> List[Dict[str, Any]]:
    """Runs one model/setting over all rows and returns per-frame predictions."""
    refs: Dict[str, Optional[Dict[str, Any]]] = {}
    out = []
    for row in rows:
        with open(os.path.join(root, row["file"]), "rb") as f:
            frame = f.read()
        status = _context(row)
        ref = None
        if use_reference and row.get("reference"):
            if row["reference"] not in refs:
                path = os.path.join(root, row["reference"])
                refs[row["reference"]] = read_project(path) if os.path.isfile(path) else None
            ref = refs[row["reference"]]
        height = expected_height(ref, status["layer"], status["total_layers"], status["percent"])
        t = time.time()
        try:
            res = analyze(frame, status, ref, height)
        except Exception as exc:  # keep going; count as an error
            res = {"verdict": "error", "problem": "other", "confidence": 0.0, "reason": str(exc)}
        out.append({
            "file": row["file"], "label": row["label"].strip().lower(), "problem": (row.get("problem") or "").strip(),
            "verdict": res.get("verdict"), "predicted_problem": res.get("problem"),
            "confidence": float(res.get("confidence") or 0.0), "latency_s": round(time.time() - t, 2),
            "reason": res.get("reason", ""),
            "observation": res.get("observation", ""),
            "crop_source": res.get("crop_source", ""),
            "crops": res.get("crops") or ([res["crop"]] if res.get("crop") else []),
        })
    return out


def metrics(preds: List[Dict[str, Any]], min_confidence: float) -> Dict[str, Any]:
    tp = fp = fn = tn = 0
    uncertain = errors = 0
    problem_hits = problem_total = 0
    for p in preds:
        flagged = p["verdict"] == "failure" and p["confidence"] >= min_confidence
        failure = p["label"] == "failure"
        uncertain += p["verdict"] == "uncertain"
        errors += p["verdict"] == "error"
        if failure and flagged:
            tp += 1
            if p["problem"]:
                problem_total += 1
                problem_hits += p["problem"] == p["predicted_problem"]
        elif failure:
            fn += 1
        elif flagged:
            fp += 1
        else:
            tn += 1
    latencies = sorted(p["latency_s"] for p in preds) or [0.0]

    def ratio(a: int, b: int) -> Optional[float]:
        return round(a / b, 3) if b else None

    precision, recall = ratio(tp, tp + fp), ratio(tp, tp + fn)
    f1 = round(2 * precision * recall / (precision + recall), 3) if precision and recall else None
    return {
        "frames": len(preds), "failures": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall, "f1": f1,
        "false_alarm_rate": ratio(fp, fp + tn), "uncertain_rate": ratio(uncertain, len(preds)),
        "problem_accuracy": ratio(problem_hits, problem_total), "errors": errors,
        "latency_mean_s": round(statistics.mean(latencies), 2),
        "latency_p95_s": latencies[min(len(latencies) - 1, int(0.95 * len(latencies)))],
    }


def _fmt(v: Any) -> str:
    if v is None:
        return "–"
    return "%.2f" % v if isinstance(v, float) else str(v)


def markdown_table(results: List[Dict[str, Any]]) -> str:
    cols = [("Model", "model"), ("Reference", "reference"), ("Precision", "precision"), ("Recall", "recall"),
            ("F1", "f1"), ("False alarms", "false_alarm_rate"), ("Uncertain", "uncertain_rate"),
            ("Problem acc.", "problem_accuracy"), ("Latency p95 (s)", "latency_p95_s")]
    lines = ["| " + " | ".join(c[0] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in results:
        row = dict(r["metrics"], model=r["model"], reference="yes" if r["reference"] else "no")
        lines.append("| " + " | ".join(_fmt(row[k]) for _, k in cols) + " |")
    return "\n".join(lines)


def evaluate(rows: List[Dict[str, str]], root: str, models: List[str],
             make_analyzer: Callable[[str], Callable[..., Dict[str, Any]]], min_confidence: float,
             ablate_reference: bool = False, use_reference: bool = True) -> List[Dict[str, Any]]:
    settings = [True, False] if ablate_reference else [use_reference]
    results = []
    for model in models:
        analyze = make_analyzer(model)
        for ref in settings:
            preds = run_variant(rows, root, analyze, ref)
            results.append({"model": model, "reference": ref, "metrics": metrics(preds, min_confidence),
                            "predictions": preds})
    return results


def save_results(results: List[Dict[str, Any]], root: str, min_confidence: float) -> str:
    path = os.path.join(root, "eval-%s.json" % time.strftime("%Y%m%d-%H%M%S"))
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"min_confidence": min_confidence, "results": results}, f, ensure_ascii=False, indent=2)
    return path
