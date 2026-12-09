"""Evaluation: the clinical and text metrics, the floors, the seeing checks, and the seed table.

The floor rows are not optional. IU-Xray is small and mostly normal, so "the most common training report"
and "the report of the nearest training image" must sit in every table; a model that does not beat them has
learned nothing.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import smallrl as base


def report(scorer, hyps, studies, train_reports) -> dict:
    """Clinical metrics first, then text metrics, then bootstrap intervals. Delegated to `smallrl`."""
    return base.evaluate(scorer, hyps, studies, train_reports)


def floors(feats, splits) -> dict:
    """The two floor reports for the test split."""
    return base.floor_reports(feats, splits)


def seeing(w, tok, p_ids, feats, studies, scorer, hyps) -> dict:
    """Seeing versus wording: visual benefit under a swapped image, label flip rate, blank-image output."""
    return base.seeing_checks(w, tok, p_ids, feats, studies, scorer, hyps)


def seed_table(results_dir) -> dict:
    """Group every result file by (stage, algo, reward, decoder) and report mean, s.d. and n.

    Why this exists: a 30-run study found run-to-run variation larger than the differences between methods,
    and one hyperparameter moved a single seed by 30 points (2612.04560). A difference smaller than the
    reported s.d. is not claimed anywhere in the paper.
    """
    groups = {}
    for path in sorted(Path(results_dir).glob("*.json")):
        try:
            data = json.loads(path.read_text())
        except json.JSONDecodeError:
            continue
        metrics = data.get("metrics") or {}
        key = (data.get("stage"), data.get("algo"), "+".join(data.get("rewards", []) or []), data.get("decoder"))
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                groups.setdefault((key, name), []).append(float(value))
    table = {}
    for (key, name), values in groups.items():
        arr = np.array(values, np.float64)
        table.setdefault("/".join(str(k) for k in key), {})[name] = {
            "n": len(arr), "mean": round(float(arr.mean()), 4),
            "sd": round(float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, 4),
            "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}
    return table
