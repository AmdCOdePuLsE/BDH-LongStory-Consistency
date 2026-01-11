from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    head_path = root / "results" / "bdh_head.pkl"
    if not head_path.exists():
        raise SystemExit(f"Missing head: {head_path}")

    with head_path.open("rb") as f:
        head = pickle.load(f)

    # Import config from the project code directory.
    sys.path.insert(0, str(root / "code"))
    import config as cfg  # type: ignore

    neuron_concept_map = cfg.NEURON_CONCEPT_MAP
    ordered_concepts = [neuron_concept_map[k] for k in sorted(neuron_concept_map.keys())]

    def vec_from_features(features: dict) -> np.ndarray:
        base = [
            float(features.get("mean_divergence", 0.0)),
            float(features.get("max_divergence", 0.0)),
            float(features.get("std_divergence", 0.0)),
            float(features.get("num_high_divergence", 0.0)),
            float(features.get("num_violations", 0.0)),
        ]
        concept_vals = [
            float((features.get("concept_neuron_values") or {}).get(c, 0.0)) for c in ordered_concepts
        ]
        return np.asarray(base + concept_vals, dtype=np.float32)

    xs: list[np.ndarray] = []
    ids: list[int] = []
    for p in sorted((root / "results" / "detailed_analysis").glob("story_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        features = d.get("features")
        if not features:
            continue
        xs.append(vec_from_features(features))
        ids.append(int(d.get("story_id")))

    x = np.vstack(xs)

    if hasattr(head, "predict_proba"):
        proba = head.predict_proba(x)[:, 1]
    elif hasattr(head, "decision_function"):
        raw = head.decision_function(x)
        proba = 1.0 / (1.0 + np.exp(-raw))
    else:
        pred = head.predict(x)
        proba = np.where(pred == 1, 0.75, 0.25)

    feat_std = np.std(x, axis=0)

    print("X shape", x.shape)
    print("feature std min/max", float(feat_std.min()), float(feat_std.max()))
    print("feature std first10", feat_std[:10].tolist())
    print("proba min/mean/max/std", float(proba.min()), float(proba.mean()), float(proba.max()), float(proba.std()))
    print("unique probs (rounded 6dp)", len(set(np.round(proba, 6))))

    order = np.argsort(proba)
    for idx in list(order[:3]) + list(order[-3:]):
        print("story", ids[idx], "proba", float(proba[idx]))


if __name__ == "__main__":
    main()
