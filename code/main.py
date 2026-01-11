"""End-to-end KDSH Track B pipeline using Baby Dragon Hatchling (BDH)."""

from __future__ import annotations

import argparse
import json
import logging
import pickle
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

from baseline_analyzer import BaselineAnalyzer
from config import (
    BASELINE_DIR,
    CSV_DIR,
    DETAILED_ANALYSIS_DIR,
    DOSSIER_DIR,
    RESULTS_DIR,
    CONSISTENCY_THRESHOLD,
    ensure_directories,
    setup_logging,
)
from data_loader import DataLoader
from evidence_generator import EvidenceGenerator
from sequential_bdh_reasoner import SequentialBDHReasoner, StoryFeatures
from bdh_integration import BDHModel
from supervised_bdh_scorer import SupervisedBDHScorer

logger = logging.getLogger(__name__)


def _build_submission_rationale(analysis: Dict[str, Any]) -> str:
    """Build a short (1–2 line) rationale for the submission CSV.

    Must be concise and evidence-aware. Prefer pointing to explicit signals:
    - evidence coverage
    - constraint violations count
    - confidence
    """
    pred = int(analysis.get("bdh_prediction", -1))
    conf = float(analysis.get("bdh_confidence", 0.0))
    violations = analysis.get("violations_detected") or analysis.get("violation_signals") or []
    v_count = len(violations) if isinstance(violations, list) else int(violations) if violations else 0

    coverage = analysis.get("evidence_coverage") or {}
    num_claims = int(coverage.get("num_claims", 0) or 0)
    rel_claims = int(coverage.get("relevant_claims", 0) or 0)

    if num_claims > 0 and rel_claims == 0:
        # Explicitly acknowledge lack of textual grounding.
        base = "No directly relevant novel excerpts retrieved for backstory claims; prediction is weakly supported."
    elif num_claims > 0:
        base = f"Retrieved relevant excerpts for {rel_claims}/{num_claims} claims; decision uses BDH state evolution + evidence."  # noqa: E501
    else:
        base = "No concrete backstory claims extracted; decision relies on BDH state evolution signals."

    if v_count > 0 and pred == 0:
        tail = f" Detected {v_count} BDH violation signal(s)."
    elif v_count == 0 and pred == 1:
        tail = " No BDH violation signals detected."
    else:
        tail = ""

    base = (base + tail).strip()
    base = base.replace("\n", " ")

    # Keep it short and stable in CSV.
    return f"{base} (conf={conf:.0%})"


def _find_label_column(columns: List[str]) -> Optional[str]:
    """Return the label column name if present."""
    candidates = ["label", "consistent", "is_consistent", "y"]
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _normalize_label(value: Any) -> Optional[int]:
    """Normalize label values to {0,1} if possible."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None

    if isinstance(value, (int, np.integer)):
        return int(value)

    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "consistent"}:
        return 1
    if s in {"0", "false", "no", "inconsistent", "contradict", "contradiction"}:
        return 0
    # common variants
    if "consist" in s:
        return 1
    if "contrad" in s or "inconsist" in s:
        return 0
    return None


def _chunk_text_words(text: str, chunk_size: int = 1000, overlap: int = 100) -> List[str]:
    """Chunk text by words with overlap (mirrors reasoner settings)."""
    words = text.split()
    if not words:
        return []
    step = max(1, chunk_size - overlap)
    chunks: List[str] = []
    for i in range(0, len(words), step):
        part = words[i : i + chunk_size]
        if part:
            chunks.append(" ".join(part))
    return chunks


def _precompute_book_chunks(bdh: BDHModel, narrative_text: str) -> List[Dict[str, Any]]:
    """Precompute raw_state + metrics for each narrative chunk (book-level cache)."""
    chunks = _chunk_text_words(narrative_text)
    precomputed: List[Dict[str, Any]] = []
    for idx, chunk in enumerate(chunks):
        raw_state, metrics = bdh.encode_chunk_raw_state(chunk)
        precomputed.append(
            {
                "chunk_idx": idx,
                "chunk_text": chunk[:200],
                "raw_state_cpu": raw_state.detach().cpu(),
                "metrics": metrics,
            }
        )
    return precomputed


def _load_bdh_head(path: Path) -> Any:
    """Load a persisted BDH classification head."""
    with path.open("rb") as f:
        return pickle.load(f)


def _save_bdh_head(head: Any, path: Path) -> None:
    """Persist a trained BDH classification head."""
    with path.open("wb") as f:
        pickle.dump(head, f)


def _score_with_head(head: Any, features: StoryFeatures) -> Tuple[float, int, float]:
    """Score a story using a supervised head.

    Returns:
        (score, prediction, confidence)
        - score is probability for class 1 when available, else a clipped decision function.
    """
    x = features.to_vector().reshape(1, -1)
    score: float

    if hasattr(head, "predict_proba"):
        score = float(head.predict_proba(x)[0, 1])
    elif hasattr(head, "decision_function"):
        raw = float(head.decision_function(x)[0])
        score = float(1.0 / (1.0 + np.exp(-raw)))
    else:
        # Fallback
        pred = int(head.predict(x)[0])
        score = 0.75 if pred == 1 else 0.25

    pred = 1 if score > CONSISTENCY_THRESHOLD else 0
    conf = float(np.clip(abs(score - CONSISTENCY_THRESHOLD) * 2.0, 0.0, 1.0))
    return float(np.clip(score, 0.0, 1.0)), pred, conf


def _score_vector_with_head(head: Any, feature_vector: List[float]) -> Tuple[float, int, float]:
    """Score using a head given a raw feature vector."""
    x = np.asarray(feature_vector, dtype=np.float32).reshape(1, -1)
    if hasattr(head, "predict_proba"):
        score = float(head.predict_proba(x)[0, 1])
    elif hasattr(head, "decision_function"):
        raw = float(head.decision_function(x)[0])
        score = float(1.0 / (1.0 + np.exp(-raw)))
    else:
        pred = int(head.predict(x)[0])
        score = 0.75 if pred == 1 else 0.25

    pred = 1 if score > CONSISTENCY_THRESHOLD else 0
    conf = float(np.clip(abs(score - CONSISTENCY_THRESHOLD) * 2.0, 0.0, 1.0))
    return float(np.clip(score, 0.0, 1.0)), pred, conf


def _rewrite_story_outputs_with_head(
    story_id: int,
    backstory: str,
    narrative: str,
    head: Any,
    feature_vector: List[float],
) -> Tuple[float, int, float]:
    """Update saved analysis JSON + dossier to reflect head-based scoring."""
    score, pred, conf = _score_vector_with_head(head, feature_vector)

    analysis_path = DETAILED_ANALYSIS_DIR / f"story_{story_id}.json"
    if analysis_path.exists():
        analysis_data = json.loads(analysis_path.read_text(encoding="utf-8"))
    else:
        analysis_data = {"story_id": story_id}

    evolution = analysis_data.get("state_evolution", {})
    violations = analysis_data.get("violations_detected", [])

    # Evidence-aware calibration (same logic as in process_story)
    generator = EvidenceGenerator(backstory, narrative)
    claims, evidence_map, coverage = generator.get_evidence_map(max_claims=10, top_k=3)

    contradiction_hits = 0
    unsupported_claims = 0
    best_similarity = 0.0
    for entry in evidence_map or []:
        stances: List[str] = []
        for ev in entry.get("evidence", []) or []:
            try:
                best_similarity = max(best_similarity, float(ev.get("similarity", 0.0)))
            except Exception:
                pass
            s_up = str(ev.get("stance", "")).upper()
            stances.append(s_up)
            if s_up == "CONTRADICTS":
                contradiction_hits += 1

        # If every retrieved excerpt for this claim is UNSUPPORTED/NOT_RELEVANT,
        # treat the claim as ungrounded-in-detail (entities may be present, but
        # the specific asserted event is not supported by retrieved text).
        if stances and ("UNSUPPORTED" in stances) and all(s in {"UNSUPPORTED", "NOT_RELEVANT"} for s in stances):
            kt = generator._key_terms(str(entry.get("claim", "")))
            # Require specificity so we don't penalize generic background.
            if kt.get("years") or len(kt.get("proper_nouns") or []) >= 2:
                unsupported_claims += 1

    # Heuristic for "ungrounded" backstories: if the backstory claim is highly specific
    # (names/dates or many distinctive keywords) but retrieval cannot find any relevant
    # excerpt and similarities are uniformly low, treat as likely inconsistent.
    specific_claims = 0
    for c in claims or []:
        kt = generator._key_terms(str(c))
        if kt.get("years") or kt.get("proper_nouns") or len(kt.get("tokens") or []) >= 6:
            specific_claims += 1

    if contradiction_hits > 0:
        pred = 0
        score = float(min(float(score), CONSISTENCY_THRESHOLD - 1e-3))
        conf = float(max(float(conf), 0.75))
    if unsupported_claims > 0 and contradiction_hits == 0:
        pred = 0
        score = float(min(float(score), CONSISTENCY_THRESHOLD - 1e-3))
        # Keep confidence moderate: this is lack-of-support for specific claims,
        # not an explicit textual contradiction.
        conf = float(min(max(float(conf), 0.5), 0.7))
    if int(coverage.get("num_claims", 0)) > 0 and int(coverage.get("relevant_claims", 0)) == 0:
        if specific_claims > 0 and best_similarity < 0.04:
            pred = 0
            score = float(min(float(score), CONSISTENCY_THRESHOLD - 1e-3))
            # Keep confidence modest: this is "unsupported by text" not a direct contradiction.
            conf = float(min(max(float(conf), 0.45), 0.6))
        else:
            if len(violations) == 0:
                pred = 1
                score = float(max(float(score), CONSISTENCY_THRESHOLD))
            conf = float(min(float(conf), 0.35))

    analysis_data["bdh_prediction"] = int(pred)
    analysis_data["bdh_confidence"] = float(conf)
    analysis_data["bdh_consistency_score"] = float(score)
    analysis_data["evidence_coverage"] = coverage
    analysis_data["bdh_explanation"] = (
        "BDH Head + State Evolution Analysis:\n"
        f"  Head score (P[consistent]): {score:.3f}\n"
        f"  Mean divergence: {float(evolution.get('mean_divergence', 0.0)):.3f}\n"
        f"  Max divergence: {float(evolution.get('max_divergence', 0.0)):.3f}\n"
        f"  Constraint violations: {len(violations)}\n"
        f"  Prediction: {'CONSISTENT (1)' if pred == 1 else 'INCONSISTENT (0)'}\n"
        f"  Confidence: {conf:.0%}"
    )

    if int(coverage.get("num_claims", 0)) > 0 and int(coverage.get("relevant_claims", 0)) == 0:
        if pred == 0 and specific_claims > 0 and best_similarity < 0.04 and contradiction_hits == 0:
            analysis_data["bdh_explanation"] = (
                str(analysis_data["bdh_explanation"])
                + "\n"
                + "Evidence note: the extracted backstory claim(s) appear highly specific, but retrieval could not find any "
                + "directly relevant novel excerpts (very low similarity matches); treated as likely INCONSISTENT due to lack of grounding."
            )
        else:
            analysis_data["bdh_explanation"] = (
                str(analysis_data["bdh_explanation"])
                + "\n"
                + "Evidence note: retrieval found no directly relevant novel excerpts for the extracted backstory claims; "
                + "prediction treated as weakly supported by text and confidence capped."
            )

    if contradiction_hits > 0:
        analysis_data["bdh_explanation"] = (
            str(analysis_data["bdh_explanation"])
            + "\n"
            + f"Evidence note: found {contradiction_hits} excerpt(s) flagged as CONTRADICTS against backstory claims; "
            + "prediction set to INCONSISTENT based on explicit text anchors."
        )

    if unsupported_claims > 0 and contradiction_hits == 0:
        analysis_data["bdh_explanation"] = (
            str(analysis_data["bdh_explanation"])
            + "\n"
            + f"Evidence note: found {unsupported_claims} backstory claim(s) whose retrieved excerpts were all UNSUPPORTED/NOT_RELEVANT; "
            + "treated as likely INCONSISTENT due to specific claims lacking textual support."
        )

    analysis_path.write_text(json.dumps(analysis_data, indent=2), encoding="utf-8")

    dossier_text = generator.generate_dossier(evolution, score, pred, conf, violations)
    dossier_path = DOSSIER_DIR / f"story_{story_id}_dossier.txt"
    dossier_path.write_text(dossier_text, encoding="utf-8")

    return score, pred, conf


def process_story(
    story_id: int,
    backstory: str,
    narrative: str,
    baseline_analyzer: Optional[BaselineAnalyzer] = None,
    bdh_head: Any = None,
    supervised_bdh: Optional[SupervisedBDHScorer] = None,
    shared_bdh: Optional[BDHModel] = None,
    precomputed_chunks: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Process one story with BDH (sequential) and baseline comparator."""
    logger.info("\n%s", "=" * 80)
    logger.info("Processing Story %s", story_id)
    logger.info("%s", "=" * 80)
    logger.info("Backstory: %d chars, %d words", len(backstory), len(backstory.split()))
    logger.info("Narrative: %d chars, %d words", len(narrative), len(narrative.split()))

    try:
        reasoner = SequentialBDHReasoner(
            backstory,
            narrative,
            bdh_model=shared_bdh,
            precomputed_chunks=precomputed_chunks,
        )
        _ = reasoner.process_narrative_sequentially()

        evolution = reasoner.state_tracker.get_evolution_report()
        violations = reasoner.state_tracker.detect_constraint_violations(reasoner.constraints, threshold=0.5)

        features = reasoner.compute_features()

        # Score:
        # - if a supervised end-to-end BDH scorer is provided, use it (BDH+head trained on labels)
        # - else if sklearn head is present, use it
        # - else fall back to deterministic heuristic
        if supervised_bdh is not None:
            bdh_score, bdh_pred, bdh_conf = supervised_bdh.score_story(backstory, narrative)
            bdh_explanation = (
                "BDH End-to-End Supervised Analysis:\n"
                f"  Segment-avg score (P[consistent]): {bdh_score:.3f}\n"
                f"  Prediction: {'CONSISTENT (1)' if bdh_pred == 1 else 'INCONSISTENT (0)'}\n"
                f"  Confidence: {bdh_conf:.0%}"
            )
        elif bdh_head is not None:
            bdh_score, bdh_pred, bdh_conf = _score_with_head(bdh_head, features)
            bdh_explanation = (
                "BDH Head + State Evolution Analysis:\n"
                f"  Head score (P[consistent]): {bdh_score:.3f}\n"
                f"  Mean divergence: {float(evolution.get('mean_divergence', 0.0)):.3f}\n"
                f"  Max divergence: {float(evolution.get('max_divergence', 0.0)):.3f}\n"
                f"  Constraint violations: {len(violations)}\n"
                f"  Prediction: {'CONSISTENT (1)' if bdh_pred == 1 else 'INCONSISTENT (0)'}\n"
                f"  Confidence: {bdh_conf:.0%}"
            )
        else:
            bdh_score, bdh_explanation, bdh_pred, bdh_conf = reasoner.get_consistency_score()

        generator = EvidenceGenerator(backstory, narrative)
        # Evidence-aware calibration: retrieve excerpts for backstory claims.
        claims, evidence_map, coverage = generator.get_evidence_map(max_claims=10, top_k=3)

        # If we find an explicit, anchored contradiction signal in the retrieved excerpts,
        # allow predicting INCONSISTENT even if BDH state evolution is smooth.
        contradiction_hits = 0
        unsupported_claims = 0
        best_similarity = 0.0
        for entry in evidence_map or []:
            stances: List[str] = []
            for ev in entry.get("evidence", []) or []:
                try:
                    best_similarity = max(best_similarity, float(ev.get("similarity", 0.0)))
                except Exception:
                    pass
                s_up = str(ev.get("stance", "")).upper()
                stances.append(s_up)
                if s_up == "CONTRADICTS":
                    contradiction_hits += 1

            if stances and ("UNSUPPORTED" in stances) and all(s in {"UNSUPPORTED", "NOT_RELEVANT"} for s in stances):
                kt = generator._key_terms(str(entry.get("claim", "")))
                if kt.get("years") or len(kt.get("proper_nouns") or []) >= 2:
                    unsupported_claims += 1

        specific_claims = 0
        for c in claims or []:
            kt = generator._key_terms(str(c))
            if kt.get("years") or kt.get("proper_nouns") or len(kt.get("tokens") or []) >= 6:
                specific_claims += 1

        if contradiction_hits > 0:
            bdh_pred = 0
            bdh_score = float(min(float(bdh_score), CONSISTENCY_THRESHOLD - 1e-3))
            bdh_conf = float(max(float(bdh_conf), 0.75))
            bdh_explanation = (
                str(bdh_explanation)
                + "\n"
                + f"Evidence note: found {contradiction_hits} excerpt(s) flagged as CONTRADICTS against backstory claims; "
                + "prediction set to INCONSISTENT based on explicit text anchors."
            )
        if unsupported_claims > 0 and contradiction_hits == 0:
            bdh_pred = 0
            bdh_score = float(min(float(bdh_score), CONSISTENCY_THRESHOLD - 1e-3))
            bdh_conf = float(min(max(float(bdh_conf), 0.5), 0.7))
            bdh_explanation = (
                str(bdh_explanation)
                + "\n"
                + f"Evidence note: found {unsupported_claims} backstory claim(s) whose retrieved excerpts were all UNSUPPORTED/NOT_RELEVANT; "
                + "treated as likely INCONSISTENT due to specific claims lacking textual support."
            )
        if int(coverage.get("num_claims", 0)) > 0 and int(coverage.get("relevant_claims", 0)) == 0:
            # If claims are highly specific but retrieval matches are uniformly very weak,
            # treat as likely inconsistent due to lack of grounding in the primary text.
            if specific_claims > 0 and best_similarity < 0.04 and contradiction_hits == 0:
                bdh_pred = 0
                bdh_score = float(min(float(bdh_score), CONSISTENCY_THRESHOLD - 1e-3))
                bdh_conf = float(min(max(float(bdh_conf), 0.45), 0.6))
                bdh_explanation = (
                    str(bdh_explanation)
                    + "\n"
                    + "Evidence note: the extracted backstory claim(s) appear highly specific, but retrieval could not find any "
                    + "directly relevant novel excerpts (very low similarity matches); treated as likely INCONSISTENT due to lack of grounding."
                )
            else:
                # Default conservative behavior: absence of evidence is not a contradiction.
                if len(violations) == 0:
                    bdh_pred = 1
                    bdh_score = float(max(float(bdh_score), CONSISTENCY_THRESHOLD))
                bdh_conf = float(min(float(bdh_conf), 0.35))
                bdh_explanation = (
                    str(bdh_explanation)
                    + "\n"
                    + "Evidence note: retrieval found no directly relevant novel excerpts for the extracted backstory claims; "
                    + "prediction treated as weakly supported by text and confidence capped."
                )

        dossier_text = generator.generate_dossier(evolution, bdh_score, bdh_pred, bdh_conf, violations)

        baseline_score, baseline_pred = 0.5, 0
        if baseline_analyzer is not None:
            baseline_score, baseline_pred = baseline_analyzer.predict(backstory, narrative)

        analysis_path = DETAILED_ANALYSIS_DIR / f"story_{story_id}.json"
        analysis_data: Dict[str, Any] = {
            "story_id": story_id,
            "bdh_prediction": int(bdh_pred),
            "bdh_confidence": float(bdh_conf),
            "bdh_consistency_score": float(bdh_score),
            "bdh_explanation": bdh_explanation,
            "evidence_coverage": coverage,
            "baseline_prediction": int(baseline_pred),
            "baseline_score": float(baseline_score),
            "state_evolution": evolution,
            "violations_detected": violations,
            "features": asdict(features),
        }
        analysis_path.write_text(json.dumps(analysis_data, indent=2), encoding="utf-8")
        logger.info("✓ Saved analysis to %s", analysis_path)

        dossier_path = DOSSIER_DIR / f"story_{story_id}_dossier.txt"
        dossier_path.write_text(dossier_text, encoding="utf-8")
        logger.info("✓ Saved dossier to %s", dossier_path)

        return {
            "story_id": story_id,
            "bdh_prediction": int(bdh_pred),
            "bdh_confidence": float(bdh_conf),
            "bdh_consistency_score": float(bdh_score),
            "baseline_prediction": int(baseline_pred),
            "baseline_score": float(baseline_score),
            "rationale": bdh_explanation.split("\n"),
            "status": "success",
            "label": None,
            "feature_vector": features.to_vector().tolist(),
        }

    except Exception as exc:
        logger.error("Error processing story %s: %s", story_id, exc, exc_info=True)
        return {
            "story_id": story_id,
            "bdh_prediction": -1,
            "baseline_prediction": -1,
            "status": "error",
            "error": str(exc),
            "label": None,
        }


def _train_bdh_head(feature_vectors: np.ndarray, labels: np.ndarray) -> Tuple[Any, Dict[str, Any]]:
    """Train a simple supervised classification head over BDH-derived features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, confusion_matrix
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    x_train, x_val, y_train, y_val = train_test_split(
        feature_vectors,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels if len(np.unique(labels)) > 1 else None,
    )

    head = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]
    )

    head.fit(x_train, y_train)
    preds = head.predict(x_val)

    acc = float(accuracy_score(y_val, preds))
    cm = confusion_matrix(y_val, preds).tolist()

    metrics = {
        "val_accuracy": acc,
        "confusion_matrix": cm,
        "num_train": int(len(y_train)),
        "num_val": int(len(y_val)),
        "feature_dim": int(feature_vectors.shape[1]),
    }

    return head, metrics


def main(mode: str = "train") -> None:
    """Run pipeline in train or test mode."""
    ensure_directories()
    setup_logging()

    logger.info("%s", "=" * 80)
    logger.info("KDSH TRACK B - BABY DRAGON HATCHLING (BDH) PIPELINE")
    logger.info("%s", "=" * 80)
    logger.info("Mode: %s", mode)
    logger.info("CSV dir: %s", CSV_DIR)

    loader = DataLoader()
    csv_name = f"{mode}.csv"
    df = loader.load_csv(csv_name)

    label_col = _find_label_column(list(df.columns))
    if label_col:
        logger.info("Label column detected: %s", label_col)
    else:
        logger.info("No label column detected; BDH head will use heuristic scoring")

    # Load narratives and build examples
    examples: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        story_id = int(row["story_id"])
        backstory = str(row["backstory"])
        book_name = str(row["book_name"]) if "book_name" in df.columns else None
        try:
            narrative = loader.load_narrative(story_id, book_name=book_name)
        except FileNotFoundError as exc:
            logger.warning("Skipping story %s (missing narrative): %s", story_id, exc)
            continue

        label: Optional[int] = None
        if label_col:
            label = _normalize_label(row[label_col])

        examples.append(
            {
                "story_id": story_id,
                "backstory": backstory,
                "narrative": narrative,
                "label": label,
                "book_name": book_name,
            }
        )

    example_by_id: Dict[int, Dict[str, Any]] = {int(e["story_id"]): e for e in examples}

    if not examples:
        logger.error("No valid story pairs found in %s", csv_name)
        return

    # Baseline analyzer
    baseline = BaselineAnalyzer()
    baseline_labels = [e["label"] for e in examples if e["label"] is not None]
    if label_col and len(baseline_labels) == len(examples):
        baseline.train(
            [e["backstory"] for e in examples],
            [e["narrative"] for e in examples],
            labels=[int(e["label"]) for e in examples],
        )
    else:
        baseline.train([e["backstory"] for e in examples], [e["narrative"] for e in examples], labels=None)

    # Optional supervised BDH head training
    head_path = RESULTS_DIR / "bdh_head.pkl"
    bdh_head: Any = None

    # Optional end-to-end supervised BDH checkpoint (torch)
    supervised_bdh: Optional[SupervisedBDHScorer] = None
    supervised_ckpt = RESULTS_DIR / "bdh_supervised_ckpt.pt"
    if mode == "test" and supervised_ckpt.exists():
        try:
            supervised_bdh = SupervisedBDHScorer(supervised_ckpt)
            logger.info("Loaded supervised BDH checkpoint from %s", supervised_ckpt)
        except Exception as exc:
            logger.warning("Failed to load supervised BDH checkpoint (%s); continuing without it.", exc)

    # Shared BDH model (load once)
    shared_bdh = BDHModel()

    # Per-book precomputed cache so we don't re-encode the same book N times.
    book_cache: Dict[str, List[Dict[str, Any]]] = {}

    # First, run BDH processing for all stories to obtain feature vectors (and save per-story artifacts)
    results: List[Dict[str, Any]] = []
    for ex in tqdm(examples, desc="Processing stories"):
        book_key = str(ex.get("book_name") or "__no_book__")
        if book_key not in book_cache:
            logger.info("Precomputing BDH chunk encodings for book: %s", book_key)
            book_cache[book_key] = _precompute_book_chunks(shared_bdh, str(ex["narrative"]))

        r = process_story(
            story_id=int(ex["story_id"]),
            backstory=str(ex["backstory"]),
            narrative=str(ex["narrative"]),
            baseline_analyzer=baseline,
            bdh_head=None,  # score later if we train a head
            supervised_bdh=supervised_bdh,
            shared_bdh=shared_bdh,
            precomputed_chunks=book_cache[book_key],
        )
        r["label"] = ex.get("label")
        results.append(r)

    # Train head if labels exist and mode is train
    if mode == "train" and label_col:
        usable = [r for r in results if r.get("status") == "success" and r.get("label") is not None]
        if usable:
            x = np.asarray([r["feature_vector"] for r in usable], dtype=np.float32)
            y = np.asarray([int(r["label"]) for r in usable], dtype=np.int64)

            logger.info("Training BDH classification head on %d stories...", len(usable))
            bdh_head, metrics = _train_bdh_head(x, y)
            _save_bdh_head(bdh_head, head_path)

            metrics_path = RESULTS_DIR / "bdh_head_metrics.json"
            metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
            logger.info("✓ Saved BDH head to %s", head_path)
            logger.info("✓ Saved head metrics to %s", metrics_path)
        else:
            logger.warning("Labels were detected but no usable labeled stories were processed successfully")

    # If in test mode, try to load a pre-trained head
    if mode == "test" and head_path.exists():
        bdh_head = _load_bdh_head(head_path)
        logger.info("Loaded BDH head from %s", head_path)

    if mode == "test":
        logger.info(
            "Scoring mode summary: supervised_bdh=%s, sklearn_head=%s (final outputs will %s)",
            "yes" if supervised_bdh is not None else "no",
            "yes" if bdh_head is not None else "no",
            "use sklearn head post-pass" if bdh_head is not None else "use supervised_bdh during processing" if supervised_bdh is not None else "use baseline/heuristics",
        )

    # If we have a head now, rescore without rerunning BDH (use stored feature vectors)
    if bdh_head is not None:
        for r in results:
            if r.get("status") != "success":
                continue
            story_id = int(r["story_id"])
            ex = example_by_id.get(story_id)
            if not ex:
                continue

            score, pred, conf = _rewrite_story_outputs_with_head(
                story_id=story_id,
                backstory=str(ex["backstory"]),
                narrative=str(ex["narrative"]),
                head=bdh_head,
                feature_vector=list(r["feature_vector"]),
            )

            r["bdh_consistency_score"] = float(score)
            r["bdh_prediction"] = int(pred)
            r["bdh_confidence"] = float(conf)

    # Save predictions CSV
    results_df = pd.DataFrame(
        [
            {
                "story_id": r.get("story_id"),
                "bdh_prediction": r.get("bdh_prediction", -1),
                "bdh_confidence": r.get("bdh_confidence", 0.0),
                "bdh_consistency_score": r.get("bdh_consistency_score", 0.0),
                "baseline_prediction": r.get("baseline_prediction", -1),
                "baseline_score": r.get("baseline_score", 0.0),
                "label": r.get("label"),
                "status": r.get("status"),
            }
            for r in results
        ]
    )

    results_csv = RESULTS_DIR / f"results_{mode}.csv"
    results_df.to_csv(results_csv, index=False)
    logger.info("✓ Saved predictions to %s", results_csv)

    # Track-B submission CSV (required format)
    submission_rows: List[Dict[str, Any]] = []
    for r in results:
        if r.get("status") != "success":
            continue
        story_id = int(r.get("story_id"))
        analysis_path = DETAILED_ANALYSIS_DIR / f"story_{story_id}.json"
        if analysis_path.exists():
            analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
            pred = int(analysis.get("bdh_prediction", r.get("bdh_prediction", -1)))
            rationale = _build_submission_rationale(analysis)
        else:
            pred = int(r.get("bdh_prediction", -1))
            rationale = "BDH pipeline produced a prediction; see detailed_analysis for per-story signals."  # fallback

        submission_rows.append(
            {
                "Story Id": story_id,
                "Prediction": pred,
                "Rationale": rationale,
            }
        )

    submission_df = pd.DataFrame(submission_rows, columns=["Story Id", "Prediction", "Rationale"])
    submission_path = RESULTS_DIR / "results.csv"
    submission_df.to_csv(submission_path, index=False)
    logger.info("✓ Saved Track-B submission CSV to %s", submission_path)

    # Also write a top-level copy for easy submission packaging.
    project_root_results = (RESULTS_DIR.parent / "results.csv")
    submission_df.to_csv(project_root_results, index=False)
    logger.info("✓ Saved Track-B submission CSV to %s", project_root_results)

    # If labeled, compute accuracy summary
    if label_col:
        ok = results_df[(results_df["status"] == "success") & (results_df["label"].notna())]
        if len(ok) > 0:
            from sklearn.metrics import accuracy_score

            y_true = ok["label"].astype(int).to_numpy()
            y_pred = ok["bdh_prediction"].astype(int).to_numpy()
            base_pred = ok["baseline_prediction"].astype(int).to_numpy()

            bdh_acc = float(accuracy_score(y_true, y_pred))
            base_acc = float(accuracy_score(y_true, base_pred))

            summary = {
                "bdh_accuracy": bdh_acc,
                "baseline_accuracy": base_acc,
                "num_labeled": int(len(ok)),
            }
            (BASELINE_DIR / "accuracy_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            logger.info("BDH accuracy: %.3f", bdh_acc)
            logger.info("Baseline accuracy: %.3f", base_acc)

    logger.info("\n✓ Pipeline complete!")
    logger.info("Results directory: %s", RESULTS_DIR)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["train", "test"], default="train")
    args = parser.parse_args()
    main(mode=args.mode)
