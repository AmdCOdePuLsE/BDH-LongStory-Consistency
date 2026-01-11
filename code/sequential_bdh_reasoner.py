"""Sequential narrative processing with persistent BDH state."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import logging

import numpy as np
import torch
from torch import Tensor

from config import (
    CHUNK_OVERLAP_WORDS,
    CHUNK_SIZE_WORDS,
    CONSISTENCY_THRESHOLD,
    DIVERGENCE_THRESHOLD_HIGH,
    NEURON_CONCEPT_MAP,
)
from bdh_integration import BDHModel, BDHStateTracker

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class StoryFeatures:
    """Interpretable features computed from BDH state evolution."""

    mean_divergence: float
    max_divergence: float
    std_divergence: float
    num_high_divergence: int
    num_violations: int
    concept_neuron_values: Dict[str, float]

    def to_vector(self) -> np.ndarray:
        """Convert features into a numeric vector for a classification head."""
        ordered_concepts = [NEURON_CONCEPT_MAP[k] for k in sorted(NEURON_CONCEPT_MAP.keys())]
        concept_vals = [float(self.concept_neuron_values.get(c, 0.0)) for c in ordered_concepts]
        base = [
            float(self.mean_divergence),
            float(self.max_divergence),
            float(self.std_divergence),
            float(self.num_high_divergence),
            float(self.num_violations),
        ]
        return np.asarray(base + concept_vals, dtype=np.float32)


class SequentialBDHReasoner:
    """Processes narratives chunk-by-chunk with a persistent BDH internal state.

    - State is initialized from backstory.
    - State never resets within a story.
    - Divergence timeline highlights suspicious shifts.
    - Provides interpretable features for a consistency classification head.
    """

    def __init__(
        self,
        backstory: str,
        narrative: str,
        bdh_model: Optional[BDHModel] = None,
        precomputed_chunks: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        self.backstory = backstory
        self.narrative = narrative

        self.bdh = bdh_model if bdh_model is not None else BDHModel()
        self.state_tracker = BDHStateTracker()

        # Optional precomputed per-chunk encodings for this narrative.
        # Each item: {chunk_idx, chunk_text, raw_state_cpu, metrics}
        self.precomputed_chunks = precomputed_chunks

        self.constraints = self._extract_constraints(backstory)
        logger.info("Extracted %d constraints from backstory", len(self.constraints))

        self.current_state, initial_metrics = self.bdh.initialize_state_from_backstory(backstory)

        self.state_tracker.add_state(
            chunk_idx=-1,
            chunk_text=backstory[:200],
            state=self.current_state,
            divergence=0.0,
            neurons=initial_metrics.get("monosemantic_neurons", []),
        )

        logger.info("✓ SequentialBDHReasoner initialized")

    def _extract_constraints(self, backstory: str) -> List[Dict[str, str]]:
        """Extract key constraints from backstory via keyword matching."""
        constraints: List[Dict[str, str]] = []
        backstory_lower = backstory.lower()

        constraint_phrases = [
            ("afraid", "character_fear"),
            ("fear", "character_fear"),
            ("love", "character_love"),
            ("hate", "character_hate"),
            ("rich", "character_wealth_status"),
            ("poor", "character_wealth_status"),
            ("never", "character_constraint"),
            ("always", "character_trait"),
            ("childhood", "backstory_period"),
            ("trauma", "character_trauma"),
            ("brave", "character_courage"),
            ("shy", "character_personality"),
            ("ambitious", "character_motivation"),
            ("humble", "character_trait"),
            ("betrayed", "character_experience"),
        ]

        for phrase, constraint_type in constraint_phrases:
            if phrase in backstory_lower:
                constraints.append(
                    {
                        "phrase": phrase,
                        "type": constraint_type,
                        "importance": "high" if phrase in {"trauma", "afraid", "never"} else "medium",
                    }
                )

        return constraints

    def _chunk_narrative(self) -> List[str]:
        """Split narrative into overlapping word chunks."""
        words = self.narrative.split()
        if not words:
            return []

        step = max(1, CHUNK_SIZE_WORDS - CHUNK_OVERLAP_WORDS)
        chunks: List[str] = []
        for i in range(0, len(words), step):
            chunk_words = words[i : i + CHUNK_SIZE_WORDS]
            if not chunk_words:
                continue
            chunks.append(" ".join(chunk_words))

        logger.info("Split narrative into %d chunks", len(chunks))
        return chunks

    def process_narrative_sequentially(self) -> List[Dict[str, Any]]:
        """Process entire narrative sequentially with persistent BDH state."""
        chunks = self._chunk_narrative()
        results: List[Dict[str, Any]] = []

        if self.precomputed_chunks is not None:
            if len(self.precomputed_chunks) != len(chunks):
                logger.warning(
                    "Precomputed chunk count (%d) != chunked narrative count (%d); falling back to on-the-fly encoding.",
                    len(self.precomputed_chunks),
                    len(chunks),
                )
                self.precomputed_chunks = None

        for chunk_idx, chunk in enumerate(chunks):
            if self.precomputed_chunks is None:
                new_state, metrics, divergence = self.bdh.process_narrative_chunk(chunk, self.current_state)
            else:
                item = self.precomputed_chunks[chunk_idx]
                raw_state = item["raw_state_cpu"].to(self.bdh.device)
                metrics = dict(item["metrics"])

                # Exact persistent state update rule.
                new_state = 0.7 * self.current_state.to(self.bdh.device) + 0.3 * raw_state

                # Divergence = 1 - cosine_similarity(old, new)
                old = self.current_state.to(self.bdh.device)
                cos_sim = torch.nn.functional.cosine_similarity(old, new_state, dim=1, eps=1e-8).item()
                divergence = float(1.0 - float(cos_sim))
                metrics["divergence"] = divergence

            self.state_tracker.add_state(
                chunk_idx=chunk_idx,
                chunk_text=chunk[:200],
                state=new_state,
                divergence=divergence,
                neurons=metrics.get("monosemantic_neurons", []),
            )

            logger.info(
                "Chunk %d/%d: divergence=%.3f, active_neurons=%d",
                chunk_idx + 1,
                len(chunks),
                divergence,
                int(metrics.get("num_active_neurons", 0)),
            )

            violations = self._check_constraint_violations(metrics, divergence)

            results.append(
                {
                    "chunk_idx": chunk_idx,
                    "state": new_state,
                    "divergence": divergence,
                    "metrics": metrics,
                    "violations": violations,
                }
            )

            self.current_state = new_state

        logger.info("✓ Processed all %d chunks", len(chunks))
        return results

    def _check_constraint_violations(self, metrics: Dict[str, Any], divergence: float) -> List[Dict[str, Any]]:
        """Check if a chunk indicates constraint violations."""
        violation_neurons = [
            n
            for n in metrics.get("monosemantic_neurons", [])
            if n.get("concept") in {"backstory_violation", "constraint_check", "backstory_consistency"}
        ]

        if violation_neurons and divergence > DIVERGENCE_THRESHOLD_HIGH:
            return [
                {
                    "type": "high_divergence_with_violation_neuron",
                    "divergence": float(divergence),
                    "neurons": violation_neurons,
                    "severity": "high" if divergence > 0.7 else "medium",
                }
            ]

        return []

    def compute_features(self) -> StoryFeatures:
        """Compute interpretable BDH features for a classification head."""
        evolution = self.state_tracker.get_evolution_report()
        violations = self.state_tracker.detect_constraint_violations(self.constraints, threshold=DIVERGENCE_THRESHOLD_HIGH)

        mean_div = float(evolution.get("mean_divergence", 0.0))
        max_div = float(evolution.get("max_divergence", 0.0))
        std_div = float(evolution.get("std_divergence", 0.0))
        div_timeline = evolution.get("divergence_timeline", [])
        num_high = int(sum(1 for d in div_timeline if float(d) > DIVERGENCE_THRESHOLD_HIGH))

        # Concept neuron values: take from latest snapshot (final state)
        concept_values: Dict[str, float] = {}
        final_state: Tensor = self.current_state.detach().cpu().squeeze(0)
        for neuron_idx, concept in NEURON_CONCEPT_MAP.items():
            if 0 <= int(neuron_idx) < final_state.numel():
                concept_values[concept] = float(final_state[int(neuron_idx)].item())
            else:
                concept_values[concept] = 0.0

        return StoryFeatures(
            mean_divergence=mean_div,
            max_divergence=max_div,
            std_divergence=std_div,
            num_high_divergence=num_high,
            num_violations=int(len(violations)),
            concept_neuron_values=concept_values,
        )

    def get_consistency_score(self) -> Tuple[float, str, int, float]:
        """Compute final consistency score using BDH state evolution.

        This is a deterministic heuristic scorer used when no supervised head is available.

        Returns:
            (consistency_score, explanation, prediction, confidence)
        """
        evolution = self.state_tracker.get_evolution_report()
        violations = self.state_tracker.detect_constraint_violations(self.constraints, threshold=DIVERGENCE_THRESHOLD_HIGH)

        mean_div = float(evolution.get("mean_divergence", 0.0))
        max_div = float(evolution.get("max_divergence", 0.0))
        smooth = bool(evolution.get("smooth_evolution", True))
        num_violations = int(len(violations))

        # Base: smoothness (low divergence = high score)
        smoothness_score = max(0.0, 1.0 - (mean_div / 0.5))

        # Penalty for violations
        violation_penalty = min(0.5, num_violations * 0.15)

        consistency_score = float(np.clip(smoothness_score - violation_penalty, 0.0, 1.0))

        prediction = 1 if consistency_score > CONSISTENCY_THRESHOLD else 0

        confidence = float(np.clip(abs(consistency_score - CONSISTENCY_THRESHOLD) * 2.0, 0.0, 1.0))

        explanation = (
            "BDH State Evolution Analysis:\n"
            f"  Mean divergence: {mean_div:.3f}\n"
            f"  Max divergence: {max_div:.3f}\n"
            f"  Smooth evolution: {int(smooth)}\n"
            f"  Constraint violations: {num_violations}\n"
            f"  Consistency score: {consistency_score:.2f}\n"
            f"  Prediction: {'CONSISTENT (1)' if prediction == 1 else 'INCONSISTENT (0)'}\n"
            f"  Confidence: {confidence:.0%}"
        )

        logger.info(explanation)

        return consistency_score, explanation, prediction, confidence
