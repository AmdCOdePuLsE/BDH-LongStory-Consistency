"""Central configuration for the KDSH Track B BDH pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

import torch

# Paths (using pathlib.Path)
# NOTE: This file lives in project_root/code/config.py
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CSV_DIR = DATA_DIR / "csv"
BOOKS_DIR = DATA_DIR / "books"
RESULTS_DIR = PROJECT_ROOT / "results"
DETAILED_ANALYSIS_DIR = RESULTS_DIR / "detailed_analysis"
DOSSIER_DIR = RESULTS_DIR / "evidence_dossier"
BASELINE_DIR = RESULTS_DIR / "baseline_analysis"

# BDH Model Settings
BDH_MODEL_ID = "pathway/baby-dragon-hatchling"
STATE_DIM = 768
STATE_ALPHA = 0.7  # Persistence: new = 0.7*old + 0.3*new
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Processing Settings
CHUNK_SIZE_WORDS = 1000
CHUNK_OVERLAP_WORDS = 100
BACKSTORY_MAX_TOKENS = 512
CHUNK_MAX_TOKENS = 1024

# BDH Monosemantic Mapping (concept to neuron index)
NEURON_CONCEPT_MAP = {
    100: "character_state",
    150: "motivation",
    200: "backstory_consistency",
    250: "temporal_coherence",
    300: "causal_relationship",
    350: "emotional_arc",
    400: "narrative_tension",
    450: "character_evolution",
    500: "backstory_violation",
    550: "constraint_check",
    600: "event_sequence",
    650: "dialogue_authenticity",
}

# Threshold Settings
DIVERGENCE_THRESHOLD_HIGH = 0.5  # Sudden change threshold
CONSISTENCY_THRESHOLD = 0.5  # Classification threshold (>0.5 = consistent)


def setup_logging() -> None:
    """Configure logging once at startup."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    root = logging.getLogger()
    if root.handlers:
        return

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(RESULTS_DIR / "pipeline.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


def ensure_directories() -> None:
    """Ensure all required directories exist."""
    for directory in [RESULTS_DIR, DETAILED_ANALYSIS_DIR, DOSSIER_DIR, BASELINE_DIR]:
        directory.mkdir(parents=True, exist_ok=True)
