"""Baby Dragon Hatchling (BDH) integration and state tracking.

This project supports two BDH backends:
1) HuggingFace backend: `pathway/baby-dragon-hatchling` via `transformers`.
2) Local Pathway backend: official GitHub repo `pathwaycom/bdh` vendored under `code/vendor/bdh`.

If HuggingFace access is unavailable (gated/private), the loader automatically
falls back to the local backend.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import logging
import os
from pathlib import Path

import torch
from torch import Tensor
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

from config import (
    BACKSTORY_MAX_TOKENS,
    BDH_MODEL_ID,
    CHUNK_MAX_TOKENS,
    DEVICE,
    NEURON_CONCEPT_MAP,
    STATE_ALPHA,
    STATE_DIM,
)

logger = logging.getLogger(__name__)


class BDHModel:
    """Baby Dragon Hatchling model wrapper.

    Loads `pathway/baby-dragon-hatchling` and exposes:
    - persistent 768D state initialization from backstory
    - chunk-wise processing with exact update rule:
      new_state = 0.7 * previous_state + 0.3 * raw_state
    - divergence tracking: 1 - cosine_similarity(previous_state, new_state)
    - monosemantic-like neuron activation summaries
    """

    def __init__(
        self,
        model_id: str = BDH_MODEL_ID,
        device: str = DEVICE,
        token: Optional[str] = None,
        local_repo_dir: Optional[str] = None,
        local_checkpoint_path: Optional[str] = None,
    ) -> None:
        """Initialize BDH model from HuggingFace."""
        self.device = device
        self.model_id = model_id

        # Support gated/private HF repos via env var token.
        self.token = token or os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")

        logger.info("Initializing BDHModel...")
        logger.info("Preferred HF model_id: %s", model_id)
        logger.info("Using device: %s", device)

        self.backend: str
        self.model: Any
        self.tokenizer: Any
        self.local_checkpoint_path = (
            local_checkpoint_path
            or os.getenv("BDH_LOCAL_CHECKPOINT_PATH")
            or os.getenv("BDH_CHECKPOINT_PATH")
        )

        # Convenience: if no env var is set but a default checkpoint exists, use it.
        if not self.local_checkpoint_path:
            default_ckpt = Path(__file__).resolve().parent.parent / "results" / "local_bdh_ckpt.pt"
            if default_ckpt.exists():
                self.local_checkpoint_path = str(default_ckpt)
                logger.info("Using default local BDH checkpoint: %s", default_ckpt)

        # Try HuggingFace first.
        try:
            if self.token:
                logger.info("Using HuggingFace auth token from environment (HF_TOKEN/HUGGINGFACE_TOKEN)")

            self.model = AutoModel.from_pretrained(
                model_id,
                output_hidden_states=True,
                token=self.token,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_id, token=self.token)

            if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            self.model.to(device)
            self.model.eval()
            self.backend = "huggingface"
            logger.info("✓ BDH loaded from HuggingFace")
        except Exception as exc:
            logger.warning("HuggingFace BDH load failed (%s). Falling back to local Pathway BDH repo.", exc)
            self._load_local_bdh(local_repo_dir)

        self.state_dim = STATE_DIM
        logger.info("BDH backend: %s", self.backend)
        logger.info("✓ BDH ready. State dimension target: %s", self.state_dim)

    def _load_local_bdh(self, local_repo_dir: Optional[str]) -> None:
        """Load BDH from the vendored Pathway GitHub repo."""
        import sys
        from pathlib import Path

        repo_dir = (
            Path(local_repo_dir)
            if local_repo_dir
            else (Path(__file__).resolve().parent / "vendor" / "bdh")
        )

        if not repo_dir.exists():
            raise FileNotFoundError(
                f"Local BDH repo not found at {repo_dir}. Expected it under code/vendor/bdh."
            )

        # Put repo on sys.path so we can import `bdh`.
        sys.path.insert(0, str(repo_dir))
        import bdh as local_bdh  # type: ignore

        # IMPORTANT: configure to produce 768D embeddings.
        cfg = local_bdh.BDHConfig(
            n_layer=6,
            n_embd=STATE_DIM,
            n_head=8,
            dropout=0.1,
            mlp_internal_dim_multiplier=4,
            vocab_size=256,
        )

        model = local_bdh.BDH(cfg).to(self.device)
        model.eval()

        # Optional checkpoint load
        if self.local_checkpoint_path:
            ckpt = Path(self.local_checkpoint_path)
            if ckpt.exists():
                state = torch.load(ckpt, map_location=self.device)
                if isinstance(state, dict) and "state_dict" in state:
                    state = state["state_dict"]
                model.load_state_dict(state, strict=False)
                logger.info("✓ Loaded local BDH checkpoint: %s", ckpt)
            else:
                logger.warning("Local BDH checkpoint path does not exist: %s (using random init)", ckpt)
        else:
            logger.warning("No local BDH checkpoint configured; using random init (functional but accuracy may be low)")

        self.model = model
        self.tokenizer = None  # local backend uses byte-level tokenization
        self.backend = "local_pathway"

    def initialize_state_from_backstory(self, backstory: str) -> Tuple[Tensor, Dict[str, Any]]:
        """Initialize persistent state from backstory.

        Args:
            backstory: Character backstory text (~500 words).

        Returns:
            (initial_state, metrics_dict)
            - initial_state: (1, 768) tensor representing backstory understanding
            - metrics_dict: interpretability metrics including monosemantic neuron summary
        """
        logger.info("Initializing BDH state from backstory...")

        if self.backend == "huggingface":
            inputs = self.tokenizer(
                backstory,
                truncation=True,
                max_length=BACKSTORY_MAX_TOKENS,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            last_hidden: Tensor = outputs.last_hidden_state  # (1, seq_len, H)
            initial_state = last_hidden.mean(dim=1)  # (1, H)

            metrics = self._extract_monosemantic_metrics(
                outputs.hidden_states,
                source="backstory_initialization",
                word_count=len(backstory.split()),
            )
        else:
            idx = self._bytes_tokenize(backstory, max_tokens=BACKSTORY_MAX_TOKENS)
            with torch.no_grad():
                logits, loss, hidden = self.model(idx, targets=None, return_hidden=True)
            _ = logits, loss
            # hidden: (1, T, 768)
            initial_state = hidden.mean(dim=1)
            metrics = self._extract_local_monosemantic_metrics(
                hidden,
                source="backstory_initialization",
                word_count=len(backstory.split()),
            )

        if initial_state.shape[-1] != self.state_dim:
            raise ValueError(
                f"BDH produced hidden size {initial_state.shape[-1]} but expected {self.state_dim}."
            )

        metrics["state_shape"] = list(initial_state.shape)

        logger.info("✓ State initialized from backstory")
        logger.info("  State shape: %s", tuple(initial_state.shape))
        if metrics.get("monosemantic_neurons"):
            logger.info(
                "  Top neurons: %s",
                [n["concept"] for n in metrics["monosemantic_neurons"][:3]],
            )

        return initial_state, metrics

    def process_narrative_chunk(self, chunk: str, previous_state: Tensor) -> Tuple[Tensor, Dict[str, Any], float]:
        """Process one narrative chunk while maintaining persistent state.

        CRITICAL:
        - state never resets within a story
        - exact update rule: new = 0.7*old + 0.3*raw

        Args:
            chunk: Narrative text chunk (~1000 words).
            previous_state: (1, 768) persistent state from prior chunks.

        Returns:
            (updated_state, metrics, divergence)
        """
        if previous_state.shape != (1, self.state_dim):
            raise ValueError(f"previous_state must be shape (1, {self.state_dim}), got {tuple(previous_state.shape)}")

        previous_state = previous_state.to(self.device)

        if self.backend == "huggingface":
            inputs = self.tokenizer(
                chunk,
                truncation=True,
                max_length=CHUNK_MAX_TOKENS,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            last_hidden: Tensor = outputs.last_hidden_state
            raw_state = last_hidden.mean(dim=1)
            metrics = self._extract_monosemantic_metrics(
                outputs.hidden_states,
                source="narrative_chunk",
                word_count=len(chunk.split()),
            )
        else:
            idx = self._bytes_tokenize(chunk, max_tokens=CHUNK_MAX_TOKENS)
            with torch.no_grad():
                logits, loss, hidden = self.model(idx, targets=None, return_hidden=True)
            _ = logits, loss
            raw_state = hidden.mean(dim=1)
            metrics = self._extract_local_monosemantic_metrics(
                hidden,
                source="narrative_chunk",
                word_count=len(chunk.split()),
            )

        # PERSISTENT STATE ACCUMULATION (required exact formula)
        updated_state = STATE_ALPHA * previous_state + (1.0 - STATE_ALPHA) * raw_state

        divergence = self._compute_divergence(previous_state, updated_state)

        metrics["divergence"] = divergence

        return updated_state, metrics, divergence

    def encode_chunk_raw_state(self, chunk: str) -> Tuple[Tensor, Dict[str, Any]]:
        """Encode a chunk into its raw (non-persistent) state representation.

        This is used for per-book caching: raw_state depends only on the chunk text,
        while the persistent state depends on both previous_state and raw_state.

        Returns:
            (raw_state, metrics)
        """
        if self.backend == "huggingface":
            inputs = self.tokenizer(
                chunk,
                truncation=True,
                max_length=CHUNK_MAX_TOKENS,
                return_tensors="pt",
                padding=True,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self.model(**inputs)

            last_hidden: Tensor = outputs.last_hidden_state
            raw_state = last_hidden.mean(dim=1)
            metrics = self._extract_monosemantic_metrics(
                outputs.hidden_states,
                source="narrative_chunk",
                word_count=len(chunk.split()),
            )
        else:
            idx = self._bytes_tokenize(chunk, max_tokens=CHUNK_MAX_TOKENS)
            with torch.no_grad():
                logits, loss, hidden = self.model(idx, targets=None, return_hidden=True)
            _ = logits, loss
            raw_state = hidden.mean(dim=1)
            metrics = self._extract_local_monosemantic_metrics(
                hidden,
                source="narrative_chunk",
                word_count=len(chunk.split()),
            )

        return raw_state, metrics

    def _bytes_tokenize(self, text: str, max_tokens: int) -> Tensor:
        """Byte-level tokenizer for the local Pathway BDH backend.

        The Pathway GitHub implementation is trained as a byte-level LM with vocab_size=256.
        """
        data = text.encode("utf-8", errors="replace")
        arr = torch.tensor(list(data), dtype=torch.long, device=self.device)
        if arr.numel() == 0:
            arr = torch.zeros((1,), dtype=torch.long, device=self.device)
        if arr.numel() > max_tokens:
            arr = arr[:max_tokens]
        return arr.unsqueeze(0)  # (1, T)

    def _extract_local_monosemantic_metrics(self, hidden: Tensor, source: str, word_count: int) -> Dict[str, Any]:
        """Monosemantic-like metrics for the local backend.

        We approximate neuron activation statistics from the final hidden state.
        """
        # hidden: (1, T, 768)
        last_hidden = hidden.squeeze(0)  # (T, 768)
        neuron_activations = last_hidden.mean(dim=0)

        top_k = 10
        top_activations, top_indices = torch.topk(
            torch.abs(neuron_activations),
            k=min(top_k, neuron_activations.numel()),
        )

        neurons: List[Dict[str, Any]] = []
        for idx, activation in zip(top_indices.tolist(), top_activations.tolist()):
            concept = NEURON_CONCEPT_MAP.get(int(idx), f"neuron_{int(idx)}")
            neurons.append({"neuron_id": int(idx), "concept": concept, "activation": float(activation)})

        sparsity = float((torch.abs(neuron_activations) < 0.01).float().mean().item())
        return {
            "source": source,
            "word_count": int(word_count),
            "monosemantic_neurons": neurons,
            "sparsity_estimate": sparsity,
            "num_active_neurons": int(sum(1 for n in neurons if n["activation"] > 0.05)),
        }

    def _compute_divergence(self, state_a: Tensor, state_b: Tensor) -> float:
        """Compute divergence between states using cosine similarity.

        Divergence = 1 - cosine_similarity(state_a, state_b)
        """
        cos_sim = F.cosine_similarity(state_a, state_b, dim=1, eps=1e-8).item()
        return float(1.0 - cos_sim)

    def _extract_monosemantic_metrics(
        self,
        hidden_states: Tuple[Tensor, ...] | None,
        source: str,
        word_count: int,
    ) -> Dict[str, Any]:
        """Extract monosemantic-like neuron activations from hidden states.

        BDH is designed to be sparse and interpretable. Here we:
        - compute mean activation per neuron across tokens
        - take top-k by absolute activation
        - map selected neuron indices to human labels via `NEURON_CONCEPT_MAP`
        """
        if not hidden_states:
            return {
                "source": source,
                "word_count": word_count,
                "monosemantic_neurons": [],
                "sparsity_estimate": 0.0,
                "num_active_neurons": 0,
            }

        last_hidden = hidden_states[-1].squeeze(0)  # (seq_len, 768)
        neuron_activations = last_hidden.mean(dim=0)  # (768,)

        top_k = 10
        top_activations, top_indices = torch.topk(
            torch.abs(neuron_activations),
            k=min(top_k, neuron_activations.numel()),
        )

        neurons: List[Dict[str, Any]] = []
        for idx, activation in zip(top_indices.tolist(), top_activations.tolist()):
            concept = NEURON_CONCEPT_MAP.get(int(idx), f"neuron_{int(idx)}")
            neurons.append({
                "neuron_id": int(idx),
                "concept": concept,
                "activation": float(activation),
            })

        sparsity = float((torch.abs(neuron_activations) < 0.01).float().mean().item())

        return {
            "source": source,
            "word_count": int(word_count),
            "monosemantic_neurons": neurons,
            "sparsity_estimate": sparsity,
            "num_active_neurons": int(sum(1 for n in neurons if n["activation"] > 0.05)),
        }


class BDHStateTracker:
    """Tracks the evolution of BDH state across a narrative."""

    def __init__(self) -> None:
        self.states: List[Tensor] = []
        self.divergences: List[float] = []
        self.chunk_indices: List[int] = []
        self.chunk_previews: List[str] = []
        self.monosemantic_history: List[List[Dict[str, Any]]] = []

    def add_state(
        self,
        chunk_idx: int,
        chunk_text: str,
        state: Tensor,
        divergence: float,
        neurons: List[Dict[str, Any]],
    ) -> None:
        """Record a state snapshot for one chunk."""
        self.chunk_indices.append(int(chunk_idx))
        self.chunk_previews.append(chunk_text[:200])
        self.states.append(state.detach().cpu())
        self.divergences.append(float(divergence))
        self.monosemantic_history.append(list(neurons))

    def get_evolution_report(self) -> Dict[str, Any]:
        """Summarize divergence timeline and identify critical divergence points."""
        if not self.divergences:
            return {}

        import numpy as np

        divergences = np.asarray(self.divergences, dtype=np.float32)

        critical: List[Dict[str, Any]] = []
        for i, (idx, div) in enumerate(zip(self.chunk_indices, divergences)):
            if float(div) > 0.5:
                critical.append(
                    {
                        "chunk_idx": int(idx),
                        "divergence": float(div),
                        "top_neurons": [n.get("concept", "?") for n in self.monosemantic_history[i][:3]],
                    }
                )

        mean_div = float(np.mean(divergences))
        return {
            "total_chunks": int(len(self.chunk_indices)),
            "mean_divergence": mean_div,
            "max_divergence": float(np.max(divergences)),
            "min_divergence": float(np.min(divergences)),
            "std_divergence": float(np.std(divergences)),
            "smooth_evolution": bool(mean_div < 0.15),
            "critical_divergences": critical,
            "divergence_timeline": [float(d) for d in divergences.tolist()],
        }

    def detect_constraint_violations(self, constraints: List[Dict[str, Any]], threshold: float = 0.5) -> List[Dict[str, Any]]:
        """Detect chunks where constraints appear violated.

        Heuristic signal:
        - divergence > threshold
        - plus activation of "violation-related" monosemantic concepts

        Args:
            constraints: extracted backstory constraints (currently informational).
            threshold: divergence threshold.

        Returns:
            A list of violation dicts.
        """
        _ = constraints  # kept for future extensions; required by Track B interface

        violations: List[Dict[str, Any]] = []
        for i, (div, neurons) in enumerate(zip(self.divergences, self.monosemantic_history)):
            violation_neurons = [
                n
                for n in neurons
                if n.get("concept")
                in {
                    "backstory_violation",
                    "constraint_check",
                    "backstory_consistency",
                }
            ]

            if violation_neurons and float(div) > float(threshold):
                violations.append(
                    {
                        "chunk_idx": int(self.chunk_indices[i]),
                        "divergence": float(div),
                        "violation_neurons": violation_neurons,
                        "chunk_preview": self.chunk_previews[i],
                        "severity": "high" if float(div) > 0.7 else "medium",
                        "type": "divergence_plus_violation_neuron",
                    }
                )

        return violations
