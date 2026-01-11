"""Supervised end-to-end BDH scorer.

This module loads the vendored Pathway BDH implementation (code/vendor/bdh)
plus a small torch classification head trained on Track-B labels.

It provides a lightweight story-level scoring function by sampling a few fixed
segments from the narrative and averaging their predicted probabilities.

Design goals:
- Truly end-to-end gradients during training (BDH + head).
- Simple, robust byte-level tokenization (vocab_size=256).
- Fast inference without running the full chunk-by-chunk BDH reasoner.

Checkpoint format (torch.save):
{
  "state_dict": <bdh_model_state_dict>,   # compatible with BDHModel local loader
  "clf_state_dict": <classifier_state_dict>,
  "config": { ... BDHConfig fields ... },
  "meta": {"block_size": int, "segments": int}
}
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
from torch import nn


@dataclass(frozen=True)
class SupervisedBDHConfig:
    n_layer: int = 6
    n_embd: int = 768
    n_head: int = 8
    dropout: float = 0.1
    mlp_internal_dim_multiplier: int = 4
    vocab_size: int = 256


class BDHClassifier(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 1)

    def forward(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        # pooled_hidden: (B, D)
        return self.linear(pooled_hidden).squeeze(-1)  # (B,)


class SupervisedBDHScorer:
    def __init__(
        self,
        checkpoint_path: str | Path,
        device: Optional[str] = None,
        block_size: int = 512,
        segments: int = 6,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Supervised BDH checkpoint not found: {self.checkpoint_path}")

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Import vendored BDH
        repo_dir = Path(__file__).resolve().parent / "vendor" / "bdh"
        if not repo_dir.exists():
            raise FileNotFoundError(f"Vendored BDH repo not found at: {repo_dir}")

        import sys

        sys.path.insert(0, str(repo_dir))
        import bdh as local_bdh  # type: ignore

        ckpt = torch.load(self.checkpoint_path, map_location=self.device)

        cfg_dict: Dict[str, Any] = dict(ckpt.get("config") or {})
        cfg = local_bdh.BDHConfig(
            n_layer=int(cfg_dict.get("n_layer", 6)),
            n_embd=int(cfg_dict.get("n_embd", 768)),
            n_head=int(cfg_dict.get("n_head", 8)),
            dropout=float(cfg_dict.get("dropout", 0.1)),
            mlp_internal_dim_multiplier=int(cfg_dict.get("mlp_internal_dim_multiplier", 4)),
            vocab_size=int(cfg_dict.get("vocab_size", 256)),
        )

        self.model = local_bdh.BDH(cfg).to(self.device)
        state = ckpt.get("state_dict") or ckpt.get("bdh_state_dict")
        if not state:
            raise ValueError("Checkpoint missing 'state_dict' for BDH model")
        self.model.load_state_dict(state, strict=False)
        self.model.eval()

        self.classifier = BDHClassifier(dim=int(cfg.n_embd)).to(self.device)
        clf_state = ckpt.get("clf_state_dict")
        if not clf_state:
            raise ValueError("Checkpoint missing 'clf_state_dict' for classifier")
        self.classifier.load_state_dict(clf_state, strict=True)
        self.classifier.eval()

        meta = ckpt.get("meta") or {}
        self.block_size = int(meta.get("block_size", block_size))
        self.segments = int(meta.get("segments", segments))

    def _bytes(self, text: str) -> bytes:
        return text.encode("utf-8", errors="replace")

    def _build_segment_tensor(self, data: bytes, start: int) -> torch.Tensor:
        seg = data[start : start + self.block_size]
        if len(seg) < self.block_size:
            seg = seg + b"\x00" * (self.block_size - len(seg))
        x = torch.tensor(list(seg), dtype=torch.long, device=self.device).unsqueeze(0)
        return x

    @torch.no_grad()
    def score_story(self, backstory: str, narrative: str) -> Tuple[float, int, float]:
        """Return (prob_consistent, pred, confidence)."""
        # Keep backstory present in every segment so the label is about consistency.
        prefix = self._bytes(backstory + "\n\n")
        body = self._bytes(narrative)

        # If narrative is empty, just score on backstory prefix.
        if not body:
            data = prefix
        else:
            data = prefix + body

        # Choose segment start positions spread across the narrative portion.
        if len(data) <= self.block_size:
            starts = [0]
        else:
            # Avoid always picking inside the backstory prefix.
            min_start = max(0, len(prefix) - self.block_size // 2)
            max_start = max(min_start, len(data) - self.block_size)

            if self.segments <= 1:
                starts = [min_start]
            else:
                starts = [
                    int(min_start + (max_start - min_start) * (i / (self.segments - 1)))
                    for i in range(self.segments)
                ]

        probs = []
        for s in starts:
            x = self._build_segment_tensor(data, s)
            _, _, hidden = self.model(x, targets=None, return_hidden=True)
            pooled = hidden.mean(dim=1)  # (1, D)
            logit = self.classifier(pooled)  # (1,) -> (1,) squeezed inside
            prob = float(torch.sigmoid(logit).item())
            probs.append(prob)

        p = float(sum(probs) / max(1, len(probs)))
        pred = 1 if p >= 0.5 else 0
        conf = float(min(1.0, abs(p - 0.5) * 2.0))
        return p, pred, conf
