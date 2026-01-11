"""End-to-end supervised fine-tuning for BDH on Track-B labels.

This trains the vendored Pathway BDH (byte-level) *together with* a small
classifier head on story-level consistency labels.

It is intentionally simple:
- Each training step samples a random segment from (backstory + "\n\n" + narrative)
    and uses the story label for that segment.
- Gradients flow through BDH and the classifier head.

Output checkpoint includes both the BDH weights and classifier head weights.

Usage (Windows PowerShell):
    C:/Users/Win11/Desktop/kdsh26/.venv/Scripts/python.exe code/finetune_supervised_bdh.py --epochs 1

Inference uses results/bdh_supervised_ckpt.pt automatically in test mode.
"""

from __future__ import annotations

import argparse
import logging
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch import nn

from config import RESULTS_DIR, setup_logging
from data_loader import DataLoader

logger = logging.getLogger(__name__)


class BDHClassifier(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(dim, 1)

    def forward(self, pooled_hidden: torch.Tensor) -> torch.Tensor:
        return self.linear(pooled_hidden).squeeze(-1)


def _find_label_column(columns: List[str]) -> Optional[str]:
    candidates = ["label", "consistent", "is_consistent", "y"]
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    return None


def _normalize_label(value: Any) -> Optional[int]:
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return int(value)
    s = str(value).strip().lower()
    if s in {"1", "true", "yes", "consistent"}:
        return 1
    if s in {"0", "false", "no", "inconsistent", "contradict", "contradiction"}:
        return 0
    if "consist" in s:
        return 1
    if "contrad" in s or "inconsist" in s:
        return 0
    return None


def _to_bytes(text: str) -> bytes:
    return text.encode("utf-8", errors="replace")


def _sample_segment(data: bytes, block_size: int, rng: random.Random) -> bytes:
    if not data:
        data = b"\x00"

    if len(data) <= block_size:
        seg = data + b"\x00" * (block_size - len(data))
        return seg

    start = rng.randint(0, len(data) - block_size)
    return data[start : start + block_size]


def _build_batch(
    stories: List[Dict[str, Any]],
    block_size: int,
    batch_size: int,
    device: torch.device,
    rng: random.Random,
) -> Tuple[torch.Tensor, torch.Tensor]:
    xs: List[torch.Tensor] = []
    ys: List[int] = []

    for _ in range(batch_size):
        ex = stories[rng.randint(0, len(stories) - 1)]
        label = int(ex["label"])
        data = ex["bytes"]
        seg = _sample_segment(data, block_size, rng)
        xs.append(torch.tensor(list(seg), dtype=torch.long))
        ys.append(label)

    x = torch.stack(xs, dim=0).to(device)
    y = torch.tensor(ys, dtype=torch.float32, device=device)
    return x, y


def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser(description="Supervised end-to-end BDH fine-tuning")
    parser.add_argument("--mode", choices=["train"], default="train")
    parser.add_argument("--csv", type=str, default="train.csv", help="CSV name under data/csv")
    parser.add_argument("--out", type=str, default=str(RESULTS_DIR / "bdh_supervised_ckpt.pt"))
    parser.add_argument("--block-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--freeze-bdh", action="store_true", help="Train only classifier head (sanity check)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    rng = random.Random(int(args.seed))
    torch.manual_seed(int(args.seed))

    # Import vendored BDH
    repo_dir = Path(__file__).resolve().parent / "vendor" / "bdh"
    if not repo_dir.exists():
        raise FileNotFoundError(f"Vendored BDH repo not found at: {repo_dir}")

    import sys

    sys.path.insert(0, str(repo_dir))
    import bdh as local_bdh  # type: ignore

    # Model config must match inference loader.
    cfg = local_bdh.BDHConfig(
        n_layer=6,
        n_embd=768,
        n_head=8,
        dropout=0.1,
        mlp_internal_dim_multiplier=4,
        vocab_size=256,
    )

    model = local_bdh.BDH(cfg).to(device)
    clf = BDHClassifier(dim=int(cfg.n_embd)).to(device)

    if args.freeze_bdh:
        for p in model.parameters():
            p.requires_grad = False

    # Load data
    loader = DataLoader()
    df = loader.load_csv(str(args.csv))
    label_col = _find_label_column(list(df.columns))
    if not label_col:
        raise ValueError(f"No label column found in {args.csv}. Expected one of: label/consistent/is_consistent/y")

    stories: List[Dict[str, Any]] = []
    for _, row in df.iterrows():
        story_id = int(row["story_id"])
        label = _normalize_label(row[label_col])
        if label is None:
            continue

        backstory = str(row.get("backstory", ""))
        book_name = str(row["book_name"]) if "book_name" in df.columns else None
        narrative = loader.load_narrative(story_id, book_name=book_name)

        data = _to_bytes(backstory + "\n\n" + narrative)
        stories.append({"story_id": story_id, "label": int(label), "bytes": data})

    if not stories:
        raise ValueError("No labeled stories found")

    logger.info("Loaded %d labeled stories", len(stories))

    opt = torch.optim.AdamW(
        list(clf.parameters()) + ([] if args.freeze_bdh else list(model.parameters())),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    loss_fn = nn.BCEWithLogitsLoss()

    model.train()
    clf.train()

    for epoch in range(int(args.epochs)):
        losses: List[float] = []
        for step in range(int(args.steps_per_epoch)):
            x, y = _build_batch(stories, int(args.block_size), int(args.batch_size), device, rng)

            _, _, hidden = model(x, targets=None, return_hidden=True)
            pooled = hidden.mean(dim=1)  # (B, D)
            logits = clf(pooled)  # (B,)
            loss = loss_fn(logits, y)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(clf.parameters()) + ([] if args.freeze_bdh else list(model.parameters())), 1.0)
            opt.step()

            losses.append(float(loss.detach().cpu().item()))

            if step % 50 == 0:
                logger.info("Epoch %d step %d/%d | loss %.4f", epoch, step, int(args.steps_per_epoch), float(np.mean(losses[-50:]) if losses else 0.0))

        logger.info("Epoch %d done | mean loss %.4f", epoch, float(np.mean(losses)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "state_dict": model.state_dict(),
        "clf_state_dict": clf.state_dict(),
        "config": asdict(cfg) if hasattr(cfg, "__dict__") else None,
        "meta": {"block_size": int(args.block_size), "segments": 6},
    }
    torch.save(ckpt, out_path)
    logger.info("✓ Saved supervised BDH checkpoint: %s", out_path)


if __name__ == "__main__":
    main()
