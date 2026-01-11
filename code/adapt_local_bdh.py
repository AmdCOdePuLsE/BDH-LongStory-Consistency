"""Adapt (fine-tune) the local Pathway BDH model on your book corpus.

This trains the *vendored* `pathwaycom/bdh` implementation (byte-level LM objective)
using the texts in `data/books/*.txt` and saves a checkpoint.

Why this exists:
- The vendored repo ships architecture + training code, but no pretrained weights.
- A short adaptation run makes the local backend non-random-init, improving embeddings.

After training, point the main pipeline at the checkpoint via:
- Windows PowerShell:  $env:BDH_LOCAL_CHECKPOINT_PATH = "results\\local_bdh_ckpt.pt"
- Then run:           python code/main.py --mode train

Defaults are conservative for an RTX 4050-class GPU.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from config import BOOKS_DIR, RESULTS_DIR, setup_logging

logger = logging.getLogger(__name__)


def _add_vendor_bdh_to_syspath(vendor_dir: Optional[Path] = None) -> Path:
    repo_dir = vendor_dir or (Path(__file__).resolve().parent / "vendor" / "bdh")
    if not repo_dir.exists():
        raise FileNotFoundError(f"Vendored BDH repo not found at: {repo_dir}")
    sys.path.insert(0, str(repo_dir))
    return repo_dir


def _build_corpus_bin(books_dir: Path, out_bin: Path) -> int:
    """Concatenate all *.txt in books_dir into a single byte file."""
    books = sorted(books_dir.glob("*.txt"))
    if not books:
        raise FileNotFoundError(f"No .txt books found under: {books_dir}")

    out_bin.parent.mkdir(parents=True, exist_ok=True)

    total_bytes = 0
    with out_bin.open("wb") as out_f:
        for p in books:
            data = p.read_bytes()
            out_f.write(data)
            out_f.write(b"\n\n")
            total_bytes += len(data) + 2

    return total_bytes


def _get_batch(data: np.memmap, block_size: int, batch_size: int, device: torch.device):
    if len(data) <= block_size + 1:
        raise ValueError(
            f"Corpus too small ({len(data)} bytes) for block_size={block_size}."
        )

    ix = torch.randint(len(data) - block_size - 1, (batch_size,))

    x = torch.stack(
        [torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64))
            for i in ix
        ]
    )

    if device.type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
    else:
        x = x.to(device)
        y = y.to(device)

    return x, y


def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser(description="Adapt local BDH on your books corpus")
    parser.add_argument(
        "--books-dir",
        type=str,
        default=str(BOOKS_DIR),
        help="Directory containing .txt files (default: data/books)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(RESULTS_DIR / "local_bdh_ckpt.pt"),
        help="Checkpoint output path",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="float32",
        choices=["float32", "float16"],
        help="Training dtype. float32 is slower but stable; float16 uses AMP.",
    )
    parser.add_argument(
        "--block-size",
        type=int,
        default=256,
        help="Sequence length in bytes/tokens (reduce if OOM)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size (reduce if OOM)",
    )
    parser.add_argument(
        "--max-iters",
        type=int,
        default=1200,
        help="Training steps",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=3e-4,
        help="AdamW learning rate",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Global grad norm clip (set 0 to disable)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.1,
        help="AdamW weight decay",
    )
    parser.add_argument(
        "--log-freq",
        type=int,
        default=50,
        help="Log every N steps",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=1337,
        help="RNG seed",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Use torch.compile (may be slower/unstable on some Windows setups)",
    )
    args = parser.parse_args()

    books_dir = Path(args.books_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Device + (optional) mixed precision
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "CUDA"
        logger.info("Using GPU: %s", name)

    dtype = "float32" if device.type != "cuda" else str(args.dtype).lower()
    ptdtype = {"float32": torch.float32, "float16": torch.float16}[dtype]

    use_amp = device.type == "cuda" and dtype == "float16"
    if use_amp:
        ctx = torch.cuda.amp.autocast(dtype=ptdtype)
        scaler: object = torch.cuda.amp.GradScaler(enabled=True)
    else:
        ctx = nullcontext()

        class _NoopScaler:
            def scale(self, loss):
                return loss

            def unscale_(self, optimizer):
                return None

            def step(self, optimizer):
                optimizer.step()

            def update(self):
                return None

        scaler = _NoopScaler()

    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # Build or reuse corpus bin
    corpus_bin = RESULTS_DIR / "bdh_books_corpus.bin"
    if not corpus_bin.exists():
        logger.info("Building corpus bin at %s", corpus_bin)
        total = _build_corpus_bin(books_dir, corpus_bin)
        logger.info("✓ Wrote %d bytes from %s", total, books_dir)
    else:
        logger.info("Reusing existing corpus bin: %s", corpus_bin)

    data = np.memmap(corpus_bin, dtype=np.uint8, mode="r")

    # Load vendored BDH
    repo_dir = _add_vendor_bdh_to_syspath()
    import bdh as local_bdh  # type: ignore

    # IMPORTANT: must match the config used in code/bdh_integration.py for checkpoint compatibility.
    cfg = local_bdh.BDHConfig(
        n_layer=6,
        n_embd=768,
        n_head=8,
        dropout=0.1,
        mlp_internal_dim_multiplier=4,
        vocab_size=256,
    )

    logger.info("Initializing BDH from vendored repo: %s", repo_dir)
    logger.info("Config: %s", asdict(cfg) if hasattr(cfg, "__dict__") else cfg)

    model = local_bdh.BDH(cfg).to(device)
    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(args.learning_rate),
        weight_decay=float(args.weight_decay),
    )

    # Training loop
    loss_acc = 0.0
    loss_steps = 0
    for step in range(int(args.max_iters)):
        x, y = _get_batch(data, int(args.block_size), int(args.batch_size), device)

        with ctx:
            _, loss = model(x, y)

        # Skip non-finite losses (can happen with fp16 instability).
        if not torch.isfinite(loss):
            logger.warning("Non-finite loss at step %d: %s (skipping step)", step, float(loss.detach().cpu()))
            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                # allow scaler to adjust
                try:
                    scaler.update()  # type: ignore[attr-defined]
                except Exception:
                    pass
            continue

        loss_acc += float(loss.detach().item())
        loss_steps += 1

        scaled = scaler.scale(loss)
        scaled.backward()

        # Clip gradients for stability.
        if float(args.grad_clip) and float(args.grad_clip) > 0.0:
            try:
                scaler.unscale_(optimizer)  # type: ignore[attr-defined]
            except Exception:
                pass
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.grad_clip))

        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        if step % int(args.log_freq) == 0:
            logger.info(
                "Step %d/%d | loss %.4f | dtype %s | block %d | batch %d",
                step,
                int(args.max_iters),
                loss_acc / max(1, loss_steps),
                dtype,
                int(args.block_size),
                int(args.batch_size),
            )
            loss_acc = 0.0
            loss_steps = 0

    # Save checkpoint in a format that BDHModel loader accepts.
    ckpt = {
        "state_dict": model.state_dict(),
        "config": asdict(cfg) if hasattr(cfg, "__dict__") else None,
        "corpus_bin": str(corpus_bin),
    }
    torch.save(ckpt, out_path)
    logger.info("✓ Saved checkpoint: %s", out_path)
    logger.info(
        "To use it: set BDH_LOCAL_CHECKPOINT_PATH=%s and rerun code/main.py",
        out_path,
    )


if __name__ == "__main__":
    main()
