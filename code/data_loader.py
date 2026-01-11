"""Dataset loading utilities for KDSH Track B."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import logging

import pandas as pd

from config import BOOKS_DIR, CSV_DIR

logger = logging.getLogger(__name__)


class DataLoader:
    """Loads KDSH dataset from CSV files and narrative text files.

    Expected CSV columns:
    - story_id: int
    - backstory: str

    Optional label columns (if present):
    - label / consistent / is_consistent

    Narratives are read from `data/books/` with robust filename pattern matching.
    """

    def __init__(self, csv_dir: Path = CSV_DIR, books_dir: Path = BOOKS_DIR) -> None:
        self.csv_dir = csv_dir
        self.books_dir = books_dir

        self._book_text_cache: Dict[str, str] = {}
        self._book_path_index: Dict[str, Path] = self._build_book_index()

        if not self.csv_dir.exists():
            raise FileNotFoundError(f"CSV directory not found: {self.csv_dir}")
        if not self.books_dir.exists():
            raise FileNotFoundError(f"Books directory not found: {self.books_dir}")

        logger.info("DataLoader initialized")
        logger.info("  CSV dir: %s", self.csv_dir)
        logger.info("  Books dir: %s", self.books_dir)

    @staticmethod
    def _normalize_key(value: str) -> str:
        """Normalize a string key for fuzzy matching (case/space/punct tolerant)."""
        cleaned = "".join(ch.lower() for ch in value.strip() if ch.isalnum())
        return cleaned

    def _build_book_index(self) -> Dict[str, Path]:
        """Build a normalized index from book name -> path for .txt narratives."""
        index: Dict[str, Path] = {}
        for p in self.books_dir.glob("*.txt"):
            index[self._normalize_key(p.stem)] = p
            index[self._normalize_key(p.name)] = p
        return index

    def _resolve_book_path(self, book_name: str) -> Optional[Path]:
        """Resolve a book_name to an existing .txt path in a robust way."""
        if not book_name:
            return None

        # direct
        direct = self.books_dir / book_name
        if direct.exists():
            return direct
        direct_txt = self.books_dir / f"{book_name}.txt"
        if direct_txt.exists():
            return direct_txt

        key = self._normalize_key(book_name)
        if key in self._book_path_index:
            return self._book_path_index[key]
        key_txt = self._normalize_key(f"{book_name}.txt")
        return self._book_path_index.get(key_txt)

    def load_csv(self, name: str = "train.csv") -> pd.DataFrame:
        """Load CSV file (train.csv or test.csv)."""
        path = self.csv_dir / name
        logger.info("Loading %s...", name)

        if not path.exists():
            raise FileNotFoundError(f"CSV file not found: {path}")

        df = pd.read_csv(path, encoding="utf-8")
        logger.info("✓ Loaded %d rows from %s", len(df), name)
        logger.info("  Columns: %s", list(df.columns))

        # Support multiple schema variants.
        # Primary (as spec): story_id + backstory
        # Observed in your data: id + content (+ book_name + label)
        if "story_id" not in df.columns and "id" in df.columns:
            df = df.rename(columns={"id": "story_id"})
        if "backstory" not in df.columns and "content" in df.columns:
            df = df.rename(columns={"content": "backstory"})

        if "story_id" not in df.columns or "backstory" not in df.columns:
            raise ValueError(
                "CSV must have story identifier and backstory columns. Supported: "
                "['story_id','backstory'] or ['id','content']. Got: "
                f"{list(df.columns)}"
            )

        return df

    def load_narrative(self, story_id: int, book_name: Optional[str] = None) -> str:
        """Load narrative text for `story_id`.

        Tries multiple filename patterns:
        - story_1.txt
        - 1.txt
        - story_0001.txt
        - 0001.txt
        """
        # Prefer book_name if present (your dataset uses whole-book files)
        if book_name:
            cached = self._book_text_cache.get(book_name)
            if cached is not None:
                return cached

            p = self._resolve_book_path(book_name)
            if p is not None and p.exists():
                text = p.read_text(encoding="utf-8", errors="replace")
                self._book_text_cache[book_name] = text
                logger.debug("✓ Loaded narrative for book '%s' (%s)", book_name, p.name)
                return text

        possible_names = [
            f"story_{story_id}.txt",
            f"{story_id}.txt",
            f"story_{story_id:04d}.txt",
            f"{story_id:04d}.txt",
        ]

        for filename in possible_names:
            path = self.books_dir / filename
            if path.exists():
                text = path.read_text(encoding="utf-8", errors="replace")
                logger.debug("✓ Loaded narrative for story %s (%s)", story_id, filename)
                return text

        available = list(self.books_dir.glob("*.txt"))[:5]
        logger.error("Narrative for story %s not found!", story_id)
        logger.error("Tried: %s", possible_names)
        logger.error("Available samples: %s", [f.name for f in available])
        raise FileNotFoundError(f"Story {story_id} narrative not found in {self.books_dir}")

    def get_story_pair(self, story_id: int, df: pd.DataFrame) -> Tuple[str, str]:
        """Get (backstory, narrative) for a story_id."""
        if "story_id" not in df.columns:
            raise ValueError("DataFrame missing 'story_id' column")

        matches = df.loc[df["story_id"] == story_id]
        if matches.empty:
            raise ValueError(f"Story {story_id} not in CSV")

        row = matches.iloc[0]
        backstory = str(row["backstory"])
        book_name = str(row["book_name"]) if "book_name" in row.index else None
        narrative = self.load_narrative(int(story_id), book_name=book_name)
        return backstory, narrative

    def get_all_story_pairs(self, csv_name: str = "train.csv") -> List[Tuple[int, str, str]]:
        """Get all (story_id, backstory, narrative) tuples."""
        df = self.load_csv(csv_name)

        pairs: List[Tuple[int, str, str]] = []
        for _, row in df.iterrows():
            story_id = int(row["story_id"])
            backstory = str(row["backstory"])

            try:
                narrative = self.load_narrative(story_id)
                pairs.append((story_id, backstory, narrative))
            except FileNotFoundError as exc:
                logger.warning("Skipping story %s: %s", story_id, exc)

        logger.info("✓ Loaded %d complete story pairs", len(pairs))
        return pairs
