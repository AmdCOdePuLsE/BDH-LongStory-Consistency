"""Evidence dossier generator for narrative/backstory consistency.

This module produces a dossier that explicitly links *verbatim excerpts* from
the primary text (the novel) to specific backstory claims, along with a short
analysis of whether each excerpt supports, contradicts, or contextualizes the
claim.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import re
import unicodedata

import logging

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from config import CHUNK_OVERLAP_WORDS, CHUNK_SIZE_WORDS

logger = logging.getLogger(__name__)


class EvidenceGenerator:
    """Generate comprehensive evidence dossiers for each narrative prediction.

    Produces a dossier that adheres to:
    - Excerpts from the primary text (verbatim)
    - Explicit linkage: each excerpt is tied to a backstory claim
    - Analysis: concise explanation of constraint/refutation
    """

    def __init__(self, backstory: str, narrative: str) -> None:
        self.backstory = backstory
        self.narrative = narrative

    @staticmethod
    def _normalize_space(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _normalize_for_matching(text: str) -> str:
        """Normalize text for retrieval/matching without affecting verbatim excerpts.

        We keep dossier excerpts verbatim, but use a more robust normalization
        for token overlap + TF-IDF similarity so Unicode punctuation/diacritics
        don't prevent matches (e.g., "Château d’If").
        """
        if not text:
            return ""
        # Normalize common curly quotes/dashes to ASCII-ish forms.
        text = (
            text.replace("\u2019", "'")
            .replace("\u2018", "'")
            .replace("\u201c", '"')
            .replace("\u201d", '"')
            .replace("\u2013", "-")
            .replace("\u2014", "-")
            .replace("\u00a0", " ")
        )
        # Strip diacritics while keeping base letters.
        decomposed = unicodedata.normalize("NFKD", text)
        without_marks = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
        return EvidenceGenerator._normalize_space(without_marks).lower()

    @staticmethod
    def _split_sentences(text: str) -> List[str]:
        # Conservative sentence splitter that works reasonably on novels.
        # Keeps punctuation; avoids external dependencies.
        cleaned = EvidenceGenerator._normalize_space(text)
        if not cleaned:
            return []
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        return [p.strip() for p in parts if p and p.strip()]

    @staticmethod
    def _tokenize_for_overlap(text: str) -> List[str]:
        # Simple word tokenizer for overlap scoring (lowercased, alnum words).
        norm = EvidenceGenerator._normalize_for_matching(text)
        return re.findall(r"[a-z0-9']+", norm)

    @staticmethod
    def _stopwords() -> set:
        # Minimal stopword list to make overlap scoring less noisy.
        return {
            "a",
            "an",
            "and",
            "are",
            "as",
            "at",
            "be",
            "but",
            "by",
            "for",
            "from",
            "has",
            "have",
            "he",
            "her",
            "his",
            "i",
            "in",
            "is",
            "it",
            "its",
            "of",
            "on",
            "or",
            "she",
            "that",
            "the",
            "their",
            "them",
            "then",
            "there",
            "these",
            "they",
            "this",
            "to",
            "was",
            "were",
            "with",
            "you",
            "your",
        }

    @staticmethod
    def _extract_years(text: str) -> List[str]:
        return re.findall(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", text)

    @staticmethod
    def _extract_proper_nouns(text: str) -> List[str]:
        # Heuristic: capitalized tokens (likely names/places), excluding common sentence starters.
        # Normalize diacritics first so names like "Château" are detectable.
        cleaned = unicodedata.normalize("NFKD", text)
        cleaned = "".join(ch for ch in cleaned if not unicodedata.combining(ch))
        candidates = re.findall(r"\b[A-Z][a-z]{2,}\b", cleaned)
        drop = {
            "The",
            "A",
            "An",
            "I",
            # Pronouns / common claim headers that are not useful anchors.
            "His",
            "Her",
            "He",
            "She",
            "Family",
            "Trauma",
        }
        return [c for c in candidates if c not in drop]

    def _key_terms(self, claim: str) -> Dict[str, Any]:
        # Drop very generic tokens that otherwise create false "relevance" matches.
        generic = {
            "father",
            "mother",
            "family",
            "child",
            "children",
            "son",
            "daughter",
            "man",
            "woman",
            "life",
            "death",
            "hand",
            "hands",
            "watching",
        }

        toks = [
            t
            for t in self._tokenize_for_overlap(claim)
            if len(t) >= 4 and t not in self._stopwords() and t not in generic
        ]
        years = self._extract_years(claim)
        props = self._extract_proper_nouns(claim)
        # Keep a small, stable set of terms.
        uniq_toks: List[str] = []
        seen = set()
        for t in toks:
            if t in seen:
                continue
            seen.add(t)
            uniq_toks.append(t)
            if len(uniq_toks) >= 18:
                break
        return {"tokens": uniq_toks, "years": years, "proper_nouns": props}

    def _extract_backstory_claims(self, max_claims: int = 10) -> List[str]:
        """Extract candidate backstory claims.

        The dataset's backstories are often paragraph-like. We approximate
        claims by selecting informative sentences/lines.
        """
        text = self._normalize_space(self.backstory)
        if not text:
            return []

        # Prefer sentence boundaries but fall back to line breaks if present.
        sentences = self._split_sentences(text)
        if not sentences:
            sentences = [s.strip() for s in self.backstory.splitlines() if s.strip()]

        # Filter out very short / non-claim-like sentences.
        claim_like: List[str] = []
        for s in sentences:
            s_norm = self._normalize_space(s)
            if len(s_norm) < 40:
                continue
            wc = len(s_norm.split())
            if wc < 8:
                continue
            # Keep sentences that look like assertions about history/traits.
            s_low = s_norm.lower()
            if any(
                cue in s_low
                for cue in (
                    "grew up",
                    "raised",
                    "as a child",
                    "childhood",
                    "in his youth",
                    "in her youth",
                    "never ",
                    "always ",
                    "afraid",
                    "fear",
                    "trauma",
                    "believes",
                    "vowed",
                    "swore",
                    "cannot",
                    "won't",
                    "didn't",
                    "doesn't",
                    "was ",
                    "is ",
                    "had ",
                )
            ):
                # Strip leading "**Label**:" style tags if present to keep claims clean.
                s_norm = re.sub(r"^\*\*[^*]+\*\*:\s*", "", s_norm).strip()
                claim_like.append(s_norm)

        # De-duplicate while preserving order.
        seen = set()
        claims: List[str] = []
        for c in claim_like:
            key = c.lower()
            if key in seen:
                continue
            seen.add(key)
            claims.append(c)
            if len(claims) >= max_claims:
                break

        # If nothing matched cues, just take the first few sentences as claims.
        if not claims:
            claims = [self._normalize_space(s) for s in sentences[: min(max_claims, len(sentences))]]

        return claims

    def _chunk_narrative(
        self, chunk_words: int = CHUNK_SIZE_WORDS, overlap_words: int = CHUNK_OVERLAP_WORDS
    ) -> List[Dict[str, Any]]:
        """Chunk the full narrative into overlapping passages for retrieval.

        Note: We align chunking to BDH processing settings so indices and word
        spans are interpretable across artifacts.
        """
        words = self.narrative.split()
        if not words:
            return []
        step = max(1, chunk_words - overlap_words)
        chunks: List[Dict[str, Any]] = []
        for start in range(0, len(words), step):
            end = min(len(words), start + chunk_words)
            chunk_text = " ".join(words[start:end])
            chunks.append(
                {
                    "chunk_idx": len(chunks),
                    "start_word": start,
                    "end_word": end,
                    "text": chunk_text,
                }
            )
            if end >= len(words):
                break
        return chunks

    def _best_excerpt_within_chunk(self, claim: str, chunk_text: str) -> str:
        """Pick a short verbatim excerpt (2–4 sentences) from a chunk."""
        sentences = self._split_sentences(chunk_text)
        if not sentences:
            # Fall back: first ~500 chars.
            return chunk_text[:500].strip()

        kt = self._key_terms(claim)
        claim_toks = set(kt["tokens"])
        if not claim_toks and not kt["years"] and not kt["proper_nouns"]:
            return " ".join(sentences[:2]).strip()

        best_score = -1.0
        best_span: Tuple[int, int] = (0, min(2, len(sentences)))

        # Evaluate windows of 2–4 sentences.
        for win in (2, 3, 4):
            for i in range(0, max(1, len(sentences) - win + 1)):
                window = " ".join(sentences[i : i + win])
                win_norm = self._normalize_for_matching(window)
                win_toks = set(t for t in self._tokenize_for_overlap(window) if len(t) >= 4 and t not in self._stopwords())
                inter = len(claim_toks & win_toks)
                # Bonus for matching explicit years or proper nouns.
                year_hits = sum(1 for y in kt["years"] if y in window)
                # If the claim has a year, also prefer windows that mention *any* year
                # alongside claim anchors. This helps surface explicit year mismatches
                # (claim: 1815, excerpt: 1819) without requiring the claim-year to appear.
                any_years = self._extract_years(window) if kt["years"] else []
                prop_hits = sum(1 for p in kt["proper_nouns"] if self._normalize_for_matching(p) in win_norm)
                year_any_bonus = 0.0
                if any_years and (prop_hits > 0 or inter >= 2):
                    year_any_bonus = 1.0
                score = float(inter) + 2.0 * float(year_hits) + 1.5 * float(prop_hits) + year_any_bonus
                if score > best_score:
                    best_score = score
                    best_span = (i, i + win)

        excerpt = " ".join(sentences[best_span[0] : best_span[1]]).strip()
        # Keep the excerpt reasonably sized.
        if len(excerpt) > 900:
            excerpt = excerpt[:900].rstrip() + "…"
        return excerpt

    def _analyze_excerpt(self, claim: str, excerpt: str) -> Dict[str, Any]:
        """Grounded, conservative analysis of an excerpt against a claim.

        This does not attempt full logical entailment. It focuses on:
        - Relevance (does the excerpt mention key terms / names / dates?)
        - A cautious stance label for the dossier narrative.
        """
        kt = self._key_terms(claim)
        e_low = self._normalize_for_matching(excerpt)

        token_hits: List[str] = [t for t in kt["tokens"] if t in e_low]
        year_hits: List[str] = [y for y in kt["years"] if y in excerpt]
        prop_hits: List[str] = [p for p in kt["proper_nouns"] if self._normalize_for_matching(p) in e_low]

        relevance_score = float(len(token_hits)) + 2.0 * float(len(year_hits)) + 1.5 * float(len(prop_hits))

        has_anchor = bool(year_hits) or bool(prop_hits)
        enough_keywords = len(token_hits) >= 4

        # If the excerpt hits mostly entity anchors (names/places) but misses the
        # claim's more specific action/detail terms, treat it as UNSUPPORTED rather
        # than evidence of consistency. This is common when a synthetic backstory
        # mentions real entities from the book but invents specific events.
        claim_years = kt["years"]
        excerpt_years = self._extract_years(excerpt)
        mostly_anchor_hits = False
        if prop_hits and not year_hits:
            # Heuristic: token hits are not meaningfully larger than anchor hits.
            # (token_hits includes some name tokens; we allow a small margin.)
            if len(token_hits) <= (len(prop_hits) + 1):
                mostly_anchor_hits = True

        # Conservative contradiction heuristics.
        # We only emit CONTRADICTS when the excerpt appears to reference the same
        # anchored entity (name/year) but conflicts on an explicit, checkable fact.

        # Year mismatch: claim contains a specific year, excerpt contains a different year,
        # and there is at least one other anchor hit (proper noun or many keywords).
        year_mismatch = False
        if claim_years and excerpt_years:
            claim_year_set = set(claim_years)
            excerpt_year_set = set(excerpt_years)
            # mismatch if excerpt has year(s) but none of the claim years are present.
            if claim_year_set.isdisjoint(excerpt_year_set):
                year_mismatch = True

        # Negation mismatch: claim uses strong negation, excerpt mentions multiple key terms.
        claim_low = self._normalize_for_matching(claim)
        has_strong_neg = any(p in claim_low for p in (" never ", " did not ", " didn't ", " cannot ", " can't "))
        negation_mismatch = has_strong_neg and (len(token_hits) >= 5 or (prop_hits and len(token_hits) >= 3))

        # If the claim contains explicit anchors (dates/names), require at least
        # one anchor hit or many specific keyword hits.
        if (kt["years"] or kt["proper_nouns"]) and not has_anchor and not enough_keywords:
            stance = "NOT_RELEVANT"
            summary = (
                "The claim contains specific anchors (names/dates), but this excerpt does not mention them; "
                "treat it as non-evidence for this claim."
            )
        elif relevance_score < 3.5:
            stance = "NOT_RELEVANT"
            summary = (
                "The excerpt does not directly mention the claim's key details (names/dates/keywords), "
                "so it provides weak or no direct evidence for/against the claim."
            )
        elif mostly_anchor_hits and (kt["years"] or len(kt["proper_nouns"]) >= 2):
            stance = "UNSUPPORTED"
            summary = (
                "The excerpt mentions some of the claim's entities (names/places) but does not contain the claim's more specific "
                "details (e.g., the described event/action/date). Treat this claim as currently unsupported by the retrieved text."
            )
        elif year_mismatch and (prop_hits or len(token_hits) >= 5):
            stance = "CONTRADICTS"
            summary = (
                "The excerpt appears to reference the same situation/entity but conflicts with an explicit year/date in the claim. "
                "Treat as a likely contradiction signal."
            )
        elif negation_mismatch and (prop_hits or len(token_hits) >= 6):
            stance = "CONTRADICTS"
            summary = (
                "The claim includes strong negation, while the excerpt overlaps with many claim details; "
                "treat as a potential contradiction signal (verify manually)."
            )
        else:
            stance = "CONTEXT"
            summary = (
                "The excerpt overlaps with specific details from the claim; treat it as contextual evidence. "
                "Confirm support/contradiction by checking whether the narrative explicitly affirms or denies the claimed facts."
            )

        return {
            "stance": stance,
            "relevance_score": relevance_score,
            "token_hits": token_hits[:8],
            "year_hits": year_hits,
            "excerpt_years": excerpt_years,
            "proper_hits": prop_hits[:6],
            "summary": summary,
        }

    def _retrieve_evidence(self, claims: List[str], top_k: int = 3, min_similarity: float = 0.05) -> List[Dict[str, Any]]:
        """Retrieve top-k narrative passages per claim.

        Uses a blended TF-IDF similarity (word ngrams + character ngrams) to
        improve matching of names, rare terms, and dates.
        """
        chunks = self._chunk_narrative()
        if not chunks or not claims:
            return []

        # Use robust normalization for similarity, but keep original chunk text for excerpts.
        chunk_texts = [self._normalize_for_matching(c["text"]) for c in chunks]
        word_vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            max_features=50000,
        )
        char_vectorizer = TfidfVectorizer(
            lowercase=True,
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=50000,
        )
        Xw = word_vectorizer.fit_transform(chunk_texts)
        Xc = char_vectorizer.fit_transform(chunk_texts)

        evidence: List[Dict[str, Any]] = []
        for claim_idx, claim in enumerate(claims):
            claim_norm = self._normalize_for_matching(claim)
            qw = word_vectorizer.transform([claim_norm])
            qc = char_vectorizer.transform([claim_norm])

            sims_w = cosine_similarity(qw, Xw).ravel()
            sims_c = cosine_similarity(qc, Xc).ravel()
            sims = 0.7 * sims_w + 0.3 * sims_c
            if sims.size == 0:
                continue
            ranked = np.argsort(-sims)
            # Filter very weak hits, but always return at least one passage.
            filtered: List[int] = [int(i) for i in ranked if float(sims[int(i)]) >= float(min_similarity)]
            if not filtered:
                filtered = [int(ranked[0])]
            top = filtered[: max(1, int(top_k))]
            claim_evidence: List[Dict[str, Any]] = []
            for rank, chunk_i in enumerate(top, start=1):
                ch = chunks[int(chunk_i)]
                excerpt = self._best_excerpt_within_chunk(claim, ch["text"])
                analysis = self._analyze_excerpt(claim, excerpt)
                claim_evidence.append(
                    {
                        "rank": int(rank),
                        "similarity": float(sims[int(chunk_i)]),
                        "chunk_idx": int(ch["chunk_idx"]),
                        "start_word": int(ch["start_word"]),
                        "end_word": int(ch["end_word"]),
                        "excerpt": excerpt,
                        "stance": analysis["stance"],
                        "analysis": analysis,
                    }
                )
            evidence.append({"claim_idx": int(claim_idx), "claim": claim, "evidence": claim_evidence})

        return evidence

    @staticmethod
    def _compute_evidence_coverage(evidence_map: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Summarize how much retrieved evidence is actually relevant.

        We treat any excerpt whose stance is not NOT_RELEVANT as "relevant".
        """
        num_claims = len(evidence_map)
        per_claim_relevant: List[int] = []
        for entry in evidence_map:
            evs = entry.get("evidence", []) or []
            relevant = sum(1 for ev in evs if str(ev.get("stance", "")).upper() != "NOT_RELEVANT")
            per_claim_relevant.append(int(relevant))
        relevant_claims = sum(1 for c in per_claim_relevant if c > 0)
        return {
            "num_claims": int(num_claims),
            "per_claim_relevant": per_claim_relevant,
            "relevant_claims": int(relevant_claims),
            "coverage_ratio": float(relevant_claims / num_claims) if num_claims else 0.0,
        }

    def get_evidence_map(self, max_claims: int = 10, top_k: int = 3) -> Tuple[List[str], List[Dict[str, Any]], Dict[str, Any]]:
        """Public helper to retrieve evidence and a coverage summary.

        Returns: (claims, evidence_map, coverage_summary)
        """
        claims = self._extract_backstory_claims(max_claims=max_claims)
        evidence_map = self._retrieve_evidence(claims, top_k=top_k)
        coverage = self._compute_evidence_coverage(evidence_map)
        return claims, evidence_map, coverage

    def generate_dossier(
        self,
        state_evolution: Dict[str, Any],
        consistency_score: float,
        prediction: int,
        confidence: float,
        violations: Optional[List[Dict[str, Any]]] = None,
    ) -> str:
        """Generate a formatted, human-readable evidence dossier.

        The dossier prioritizes explicit excerpt↔claim linkages, and includes
        BDH state evolution as supporting metadata (not as primary evidence).
        """
        if violations is None:
            violations = []

        claims, evidence_map, coverage = self.get_evidence_map(max_claims=10, top_k=3)

        dossier_lines: List[str] = [
            "=" * 80,
            "NARRATIVE CONSISTENCY ANALYSIS - EVIDENCE DOSSIER",
            "Using Baby Dragon Hatchling (BDH) by Pathway",
            "=" * 80,
            "",
            "## 1. BACKSTORY CLAIMS (Parsed)",
            "Each claim below is a concrete assertion extracted from the hypothetical backstory.",
            "",
        ]

        if not claims:
            dossier_lines.append("(No claims could be extracted from backstory text.)")
        else:
            for i, c in enumerate(claims, start=1):
                dossier_lines.append(f"Claim {i}: {c}")

        dossier_lines.extend(
            [
                "",
                "## 2. EXCERPTS FROM THE PRIMARY TEXT (Verbatim) WITH CLAIM LINKAGE",
                "Every excerpt below is copied verbatim from the novel and explicitly tied to a backstory claim.",
                "",
            ]
        )

        if not evidence_map:
            dossier_lines.append("(No evidence could be retrieved from the narrative text.)")
        else:
            for entry in evidence_map:
                claim_idx = int(entry["claim_idx"]) + 1
                claim_text = str(entry["claim"])
                dossier_lines.append(f"### Claim {claim_idx}: {claim_text}")
                rel_counts = coverage.get("per_claim_relevant") or []
                if claim_idx - 1 < len(rel_counts) and int(rel_counts[claim_idx - 1]) == 0:
                    dossier_lines.append(
                        "(No directly relevant passages were retrieved for this claim; excerpts below are weak matches and may be non-evidence.)"
                    )
                for ev in entry.get("evidence", []):
                    dossier_lines.append("")
                    dossier_lines.append(
                        f"Excerpt {int(ev.get('rank', 0))} (retrieval chunk {int(ev.get('chunk_idx', -1))}, "
                        f"approx words {int(ev.get('start_word', 0))}-{int(ev.get('end_word', 0))}, "
                        f"similarity={float(ev.get('similarity', 0.0)):.3f}):"
                    )
                    dossier_lines.append(f"\"{str(ev.get('excerpt', '')).strip()}\"")
                    dossier_lines.append("Analysis of constraint/refutation:")
                    stance = str(ev.get("stance", "CONTEXT"))
                    analysis = ev.get("analysis") or {}
                    hits_bits: List[str] = []
                    if analysis.get("year_hits"):
                        hits_bits.append(f"years={analysis.get('year_hits')}")
                    if analysis.get("proper_hits"):
                        hits_bits.append(f"names={analysis.get('proper_hits')}")
                    if analysis.get("token_hits"):
                        hits_bits.append(f"keywords={analysis.get('token_hits')}")
                    hits_str = "; ".join(hits_bits) if hits_bits else "no direct keyword/name/date matches"

                    dossier_lines.append(f"- Stance: {stance}")
                    dossier_lines.append(f"- Relevance signals: {hits_str}")
                    dossier_lines.append(f"- Rationale: {analysis.get('summary', '')}")
                dossier_lines.append("")

        dossier_lines.extend(
            [
                "## 3. CONSISTENCY JUDGMENT (Binary)",
                "",
                f"PREDICTION: {'CONSISTENT (1)' if int(prediction) == 1 else 'INCONSISTENT (0)'}",
                f"Confidence: {float(confidence):.0%}",
                f"Evidence coverage: {int(coverage.get('relevant_claims', 0))}/{int(coverage.get('num_claims', 0))} claims had at least one relevant excerpt",
                "Note: If evidence coverage is low, treat this judgment as weakly supported by text and rely on manual verification.",
                "",
                "## 4. BDH STATE EVOLUTION METADATA (Supporting)",
                f"Consistency Score: {float(consistency_score):.3f} (range: 0.0 to 1.0)",
                f"Total chunks processed (BDH): {state_evolution.get('total_chunks', 'N/A')}",
                f"Mean state divergence: {state_evolution.get('mean_divergence', 0.0):.4f}",
                f"Max state divergence: {state_evolution.get('max_divergence', 0.0):.4f}",
                f"Std divergence: {state_evolution.get('std_divergence', 0.0):.4f}",
                f"Smooth evolution: {state_evolution.get('smooth_evolution', False)}",
                f"Detected violation signals (BDH heuristic): {len(violations)}",
                "",
                "Note: The primary evidence is the verbatim excerpt↔claim linkage above.",
                "BDH divergence/violations are auxiliary signals and should not replace textual evidence.",
                "",
                "=" * 80,
            ]
        )

        return "\n".join(dossier_lines)
