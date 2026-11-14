import os
import re
import time
import unicodedata
from typing import Any, Dict, List, Optional

from rapidfuzz import fuzz
from sqlalchemy import text

from ai_engine import ai_engine


class FAQVectorEngine:
    """Hybrid search over approved FAQ and long-form knowledge documents."""

    def __init__(self, engine, ai=None):
        self.engine = engine
        self.ai = ai or ai_engine
        self.cache_ttl_seconds = int(os.getenv("KNOWLEDGE_CACHE_TTL_SECONDS", "300"))
        self.minimum_score = float(os.getenv("KNOWLEDGE_RETRIEVAL_MIN_SCORE", "0.43"))
        self._cached_sources: List[Dict[str, Any]] = []
        self._cached_at = 0.0

    def invalidate_cache(self) -> None:
        self._cached_sources = []
        self._cached_at = 0.0

    def load_faqs(self) -> List[Dict[str, Any]]:
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    """
                    SELECT id, question, answer, category, keywords_text,
                           module_id, updated_at
                    FROM dbo.knowledge_base
                    WHERE is_active = 1
                      AND question IS NOT NULL
                      AND answer IS NOT NULL
                    """
                )
            ).mappings().all()
        return [dict(row) for row in rows]

    def _load_documents(self) -> List[Dict[str, Any]]:
        try:
            with self.engine.connect() as conn:
                rows = conn.execute(
                    text(
                        """
                        SELECT
                            id,
                            title,
                            content,
                            category,
                            source_type,
                            source_reference,
                            version,
                            module_id,
                            updated_at
                        FROM dbo.knowledge_documents
                        WHERE is_active = 1
                          AND approval_status = N'approved'
                          AND title IS NOT NULL
                          AND content IS NOT NULL
                        """
                    )
                ).mappings().all()
        except Exception:
            # Allows the application to start once before init_db creates the
            # new table and keeps older databases compatible during migration.
            return []
        return [dict(row) for row in rows]

    def load_sources(self, force: bool = False) -> List[Dict[str, Any]]:
        now = time.monotonic()
        cache_is_fresh = (
            self._cached_sources
            and now - self._cached_at < self.cache_ttl_seconds
        )
        if cache_is_fresh and not force:
            return self._cached_sources

        sources: List[Dict[str, Any]] = []
        for row in self.load_faqs():
            sources.append(
                {
                    "source_id": f'faq:{row["id"]}',
                    "record_id": int(row["id"]),
                    "source_type": "faq",
                    "title": str(row.get("question") or "").strip(),
                    "content": str(row.get("answer") or "").strip(),
                    "category": str(row.get("category") or "عمومی").strip(),
                    "keywords": str(row.get("keywords_text") or "").strip(),
                    "source_reference": "",
                    "version": "",
                    "module_id": row.get("module_id"),
                    "updated_at": row.get("updated_at"),
                }
            )
        for row in self._load_documents():
            sources.append(
                {
                    "source_id": f'doc:{row["id"]}',
                    "record_id": int(row["id"]),
                    "source_type": str(row.get("source_type") or "manual").strip(),
                    "title": str(row.get("title") or "").strip(),
                    "content": str(row.get("content") or "").strip(),
                    "category": str(row.get("category") or "عمومی").strip(),
                    "keywords": "",
                    "source_reference": str(row.get("source_reference") or "").strip(),
                    "version": str(row.get("version") or "").strip(),
                    "module_id": row.get("module_id"),
                    "updated_at": row.get("updated_at"),
                }
            )

        searchable_texts = [
            self._source_search_text(item)
            for item in sources
        ]
        try:
            embeddings = self.ai.create_embeddings(searchable_texts)
        except Exception:
            embeddings = [None] * len(sources)

        for index, source in enumerate(sources):
            source["_embedding"] = embeddings[index] if index < len(embeddings) else None

        self._cached_sources = sources
        self._cached_at = now
        return self._cached_sources

    def find_exact_match(
        self,
        user_question: str,
        allowed_module_ids: Optional[List[int]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return an exact FAQ without loading embeddings or calling Ollama."""
        normalized_question = self.normalize_question(user_question).casefold()
        if not normalized_question:
            return None
        allowed_ids = (
            {int(item) for item in allowed_module_ids}
            if allowed_module_ids is not None
            else None
        )
        for row in self.load_faqs():
            module_id = row.get("module_id")
            if allowed_ids is not None and (
                module_id is None or int(module_id) not in allowed_ids
            ):
                continue
            title = str(row.get("question") or "").strip()
            if self.normalize_question(title).casefold() != normalized_question:
                continue
            return {
                "source_id": f'faq:{row["id"]}',
                "record_id": int(row["id"]),
                "source_type": "faq",
                "title": title,
                "content": str(row.get("answer") or "").strip(),
                "category": str(row.get("category") or "عمومی").strip(),
                "keywords": str(row.get("keywords_text") or "").strip(),
                "source_reference": "",
                "version": "",
                "module_id": module_id,
                "updated_at": row.get("updated_at"),
                "score": 1.0,
                "semantic_score": 1.0,
                "fuzzy_score": 1.0,
                "phrase_score": 1.0,
                "matched_query": user_question,
                "matched_queries": [user_question],
                "matched_query_scores": {user_question: 1.0},
            }
        return None

    @staticmethod
    def normalize_question(value: str) -> str:
        normalized = unicodedata.normalize("NFKC", str(value or ""))
        normalized = normalized.translate(
            str.maketrans(
                {
                    "ي": "ی",
                    "ى": "ی",
                    "ك": "ک",
                    "ة": "ه",
                    "ۀ": "ه",
                }
            )
        )
        normalized = normalized.replace("مؤدیان", "مودیان")
        normalized = re.sub(r"[\u200c\u200e\u200f]", " ", normalized)
        normalized = re.sub(
            r"[^\w\sآ-یa-zA-Z0-9]",
            " ",
            normalized,
            flags=re.UNICODE,
        )
        return " ".join(normalized.strip().split())

    @classmethod
    def _search_variants(cls, value: str) -> List[str]:
        """Add deterministic intent aliases without changing the topic/entity."""
        original = cls.normalize_question(value)
        if not original:
            return []

        variants = [original]
        compact = original.replace("\u200c", " ")

        # Customers describe the same failed-send state in many colloquial
        # forms. Canonicalize only the action/state words and preserve every
        # product/entity word so a WhatsApp problem cannot become a Modian FAQ.
        failed_send_variant = compact
        failed_send_variant = re.sub(
            r"(?:ارسال\s+نشده(?:\s+است)?|فرستاده\s+نشده(?:\s+است)?|"
            r"ارسال\s+نمی\s*شود|نمی\s*رود|نرفته(?:\s+است)?)",
            "ارسال انجام نمی شود",
            failed_send_variant,
        )
        failed_send_variant = re.sub(
            r"(?:راه\s*حل(?:ش)?\s+چیست|چه\s+کار\s+کنم|چیکار\s+کنم|چه\s+باید\s+کرد)",
            "چه مواردی باید بررسی شود",
            failed_send_variant,
        )
        failed_send_variant = " ".join(failed_send_variant.split())
        if failed_send_variant != compact:
            variants.append(failed_send_variant)

        # This alias is only for an unqualified/manual accounting document.
        # Any other entity word (for example انبار or فروش) must keep the
        # customer's original intent instead of inheriting the manual FAQ.
        manual_sanad_words = {
            "از", "باید", "بزن", "بزنم", "بزنن", "بزنند", "بزنیم",
            "بزنید", "ثبت", "چجوری", "چطور", "چگونه", "چیکار", "چی",
            "حسابداری", "دستی", "را", "رو", "زدن", "زنم", "زنی",
            "زنن", "زنند", "زنیم", "زنید", "سند", "کار",
            "کجا", "کنم", "مدریک", "می", "میخوام", "میخواهم",
            "میخوایم", "میخواهیم", "میزنم", "میزنیم", "میزنید",
            "نرم", "افزار", "چه", "یک", "یه",
        }
        words = compact.split()
        if (
            "سند" in words
            and set(words).issubset(manual_sanad_words)
            and re.search(
                r"(?:بزن(?:م|ی|یم|ید|ن|ند)?|زدن|می\s*زن(?:م|ی|یم|ید|ن|ند)?)",
                compact,
            )
        ):
            variants.append("ثبت سند حسابداری دستی چگونه است؟")

        return list(dict.fromkeys(variants))

    @staticmethod
    def _source_search_text(source: Dict[str, Any]) -> str:
        # Retrieval should describe the question, not the (potentially long)
        # answer. Embedding the answer diluted short FAQ titles and caused
        # ordinary paraphrases to match unrelated records.
        return " | ".join(
            part
            for part in [
                str(source.get("title") or "").strip(),
                str(source.get("keywords") or "").strip(),
                str(source.get("category") or "").strip(),
            ]
            if part
        )

    @staticmethod
    def _dot_similarity(first: Any, second: Any) -> float:
        if first is None or second is None:
            return 0.0
        try:
            return float(sum(float(a) * float(b) for a, b in zip(first, second)))
        except Exception:
            return 0.0

    def find_matches(
        self,
        user_question: str,
        limit: int = 5,
        allowed_module_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        original_question = self.normalize_question(user_question)
        if not original_question:
            return []

        # Search the customer's wording directly. Model rewrites can change
        # intent and add unnecessary Ollama latency. Embeddings still support
        # normal paraphrases.
        search_questions = self._search_variants(original_question)
        sources = self.load_sources()
        if allowed_module_ids is not None:
            allowed_ids = {int(item) for item in allowed_module_ids}
            sources = [
                source
                for source in sources
                if source.get("module_id") is not None
                and int(source["module_id"]) in allowed_ids
            ]
        if not sources:
            return []

        try:
            query_embeddings = self.ai.create_embeddings(search_questions)
        except Exception:
            query_embeddings = [None] * len(search_questions)

        results: List[Dict[str, Any]] = []
        for source in sources:
            candidate_phrases = [
                self.normalize_question(source.get("title") or ""),
                *[
                    self.normalize_question(line)
                    for line in str(source.get("keywords") or "").splitlines()
                    if line.strip()
                ],
            ]
            searchable_title = self.normalize_question(
                " ".join(
                    [
                        str(source.get("title") or ""),
                        str(source.get("keywords") or ""),
                        str(source.get("category") or ""),
                    ]
                )
            )
            best_variant = original_question
            phrase_score = 0.0
            fuzzy_score = 0.0
            semantic_score = 0.0
            final_score = 0.0
            for index, search_question in enumerate(search_questions):
                variant_phrase_score = max(
                    (
                        fuzz.ratio(search_question, phrase) / 100.0
                        for phrase in candidate_phrases
                        if phrase
                    ),
                    default=0.0,
                )
                variant_fuzzy_score = (
                    fuzz.token_set_ratio(search_question, searchable_title) / 100.0
                )
                query_embedding = (
                    query_embeddings[index]
                    if index < len(query_embeddings)
                    else None
                )
                variant_semantic_score = self._dot_similarity(
                    query_embedding,
                    source.get("_embedding"),
                )
                if query_embedding is None or source.get("_embedding") is None:
                    variant_final_score = variant_fuzzy_score
                else:
                    variant_final_score = (
                        variant_semantic_score * 0.82
                        + variant_fuzzy_score * 0.18
                    )

                if len(search_question) >= 10 and len(search_question.split()) >= 3:
                    # Raw character similarity overvalues generic frames such
                    # as "اگر ... ارسال نشود چه باید کرد؟". Require semantic
                    # support before phrase similarity can raise a candidate.
                    phrase_supported_score = (
                        1.0
                        if variant_phrase_score >= 0.98
                        else (
                            variant_phrase_score * 0.65
                            + variant_semantic_score * 0.35
                        )
                    )
                    variant_final_score = max(
                        variant_final_score,
                        phrase_supported_score,
                    )

                if variant_final_score > final_score:
                    best_variant = search_question
                    phrase_score = variant_phrase_score
                    fuzzy_score = variant_fuzzy_score
                    semantic_score = variant_semantic_score
                    final_score = variant_final_score

            if final_score < self.minimum_score:
                continue
            public_source = {
                key: value
                for key, value in source.items()
                if key != "_embedding"
            }
            public_source.update(
                {
                    "score": float(final_score),
                    "semantic_score": float(semantic_score),
                    "fuzzy_score": float(fuzzy_score),
                    "phrase_score": float(phrase_score),
                    "matched_query": original_question,
                    "search_variant": best_variant,
                }
            )
            results.append(public_source)

        results.sort(key=lambda item: item["score"], reverse=True)
        return results[: max(1, int(limit))]

    def find_evidence(
        self,
        subquestions: List[str],
        per_query: int = 4,
        max_total: int = 10,
        allowed_module_ids: Optional[List[int]] = None,
    ) -> List[Dict[str, Any]]:
        best_by_id: Dict[str, Dict[str, Any]] = {}
        for question in subquestions:
            for match in self.find_matches(
                question,
                limit=per_query,
                allowed_module_ids=allowed_module_ids,
            ):
                source_id = str(match.get("source_id"))
                previous = best_by_id.get(source_id)
                if previous is None:
                    stored_match = dict(match)
                    stored_match["matched_queries"] = [question]
                    stored_match["matched_query_scores"] = {
                        question: float(match["score"])
                    }
                    best_by_id[source_id] = stored_match
                    continue

                matched_queries = list(previous.get("matched_queries") or [])
                if question not in matched_queries:
                    matched_queries.append(question)
                matched_query_scores = dict(
                    previous.get("matched_query_scores") or {}
                )
                matched_query_scores[question] = max(
                    float(match["score"]),
                    float(matched_query_scores.get(question, 0.0)),
                )
                if match["score"] > previous["score"]:
                    stored_match = dict(match)
                    stored_match["matched_queries"] = matched_queries
                    stored_match["matched_query_scores"] = matched_query_scores
                    best_by_id[source_id] = stored_match
                else:
                    previous["matched_queries"] = matched_queries
                    previous["matched_query_scores"] = matched_query_scores

        results = sorted(
            best_by_id.values(),
            key=lambda item: item["score"],
            reverse=True,
        )
        return results[:max_total]

    def find_best_match(self, user_question: str) -> Dict[str, Any]:
        """Compatibility adapter for older callers."""
        matches = self.find_matches(user_question, limit=5)
        top_matches = [
            {
                "item": {
                    "id": item["record_id"],
                    "question": item["title"],
                    "answer": item["content"],
                    "category": item["category"],
                },
                "score": item["score"],
                "semantic_score": item["semantic_score"],
                "fuzzy_score": item["fuzzy_score"],
            }
            for item in matches
        ]
        best = top_matches[0] if top_matches else None
        return {
            "best": best,
            "top_matches": top_matches,
            "rewrite": None,
            "judge": None,
            "judge_confidence": best["score"] if best else 0.0,
        }
