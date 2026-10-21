import os
import re
from typing import Any, Dict, List, Optional


class KnowledgeAnswerService:
    """Orchestrates decomposition, retrieval and grounded answer composition."""

    def __init__(
        self,
        retriever,
        ai,
        minimum_confidence: Optional[float] = None,
        minimum_evidence_score: Optional[float] = None,
    ):
        self.retriever = retriever
        self.ai = ai
        self.minimum_confidence = (
            float(minimum_confidence)
            if minimum_confidence is not None
            else float(os.getenv("KNOWLEDGE_ANSWER_MIN_CONFIDENCE", "0.68"))
        )
        self.minimum_evidence_score = (
            float(minimum_evidence_score)
            if minimum_evidence_score is not None
            else float(os.getenv("KNOWLEDGE_ANSWER_MIN_EVIDENCE_SCORE", "0.68"))
        )

    def answer(
        self,
        question: str,
        allowed_module_ids: Optional[List[int]] = None,
    ) -> Optional[Dict[str, Any]]:
        clean_question = str(question or "").strip()
        if not clean_question:
            return None

        exact_finder = getattr(self.retriever, "find_exact_match", None)
        exact_evidence = (
            exact_finder(
                clean_question,
                allowed_module_ids=allowed_module_ids,
            )
            if callable(exact_finder)
            else None
        )
        if exact_evidence:
            subquestions = [clean_question]
            evidence = [exact_evidence]
        else:
            subquestions = self.ai.decompose_question(clean_question)
            if not subquestions:
                subquestions = [clean_question]
            evidence = self.retriever.find_evidence(
                subquestions,
                allowed_module_ids=allowed_module_ids,
            )
        evidence = [
            item
            for item in evidence
            if self._evidence_score(item) >= self.minimum_evidence_score
        ]
        evidence = self._keep_competitive_evidence(evidence, subquestions)
        if not evidence:
            return None

        best_evidence = max(
            evidence,
            key=lambda item: self._evidence_score(item),
        )
        is_direct_match = (
            len(subquestions) == 1
            and (
                self._safe_float(best_evidence.get("phrase_score")) >= 0.90
                or (
                    len(evidence) == 1
                    and self._evidence_score(best_evidence) >= 0.82
                )
            )
        )
        if is_direct_match:
            composition = {
                "answer": str(best_evidence.get("content") or "").strip(),
                "used_source_ids": [str(best_evidence.get("source_id") or "")],
                "answered_parts": subquestions,
                "unanswered_parts": [],
                "confidence": self._evidence_score(best_evidence),
            }
        else:
            composition = self.ai.compose_grounded_answer(
                clean_question,
                subquestions,
                evidence,
            )
        answer = self._sanitize_public_text(composition.get("answer"))
        confidence = self._safe_float(composition.get("confidence"))
        available_ids = {
            str(item.get("source_id"))
            for item in evidence
            if item.get("source_id")
        }
        used_ids = [
            str(source_id)
            for source_id in composition.get("used_source_ids") or []
            if str(source_id) in available_ids
        ]

        # Reject answers with invented source IDs or without strong enough
        # evidence. The caller can then send the user to human support.
        claimed_ids = {
            str(source_id)
            for source_id in composition.get("used_source_ids") or []
        }
        if (
            not answer
            or not used_ids
            or claimed_ids != set(used_ids)
            or confidence < self.minimum_confidence
        ):
            return None

        used_evidence = [
            item for item in evidence if str(item.get("source_id")) in set(used_ids)
        ]
        if not used_evidence or any(
            self._evidence_score(item) < self.minimum_evidence_score
            for item in used_evidence
        ):
            return None

        # If per-question retrieval scores are available, verify that the
        # sources really cover the parts the model claims it answered.
        query_scores_exist = any(
            item.get("matched_query_scores") for item in used_evidence
        )
        if query_scores_exist:
            covered_questions = {
                str(query).strip()
                for item in used_evidence
                for query, score in dict(
                    item.get("matched_query_scores") or {}
                ).items()
                if str(query or "").strip()
                and self._safe_float(score) >= self.minimum_evidence_score
            }
            answered_parts = self._strings(composition.get("answered_parts"))
            claimed_answered_questions = {
                part for part in answered_parts if part in subquestions
            }
            if claimed_answered_questions and not claimed_answered_questions.issubset(
                covered_questions
            ):
                return None
            if not covered_questions.intersection(subquestions):
                return None

        sources = [
            {
                "title": item.get("title") or "منبع دانش",
                "category": item.get("category") or "عمومی",
                "type": item.get("source_type") or "manual",
                "version": item.get("version") or "",
            }
            for item in used_evidence
        ]
        categories = []
        for item in used_evidence:
            category = str(item.get("category") or "عمومی").strip()
            if category and category not in categories:
                categories.append(category)

        return {
            "answer": answer,
            "subquestions": subquestions,
            "answered_parts": self._strings(composition.get("answered_parts")),
            "unanswered_parts": self._strings(composition.get("unanswered_parts")),
            "sources": sources,
            "matched_questions": [
                str(item.get("title") or "").strip()
                for item in used_evidence
                if str(item.get("title") or "").strip()
            ],
            "category": "، ".join(categories) or "پایگاه دانش",
            "confidence": confidence,
        }

    @staticmethod
    def _safe_float(value: Any) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    @classmethod
    def _evidence_score(cls, item: Dict[str, Any]) -> float:
        query_scores = dict(item.get("matched_query_scores") or {})
        if query_scores:
            return max(cls._safe_float(score) for score in query_scores.values())
        return cls._safe_float(item.get("score"))

    def _keep_competitive_evidence(
        self,
        evidence: List[Dict[str, Any]],
        subquestions: List[str],
    ) -> List[Dict[str, Any]]:
        """Drop clearly weaker matches before they can pollute composition."""
        margin = float(os.getenv("KNOWLEDGE_RELATIVE_SCORE_MARGIN", "0.10"))
        top_by_question: Dict[str, float] = {}
        for question in subquestions:
            scores = [
                self._safe_float(
                    dict(item.get("matched_query_scores") or {}).get(question)
                )
                for item in evidence
                if question in dict(item.get("matched_query_scores") or {})
            ]
            if scores:
                top_by_question[question] = max(scores)

        if not top_by_question:
            return evidence

        competitive: List[Dict[str, Any]] = []
        for item in evidence:
            query_scores = dict(item.get("matched_query_scores") or {})
            if any(
                question in query_scores
                and self._safe_float(query_scores[question])
                >= top_score - margin
                for question, top_score in top_by_question.items()
            ):
                competitive.append(item)
        return competitive

    @staticmethod
    def _sanitize_public_text(value: Any) -> str:
        text = str(value or "")
        text = re.sub(
            r"\(\s*SOURCE_ID\s*:\s*[^)]*\)",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\bSOURCE_ID\s*:\s*(?:(?:faq|doc)\s*:\s*\d+\s*[,،;]?\s*)+",
            "",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r"\b(?:faq|doc)\s*:\s*\d+\b", "", text, flags=re.IGNORECASE)
        text = re.sub(r"[ \t]+([،,.؛;])", r"\1", text)
        text = re.sub(r"\(\s*\)", "", text)
        text = re.sub(r"[ \t]{2,}", " ", text)
        text = re.sub(r"\n[ \t]+", "\n", text)
        return text.strip()

    @staticmethod
    def _strings(values: Any):
        if not isinstance(values, list):
            return []
        return [str(item).strip() for item in values if str(item or "").strip()]
