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
        strict_grounding: Optional[bool] = None,
    ):
        self.retriever = retriever
        self.ai = ai
        self.minimum_confidence = (
            float(minimum_confidence)
            if minimum_confidence is not None
            else float(os.getenv("KNOWLEDGE_ANSWER_MIN_CONFIDENCE", "0.78"))
        )
        self.minimum_evidence_score = (
            float(minimum_evidence_score)
            if minimum_evidence_score is not None
            else float(os.getenv("KNOWLEDGE_ANSWER_MIN_EVIDENCE_SCORE", "0.78"))
        )
        self.strict_grounding = (
            bool(strict_grounding)
            if strict_grounding is not None
            else os.getenv("STRICT_KNOWLEDGE_MODE", "1").strip().lower()
            in {"1", "true", "yes", "on"}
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
            raw_evidence = [exact_evidence]
        else:
            subquestions = self.ai.decompose_question(clean_question)
            if not subquestions:
                subquestions = [clean_question]
            raw_evidence = self.retriever.find_evidence(
                subquestions,
                allowed_module_ids=allowed_module_ids,
            )
        evidence = [
            item
            for item in raw_evidence
            if self._evidence_score(item) >= self.minimum_evidence_score
        ]
        if self.strict_grounding and not exact_evidence:
            evidence = [
                item
                for item in evidence
                if any(
                    self._is_reliable_evidence_for_question(item, question)
                    for question in subquestions
                )
            ]
            covered_questions = {
                question
                for question in subquestions
                if any(
                    self._is_reliable_evidence_for_question(item, question)
                    for item in evidence
                )
            }
            missing_questions = [
                question
                for question in subquestions
                if question not in covered_questions
            ]
            evidence.extend(
                self._recover_evidence_with_faq_judge(
                    missing_questions,
                    raw_evidence,
                )
            )
            evidence = list(
                {
                    str(item.get("source_id")): item
                    for item in evidence
                    if item.get("source_id")
                }.values()
            )
        evidence = self._keep_competitive_evidence(evidence, subquestions)
        if not evidence:
            return None

        best_evidence = max(
            evidence,
            key=lambda item: self._evidence_score(item),
        )
        is_direct_match = (
            len(subquestions) == 1
            and self._is_reliable_evidence_for_question(
                best_evidence,
                subquestions[0],
            )
            and not self._has_ambiguous_competitor(evidence, subquestions[0])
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
        elif self.strict_grounding:
            composition = self._compose_strict_grounded_answer(
                subquestions,
                evidence,
            )
        else:
            composition = self.ai.compose_grounded_answer(
                clean_question,
                subquestions,
                evidence,
            )
        answer = self._sanitize_knowledge_answer(composition.get("answer"))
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
        used_evidence = [
            item for item in evidence if str(item.get("source_id")) in set(used_ids)
        ]
        judged_evidence_is_valid = bool(
            self.strict_grounding
            and any(item.get("faq_judge_approved") for item in used_evidence)
            and all(
                any(
                    self._is_reliable_evidence_for_question(item, question)
                    for question in subquestions
                )
                for item in used_evidence
            )
        )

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
            or not used_evidence
            or (confidence < self.minimum_confidence and not judged_evidence_is_valid)
        ):
            return None

        if any(
            self._evidence_score(item) < self.minimum_evidence_score
            and not (
                self.strict_grounding
                and item.get("faq_judge_approved")
                and any(
                    self._is_reliable_evidence_for_question(item, question)
                    for question in subquestions
                )
            )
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
                and (
                    self._safe_float(score) >= self.minimum_evidence_score
                    or (
                        self.strict_grounding
                        and item.get("faq_judge_approved")
                        and self._is_reliable_evidence_for_question(item, str(query))
                    )
                )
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

    def _query_score(self, item: Dict[str, Any], question: str) -> float:
        query_scores = dict(item.get("matched_query_scores") or {})
        if query_scores:
            return self._safe_float(query_scores.get(question))
        return self._evidence_score(item)

    @staticmethod
    def _normalize_relevance_text(value: str) -> str:
        text = str(value or "").casefold().translate(
            str.maketrans({"ي": "ی", "ك": "ک", "ة": "ه"})
        )
        text = text.replace("مؤدیان", "مودیان")
        text = re.sub(r"[\u200c\u200e\u200f]", " ", text)
        return " ".join(re.findall(r"[\wآ-ی]+", text, flags=re.UNICODE))

    @classmethod
    def _action_intents(cls, value: str) -> set:
        text = cls._normalize_relevance_text(value)
        actions = set()
        sending = bool(re.search(r"\b(?:ارسال|فرستاد\w*)\b", text))
        failed = bool(
            re.search(r"\b(?:نرفته|نمیرود|نمی رود|نشده|نشد|نشود|نمی شود)\b", text)
        )
        if sending or re.search(r"\b(?:نرفته|نمیرود|نمی رود)\b", text):
            if failed:
                actions.add("send_failure")
            elif re.search(r"\bارسال\s+(?:انجام\s+)?شده\b", text):
                actions.add("send_status")
            else:
                actions.add("send")
        if re.search(r"\b(?:چاپ|پرینت)\b", text):
            actions.add("print")
        if re.search(r"\b(?:حذف|پاک)\b", text):
            actions.add("delete")
        if re.search(r"\b(?:ویرایش|اصلاح)\b", text):
            actions.add("edit")
        if re.search(r"\b(?:ثبت|ایجاد|ذخیره|بزن\w*|زدن)\b", text):
            if re.search(r"\bثبت\s+(?:انجام\s+)?(?:نمی شود|نشده|نشد|نشود)\b", text):
                actions.add("create_failure")
            elif re.search(r"\bثبت\s+شده\b", text):
                actions.add("create_status")
            else:
                actions.add("create")
        if re.search(r"\b(?:نمایش|مشاهده|دیدن|ببین\w*)\b", text):
            actions.add("view")
        return actions

    @classmethod
    def _topic_tokens(cls, value: str) -> set:
        ignored = {
            "آیا", "اگر", "از", "است", "انجام", "این", "آن", "با", "برای",
            "باید", "به", "بررسی", "برنامه", "بزنم", "بزنید", "چیست", "چیکار",
            "چطور", "چگونه", "چه", "در", "را", "راه", "حل", "سامانه", "سیستم",
            "شود", "شده", "کرد", "کردن", "کنم", "کنید", "کدام", "مدریک", "می",
            "موارد", "مواردی", "مورد", "مسیری", "مسیر", "میخوام", "میخواهم",
            "نمی", "نرم", "افزار", "یک", "هست", "ها", "ارسال",
            "فرستاده", "نرفته", "نمیرود", "نشده", "نشد", "نشود", "ثبت",
            "ایجاد", "ذخیره", "زدن", "چاپ", "پرینت", "حذف", "پاک",
            "ویرایش", "اصلاح", "نمایش", "مشاهده", "دیدن", "خواهم", "خوام",
        }
        tokens = set()
        for token in cls._normalize_relevance_text(value).split():
            if len(token) >= 7 and token.endswith("م"):
                token = token[:-1]
            if token not in ignored and not token.startswith(("بزن", "ببین")):
                tokens.add(token)
        return tokens

    @classmethod
    def _has_independent_topic_action_match(
        cls, question: str, title: str
    ) -> bool:
        if not title:
            return False
        if cls._normalize_relevance_text(question) == cls._normalize_relevance_text(title):
            return True
        question_actions = cls._action_intents(question)
        title_actions = cls._action_intents(title)
        if question_actions != title_actions:
            return False
        question_topics = cls._topic_tokens(question)
        title_topics = cls._topic_tokens(title)
        if not question_topics or not title_topics:
            return False
        common_topics = question_topics & title_topics
        return bool(common_topics) and (
            len(common_topics) / min(len(question_topics), len(title_topics)) >= 0.67
        )

    def _has_ambiguous_competitor(
        self, evidence: List[Dict[str, Any]], question: str
    ) -> bool:
        candidates = sorted(
            (
                item
                for item in evidence
                if self._is_reliable_evidence_for_question(item, question)
            ),
            key=lambda item: self._query_score(item, question),
            reverse=True,
        )
        return bool(
            len(candidates) > 1
            and str(candidates[0].get("source_id")) != str(candidates[1].get("source_id"))
            and self._query_score(candidates[0], question)
            - self._query_score(candidates[1], question) < 0.04
        )

    def _is_reliable_evidence_for_question(
        self,
        item: Dict[str, Any],
        question: str,
    ) -> bool:
        """Reject candidates that are only broadly similar to the question."""
        query_score = self._query_score(item, question)
        if not self._has_independent_topic_action_match(
            question, str(item.get("title") or "")
        ):
            return False
        if item.get("faq_judge_approved"):
            return (
                query_score >= float(os.getenv("FAQ_JUDGE_MIN_RETRIEVAL_SCORE", "0.50"))
                and self._safe_float(item.get("judge_confidence"))
                >= float(os.getenv("FAQ_JUDGE_MIN_CONFIDENCE", "0.85"))
                and self._safe_float(item.get("semantic_score")) >= 0.50
            )
        if query_score < self.minimum_evidence_score:
            return False

        phrase_score = self._safe_float(item.get("phrase_score"))
        fuzzy_score = self._safe_float(item.get("fuzzy_score"))
        semantic_score = self._safe_float(item.get("semantic_score"))
        metrics_available = any(
            key in item
            for key in ("phrase_score", "fuzzy_score", "semantic_score")
        )
        if not metrics_available:
            return query_score >= max(self.minimum_evidence_score, 0.86)
        if "semantic_score" in item and semantic_score < 0.50:
            return False
        if phrase_score >= 0.74 or fuzzy_score >= 0.72:
            return True
        if query_score >= 0.86 and phrase_score >= 0.55:
            return True
        return (
            query_score >= max(self.minimum_evidence_score, 0.82)
            and semantic_score >= 0.80
            and fuzzy_score >= 0.45
        )

    def _recover_evidence_with_faq_judge(
        self,
        questions: List[str],
        evidence: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        selector = getattr(self.ai, "select_best_faq", None)
        if not callable(selector):
            return []

        minimum_judge_confidence = float(
            os.getenv("FAQ_JUDGE_MIN_CONFIDENCE", "0.85")
        )
        minimum_retrieval_score = float(
            os.getenv("FAQ_JUDGE_MIN_RETRIEVAL_SCORE", "0.50")
        )
        recovered: List[Dict[str, Any]] = []
        for question in questions:
            candidates = sorted(
                (
                    item
                    for item in evidence
                    if self._query_score(item, question) >= minimum_retrieval_score
                    and self._safe_float(item.get("semantic_score")) >= 0.50
                    and self._has_independent_topic_action_match(
                        question, str(item.get("title") or "")
                    )
                ),
                key=lambda item: self._query_score(item, question),
                reverse=True,
            )[:5]
            if not candidates:
                continue
            try:
                decision = selector(question, candidates) or {}
            except Exception:
                continue
            selected_id = str(decision.get("selected_id") or "")
            confidence = self._safe_float(decision.get("confidence"))
            if not selected_id or confidence < minimum_judge_confidence:
                continue
            selected = next(
                (
                    item
                    for item in candidates
                    if str(item.get("source_id") or item.get("id")) == selected_id
                ),
                None,
            )
            if selected is None:
                continue
            approved = dict(selected)
            approved["faq_judge_approved"] = True
            approved["judge_confidence"] = confidence
            # Judge approval is a separate signal; never turn its self-reported
            # confidence into a retrieval or per-question similarity score.
            recovered.append(approved)
        return recovered

    def _compose_strict_grounded_answer(
        self,
        subquestions: List[str],
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Compose only from validated records, without model-generated text."""
        selected: List[Dict[str, Any]] = []
        selected_ids = set()
        answered_parts: List[str] = []
        unanswered_parts: List[str] = []

        for question in subquestions:
            candidates = sorted(
                (
                    item
                    for item in evidence
                    if self._is_reliable_evidence_for_question(item, question)
                ),
                key=lambda item: self._query_score(item, question),
                reverse=True,
            )
            if not candidates:
                unanswered_parts.append(question)
                continue

            if self._has_ambiguous_competitor(candidates, question):
                unanswered_parts.append(question)
                continue

            chosen = candidates[0]
            source_id = str(chosen.get("source_id") or "")
            if not source_id or not str(chosen.get("content") or "").strip():
                unanswered_parts.append(question)
                continue
            answered_parts.append(question)
            if source_id not in selected_ids:
                selected.append(chosen)
                selected_ids.add(source_id)

        if not selected or not answered_parts:
            return {
                "answer": "",
                "used_source_ids": [],
                "answered_parts": [],
                "unanswered_parts": subquestions,
                "confidence": 0.0,
            }

        if len(selected) == 1:
            answer = str(selected[0].get("content") or "").strip()
        else:
            answer = "\n\n".join(
                f"{index}. {str(item.get('title') or 'بخش').strip()}\n"
                f"{str(item.get('content') or '').strip()}"
                for index, item in enumerate(selected, start=1)
            )
        return {
            "answer": answer,
            "used_source_ids": [str(item.get("source_id")) for item in selected],
            "answered_parts": answered_parts,
            "unanswered_parts": unanswered_parts,
            "confidence": min(
                self._evidence_score(item)
                for item in selected
            ),
        }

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

    @classmethod
    def _sanitize_knowledge_answer(cls, value: Any) -> str:
        text = cls._sanitize_public_text(value)
        # A knowledge answer must not end by asking the customer a new
        # question. Clarifying questions are produced by the dedicated
        # clarification flow in app.py. This also protects the UI when a
        # stored FAQ answer accidentally contains its next question.
        while True:
            trailing_question = re.search(
                r"(?:^|(?<=[.!؛;\n]))[ \t]*[^.!؟?\n]+[؟?][ \t]*$",
                text,
            )
            if not trailing_question:
                break
            text = text[: trailing_question.start()].rstrip()
        return text.strip()

    @staticmethod
    def _strings(values: Any):
        if not isinstance(values, list):
            return []
        return [str(item).strip() for item in values if str(item or "").strip()]
