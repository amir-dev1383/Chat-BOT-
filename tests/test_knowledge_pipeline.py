import time
import unittest
from unittest.mock import patch

from ai_engine import AIEngine
from faq_vector_engine import FAQVectorEngine
from knowledge_service import KnowledgeAnswerService


class FakeEmbeddingAI:
    def rewrite_question(self, question):
        return {"rewritten_question": question}

    def create_embedding(self, text):
        return [1.0, 0.0] if "سند" in str(text) else [0.0, 1.0]

    def create_embeddings(self, texts):
        return [self.create_embedding(text) for text in texts]


class FakeComposerAI:
    def __init__(self, source_ids=None, confidence=0.91):
        self.source_ids = source_ids or ["faq:1", "doc:2"]
        self.confidence = confidence

    def decompose_question(self, question):
        return ["ثبت سند چگونه است؟", "موجودی انبار چگونه کنترل می‌شود؟"]

    def compose_grounded_answer(self, question, subquestions, evidence):
        return {
            "answer": "ثبت سند و کنترل موجودی طبق منابع تأییدشده انجام می‌شود.",
            "used_source_ids": self.source_ids,
            "answered_parts": subquestions,
            "unanswered_parts": [],
            "confidence": self.confidence,
        }


class FakeRetriever:
    def find_evidence(self, subquestions, allowed_module_ids=None):
        return [
            {
                "source_id": "faq:1",
                "title": "ثبت سند",
                "content": "مراحل ثبت سند",
                "category": "حسابداری",
                "source_type": "faq",
                "version": "",
                "score": 0.92,
            },
            {
                "source_id": "doc:2",
                "title": "کنترل موجودی",
                "content": "راهنمای کنترل موجودی",
                "category": "انبار",
                "source_type": "guide",
                "version": "2",
                "score": 0.89,
            },
        ]


class AIEngineTests(unittest.TestCase):
    def test_support_clarification_rejects_question_about_program_name(self):
        engine = AIEngine()
        with patch.dict(
            "os.environ",
            {"AI_MODE": "local", "OLLAMA_ENABLED": "1"},
        ):
            with patch.object(
                engine,
                "_complete",
                return_value="مدل دقیق برنامه‌ای که اجرا می‌کنید چیست؟",
            ):
                result = engine.generate_support_clarifying_question(
                    "برنامه بالا نمیاد"
                )
        self.assertIn("اصلاً اجرا نمی‌شود", result)
        self.assertNotIn("مدل دقیق", result)

    def test_second_support_clarification_does_not_repeat_white_screen_detail(self):
        engine = AIEngine()
        with patch.dict(
            "os.environ",
            {"AI_MODE": "local", "OLLAMA_ENABLED": "1"},
        ):
            with patch.object(
                engine,
                "_complete",
                return_value="صفحه سفید به چه معناست و چه اتفاقی می‌افتد؟",
            ):
                result = engine.generate_support_clarifying_question(
                    "برنامه بالا نمیاد؛ صفحه سفید نمایش داده می‌شود",
                    clarification_round=2,
                )
        self.assertIn("قبل از ورود", result)
        self.assertIn("نام صفحه یا ماژول", result)

    def test_local_provider_does_not_require_paid_access_or_api_key(self):
        engine = AIEngine()
        with patch.dict(
            "os.environ",
            {
                "AI_MODE": "local",
                "OLLAMA_ENABLED": "1",
                "OPENAI_API_KEY": "",
            },
        ):
            self.assertEqual(engine.active_provider, "ollama")
            self.assertTrue(engine.enabled)

    def test_auto_mode_uses_openai_only_for_authorized_paid_request(self):
        engine = AIEngine()
        with patch.dict(
            "os.environ",
            {
                "AI_MODE": "auto",
                "OLLAMA_ENABLED": "1",
                "OPENAI_API_KEY": "test-key",
            },
        ):
            self.assertEqual(engine.active_provider, "ollama")
            with engine.online_access(True):
                self.assertEqual(engine.active_provider, "openai")

    def test_router_accepts_general_accounting_without_product_guessing(self):
        engine = AIEngine()
        with patch.dict(
            "os.environ",
            {"AI_MODE": "local", "OLLAMA_ENABLED": "1"},
        ):
            with patch.object(
                engine,
                "_complete",
                return_value=(
                    '{"type":"general_accounting","confidence":0.93}'
                ),
            ):
                result = engine.route_message("ماهیت حساب دریافتنی چیست؟")
        self.assertEqual(result["type"], "general_accounting")
        self.assertEqual(result["confidence"], 0.93)

    def test_general_accounting_reply_can_refuse_medrik_specific_question(self):
        engine = AIEngine()
        with patch.dict(
            "os.environ",
            {"AI_MODE": "local", "OLLAMA_ENABLED": "1"},
        ):
            with patch.object(
                engine,
                "_complete",
                return_value='{"answer":"","confidence":0}',
            ):
                result = engine.generate_general_accounting_reply(
                    "این سند را در مدریک از کدام منو ثبت کنم؟"
                )
        self.assertEqual(result, {"answer": "", "confidence": 0.0})

    def test_json_parser_accepts_fenced_json(self):
        fence = chr(96) * 3
        result = AIEngine._parse_json_object(
            fence + 'json\n{"type":"product_question","confidence":0.9}\n' + fence
        )
        self.assertEqual(result["type"], "product_question")
        self.assertEqual(result["confidence"], 0.9)

    def test_offline_router_keeps_clarification_separate_from_support(self):
        result = AIEngine._route_message_offline(
            "این قسمت رو نفهمیدم",
            "پاسخ قبلی وجود دارد",
        )
        self.assertEqual(result["type"], "clarification_request")

    def test_grounded_answer_uses_strong_evidence_when_api_fails(self):
        engine = AIEngine()
        evidence = [
            {
                "source_id": "faq:1",
                "title": "ثبت سند",
                "content": "مراحل تأییدشده ثبت سند",
                "score": 0.94,
            }
        ]
        with patch.dict(
            "os.environ",
            {"OPENAI_API_KEY": "test-key", "AI_MODE": "online"},
        ):
            with engine.online_access(True):
                with patch.object(engine, "_complete", side_effect=RuntimeError("offline")):
                    result = engine.compose_grounded_answer(
                        "ثبت سند چگونه است؟",
                        ["ثبت سند چگونه است؟"],
                        evidence,
                    )
        self.assertEqual(result["used_source_ids"], ["faq:1"])
        self.assertIn("مراحل تأییدشده", result["answer"])

    def test_offline_decomposition_splits_actionable_questions(self):
        parts = AIEngine._decompose_offline(
            "چطور سند ثبت کنم و چگونه موجودی انبار را کنترل کنم؟"
        )
        self.assertEqual(
            parts,
            ["چطور سند ثبت کنم", "چگونه موجودی انبار را کنترل کنم"],
        )

    def test_offline_decomposition_keeps_single_topic_intact(self):
        parts = AIEngine._decompose_offline(
            "گزارش فروش و انبار را چگونه مشاهده کنم؟"
        )
        self.assertEqual(parts, ["گزارش فروش و انبار را چگونه مشاهده کنم"])

    def test_decomposition_never_lets_model_add_questions(self):
        engine = AIEngine()
        with patch.object(
            engine,
            "_complete",
            side_effect=AssertionError("model must not decompose questions"),
        ):
            parts = engine.decompose_question(
                "مهلت ارسال صورتحساب الکترونیکی چقدر است؟"
            )
        self.assertEqual(
            parts,
            ["مهلت ارسال صورتحساب الکترونیکی چقدر است"],
        )

    def test_offline_composition_marks_uncovered_part(self):
        engine = AIEngine()
        result = engine._compose_from_evidence(
            "سؤال ترکیبی",
            ["ثبت سند", "کنترل موجودی"],
            [
                {
                    "source_id": "faq:1",
                    "title": "ثبت سند",
                    "content": "مراحل ثبت سند",
                    "score": 0.95,
                    "matched_queries": ["ثبت سند"],
                }
            ],
        )
        self.assertEqual(result["answered_parts"], ["ثبت سند"])
        self.assertEqual(result["unanswered_parts"], ["کنترل موجودی"])

    def test_offline_composition_selects_best_source_for_each_part(self):
        engine = AIEngine()
        result = engine._compose_from_evidence(
            "سؤال ترکیبی",
            ["ثبت سند", "کنترل موجودی"],
            [
                {
                    "source_id": "faq:1",
                    "title": "ثبت سند",
                    "content": "مراحل ثبت سند",
                    "score": 0.82,
                    "matched_query_scores": {
                        "ثبت سند": 0.82,
                        "کنترل موجودی": 0.62,
                    },
                },
                {
                    "source_id": "faq:2",
                    "title": "کنترل موجودی",
                    "content": "مراحل کنترل موجودی",
                    "score": 0.75,
                    "matched_query_scores": {"کنترل موجودی": 0.75},
                },
            ],
        )
        self.assertEqual(result["used_source_ids"], ["faq:1", "faq:2"])
        self.assertEqual(result["answered_parts"], ["ثبت سند", "کنترل موجودی"])
        self.assertEqual(result["unanswered_parts"], [])


class RetrieverTests(unittest.TestCase):
    def setUp(self):
        self.retriever = FAQVectorEngine(engine=None, ai=FakeEmbeddingAI())
        self.retriever.minimum_score = 0.2
        self.retriever._cached_sources = [
            {
                "source_id": "faq:1",
                "record_id": 1,
                "source_type": "faq",
                "title": "ثبت سند حسابداری",
                "content": "مراحل ثبت سند",
                "category": "حسابداری",
                "keywords": "سند",
                "source_reference": "",
                "version": "",
                "updated_at": "",
                "module_id": 1,
                "_embedding": [1.0, 0.0],
            },
            {
                "source_id": "doc:2",
                "record_id": 2,
                "source_type": "guide",
                "title": "کنترل موجودی انبار",
                "content": "راهنمای موجودی",
                "category": "انبار",
                "keywords": "",
                "source_reference": "",
                "version": "2",
                "updated_at": "",
                "module_id": 2,
                "_embedding": [0.0, 1.0],
            },
        ]
        self.retriever._cached_at = time.monotonic()

    def test_retrieves_different_sources_for_composite_question(self):
        evidence = self.retriever.find_evidence(
            ["ثبت سند چگونه است؟", "موجودی انبار چگونه کنترل می‌شود؟"],
            per_query=2,
        )
        self.assertEqual(
            {item["source_id"] for item in evidence},
            {"faq:1", "doc:2"},
        )

    def test_evidence_is_deduplicated_by_source_id(self):
        evidence = self.retriever.find_evidence(
            ["ثبت سند", "ثبت سند حسابداری"],
            per_query=2,
        )
        ids = [item["source_id"] for item in evidence]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(
            set(evidence[0]["matched_queries"]),
            {"ثبت سند", "ثبت سند حسابداری"},
        )

    def test_retrieval_excludes_modules_not_granted_to_user(self):
        evidence = self.retriever.find_evidence(
            ["ثبت سند چگونه است؟", "موجودی انبار چگونه کنترل می‌شود؟"],
            per_query=2,
            allowed_module_ids=[1],
        )
        self.assertEqual(
            {item["source_id"] for item in evidence},
            {"faq:1"},
        )

    def test_exact_alias_outranks_semantic_distractor(self):
        self.retriever._cached_sources = [
            {
                "source_id": "faq:10",
                "record_id": 10,
                "source_type": "faq",
                "title": "سامانه معاملات فصلی چیست؟",
                "content": "تعریف سامانه معاملات فصلی",
                "category": "حسابداری",
                "keywords": "گزارش خرید و فروش فصلی چیست؟",
                "source_reference": "",
                "version": "",
                "updated_at": "",
                "module_id": 1,
                "_embedding": [1.0, 0.0],
            },
            {
                "source_id": "faq:11",
                "record_id": 11,
                "source_type": "faq",
                "title": "موعد عادی ارسال گزارش فصلی چیست؟",
                "content": "مهلت ارسال گزارش",
                "category": "حسابداری",
                "keywords": "",
                "source_reference": "",
                "version": "",
                "updated_at": "",
                "module_id": 1,
                "_embedding": [0.0, 1.0],
            },
        ]
        self.retriever._cached_at = time.monotonic()
        matches = self.retriever.find_matches(
            "گزارش خرید و فروش فصلی چیست؟",
            limit=2,
        )
        self.assertEqual(matches[0]["source_id"], "faq:10")
        self.assertEqual(matches[0]["phrase_score"], 1.0)

    def test_exact_match_does_not_load_embeddings_or_call_model(self):
        row = {
            "id": 20,
            "question": "مهلت ارسال صورتحساب چقدر است؟",
            "answer": "پاسخ دیتابیس",
            "category": "حسابداری",
            "keywords_text": "",
            "module_id": 1,
            "updated_at": "",
        }
        with patch.object(self.retriever, "load_faqs", return_value=[row]):
            with patch.object(
                self.retriever,
                "load_sources",
                side_effect=AssertionError("embeddings must not load"),
            ):
                match = self.retriever.find_exact_match(
                    "مهلت ارسال صورتحساب چقدر است؟",
                    allowed_module_ids=[1],
                )
        self.assertEqual(match["content"], "پاسخ دیتابیس")
        self.assertEqual(match["score"], 1.0)

    def test_colloquial_sanad_wording_uses_controlled_search_alias(self):
        class ColloquialEmbeddingAI:
            def create_embeddings(self, texts):
                return [
                    [1.0, 0.0]
                    if "ثبت سند حسابداری دستی" in str(text)
                    else [0.0, 1.0]
                    for text in texts
                ]

        retriever = FAQVectorEngine(engine=None, ai=ColloquialEmbeddingAI())
        retriever.minimum_score = 0.68
        retriever._cached_sources = [
            {
                "source_id": "faq:122",
                "record_id": 122,
                "source_type": "faq",
                "title": "سند حسابداری دستی از چه مسیری ثبت می‌شود؟",
                "content": "پاسخ تأییدشده ثبت سند",
                "category": "حسابداری",
                "keywords": "",
                "source_reference": "",
                "version": "",
                "updated_at": "",
                "module_id": 1,
                "_embedding": [1.0, 0.0],
            }
        ]
        retriever._cached_at = time.monotonic()

        matches = retriever.find_matches(
            "میخوام سند بزنم چیکار کنم",
            limit=1,
        )

        self.assertEqual(matches[0]["source_id"], "faq:122")
        self.assertEqual(
            matches[0]["search_variant"],
            "ثبت سند حسابداری دستی چگونه است؟",
        )

    def test_search_embedding_excludes_long_answer_text(self):
        searchable = FAQVectorEngine._source_search_text(
            {
                "title": "ثبت سند حسابداری",
                "keywords": "سند دستی",
                "category": "حسابداری",
                "content": "این پاسخ طولانی نباید وارد بردار جست‌وجو شود.",
            }
        )
        self.assertIn("ثبت سند حسابداری", searchable)
        self.assertNotIn("پاسخ طولانی", searchable)


class KnowledgeAnswerServiceTests(unittest.TestCase):
    def test_combines_multiple_approved_sources(self):
        service = KnowledgeAnswerService(
            FakeRetriever(),
            FakeComposerAI(),
            minimum_confidence=0.7,
        )
        result = service.answer("ثبت سند و کنترل موجودی را توضیح بده")
        self.assertIsNotNone(result)
        self.assertEqual(len(result["sources"]), 2)
        self.assertNotIn("id", result["sources"][0])
        self.assertEqual(result["category"], "حسابداری، انبار")

    def test_rejects_answer_that_claims_unknown_source(self):
        service = KnowledgeAnswerService(
            FakeRetriever(),
            FakeComposerAI(source_ids=["faq:1", "doc:999"]),
            minimum_confidence=0.7,
        )
        self.assertIsNone(service.answer("یک سؤال ترکیبی"))

    def test_rejects_low_confidence_answer(self):
        service = KnowledgeAnswerService(
            FakeRetriever(),
            FakeComposerAI(confidence=0.4),
            minimum_confidence=0.7,
        )
        self.assertIsNone(service.answer("یک سؤال ترکیبی"))

    def test_rejects_model_answer_based_on_weak_retrieval(self):
        class WeakRetriever(FakeRetriever):
            def find_evidence(self, subquestions, allowed_module_ids=None):
                evidence = super().find_evidence(subquestions, allowed_module_ids)
                for item in evidence:
                    item["score"] = 0.51
                return evidence

        service = KnowledgeAnswerService(
            WeakRetriever(),
            FakeComposerAI(confidence=0.99),
            minimum_confidence=0.7,
            minimum_evidence_score=0.68,
        )
        self.assertIsNone(service.answer("برنامه بالا نمیاد باید چیکار کنم"))

    def test_removes_internal_source_ids_from_public_answer(self):
        class LeakyComposer(FakeComposerAI):
            def compose_grounded_answer(self, question, subquestions, evidence):
                result = super().compose_grounded_answer(
                    question, subquestions, evidence
                )
                result["answer"] = (
                    "مراحل را انجام دهید. (SOURCE_ID: faq:1, doc:2)"
                )
                return result

        service = KnowledgeAnswerService(
            FakeRetriever(),
            LeakyComposer(),
            minimum_confidence=0.7,
        )
        result = service.answer("ثبت سند و کنترل موجودی را توضیح بده")
        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "مراحل را انجام دهید.")
        self.assertNotIn("faq:", result["answer"])
        self.assertNotIn("SOURCE_ID", result["answer"])

    def test_exact_faq_returns_database_answer_without_model_composition(self):
        class ExactRetriever:
            def find_evidence(self, subquestions, allowed_module_ids=None):
                return [
                    {
                        "source_id": "faq:1",
                        "title": "مهلت ارسال صورتحساب چقدر است؟",
                        "content": "پاسخ تأییدشده دیتابیس",
                        "category": "حسابداری",
                        "source_type": "faq",
                        "version": "",
                        "score": 0.97,
                        "phrase_score": 1.0,
                        "matched_query_scores": {subquestions[0]: 0.97},
                    }
                ]

        class NoComposeAI(FakeComposerAI):
            def decompose_question(self, question):
                return [question]

            def compose_grounded_answer(self, question, subquestions, evidence):
                raise AssertionError("exact FAQ must bypass model composition")

        service = KnowledgeAnswerService(
            ExactRetriever(),
            NoComposeAI(),
            minimum_confidence=0.68,
        )
        result = service.answer("مهلت ارسال صورتحساب چقدر است؟")
        self.assertEqual(result["answer"], "پاسخ تأییدشده دیتابیس")

    def test_strong_single_paraphrase_returns_approved_answer_directly(self):
        class ParaphraseRetriever:
            def find_evidence(self, subquestions, allowed_module_ids=None):
                question = subquestions[0]
                return [
                    {
                        "source_id": "faq:122",
                        "title": "سند حسابداری دستی از چه مسیری ثبت می‌شود؟",
                        "content": "پاسخ تأییدشده ثبت سند",
                        "category": "حسابداری",
                        "source_type": "faq",
                        "version": "",
                        "score": 0.88,
                        "phrase_score": 0.66,
                        "matched_query_scores": {question: 0.88},
                    },
                    {
                        "source_id": "faq:138",
                        "title": "سند اختتامیه شامل چه حساب‌هایی است؟",
                        "content": "پاسخ نامرتبط",
                        "category": "حسابداری",
                        "source_type": "faq",
                        "version": "",
                        "score": 0.72,
                        "phrase_score": 0.50,
                        "matched_query_scores": {question: 0.72},
                    },
                ]

        class NoComposeAI(FakeComposerAI):
            def decompose_question(self, question):
                return [question]

            def compose_grounded_answer(self, question, subquestions, evidence):
                raise AssertionError("strong single FAQ must bypass composition")

        service = KnowledgeAnswerService(
            ParaphraseRetriever(),
            NoComposeAI(),
            minimum_confidence=0.68,
            minimum_evidence_score=0.68,
        )
        result = service.answer("میخوام سند بزنم چیکار کنم")

        self.assertEqual(result["answer"], "پاسخ تأییدشده ثبت سند")
        self.assertEqual(result["matched_questions"], [
            "سند حسابداری دستی از چه مسیری ثبت می‌شود؟"
        ])


if __name__ == "__main__":
    unittest.main()
