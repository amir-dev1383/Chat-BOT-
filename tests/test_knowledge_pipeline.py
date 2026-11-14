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
                "matched_query_scores": {subquestions[0]: 0.92},
            },
            {
                "source_id": "doc:2",
                "title": "کنترل موجودی",
                "content": "راهنمای کنترل موجودی",
                "category": "انبار",
                "source_type": "guide",
                "version": "2",
                "score": 0.89,
                "matched_query_scores": {subquestions[-1]: 0.89},
            },
        ]


class AIEngineTests(unittest.TestCase):
    def test_modian_spelling_is_equivalent_for_relevance(self):
        self.assertEqual(
            KnowledgeAnswerService._normalize_relevance_text("سامانه مؤدیان"),
            KnowledgeAnswerService._normalize_relevance_text("سامانه مودیان"),
        )

    def test_short_how_followup_never_generates_new_steps(self):
        engine = AIEngine()
        with patch.object(
            engine,
            "_complete",
            side_effect=AssertionError("AI must not expand an ambiguous follow-up"),
        ):
            result = engine.clarify_previous_answer(
                "چطوری؟",
                "اگر صورتحساب ارسال نشود چه باید کرد؟",
                "ابتدا علت خطا را بررسی و اطلاعات را اصلاح کنید.",
            )

        self.assertIn("کدام بخش", result)
        self.assertNotIn("مراحل زیر", result)

    def test_offline_clarification_never_echoes_untrusted_previous_answer(self):
        engine = AIEngine()
        with patch.dict("os.environ", {"AI_MODE": "offline"}):
            result = engine.clarify_previous_answer(
                "مرحله ارسال",
                "یک سؤال قبلی",
                "سلام! پاسخ نامرتبط یا جعلی",
            )

        self.assertNotIn("پاسخ نامرتبط", result)

    def test_decomposition_keeps_context_dependent_solution_fragment_attached(self):
        engine = AIEngine()

        result = engine.decompose_question(
            "صورتحسابم به سامانه مودیان نرفته؛ راه‌حل چیست؟"
        )

        self.assertEqual(
            result,
            ["صورتحسابم به سامانه مودیان نرفته؛ راه‌حل چیست"],
        )

    def test_broad_medrik_question_never_invents_an_unrelated_module(self):
        engine = AIEngine()
        with patch.object(
            engine,
            "_complete",
            return_value="آیا در حال حاضر از ماژول انبار در مدریک استفاده می‌کنید؟",
        ):
            result = engine.generate_support_clarifying_question(
                "در رابطه با مدریک چیا میدونی",
                candidate_titles=["کنترل موجودی انبار چگونه انجام می‌شود؟"],
            )

        self.assertIn("کدام بخش یا قابلیت مدریک", result)
        self.assertNotIn("انبار", result)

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
                    "score": 0.90,
                    "matched_query_scores": {
                        "ثبت سند": 0.90,
                        "کنترل موجودی": 0.62,
                    },
                },
                {
                    "source_id": "faq:2",
                    "title": "کنترل موجودی",
                    "content": "مراحل کنترل موجودی",
                    "score": 0.85,
                    "matched_query_scores": {"کنترل موجودی": 0.85},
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

    def test_failed_send_alias_preserves_topic_and_normalizes_state(self):
        variants = FAQVectorEngine._search_variants(
            "صورتحسابم به سامانه مودیان نرفته؛ راه‌حل چیست؟"
        )

        self.assertIn(
            "صورتحسابم به سامانه مودیان ارسال انجام نمی شود چه مواردی باید بررسی شود",
            variants,
        )
        self.assertTrue(all("سامانه مودیان" in item for item in variants))

    def test_failed_send_alias_does_not_replace_the_customer_entity(self):
        variants = FAQVectorEngine._search_variants(
            "اگر پیام واتساپ ارسال نشده چه کار کنم؟"
        )

        self.assertTrue(all("واتساپ" in item for item in variants))
        self.assertTrue(all("سامانه مودیان" not in item for item in variants))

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
    def test_strict_mode_uses_faq_judge_only_to_approve_stored_answer(self):
        question = "صورتحسابم به سامانه مودیان نرفته؛ راه‌حل چیست؟"

        class BorderlineRetriever:
            def find_evidence(self, subquestions, allowed_module_ids=None):
                return [
                    {
                        "source_id": "faq:55",
                        "title": "ارسال به سامانه مودیان انجام نمی‌شود، چه مواردی باید بررسی شود؟",
                        "content": "پاسخ تأییدشده پایگاه دانش",
                        "category": "سامانه مودیان",
                        "source_type": "faq",
                        "version": "",
                        "score": 0.57,
                        "semantic_score": 0.58,
                        "fuzzy_score": 0.53,
                        "phrase_score": 0.53,
                        "matched_query_scores": {question: 0.57},
                    }
                ]

        class JudgeOnlyAI:
            def decompose_question(self, value):
                return [value]

            def select_best_faq(self, value, candidates):
                return {"selected_id": "faq:55", "confidence": 0.95}

            def compose_grounded_answer(self, *args, **kwargs):
                raise AssertionError("strict mode must not let AI write the answer")

        service = KnowledgeAnswerService(
            BorderlineRetriever(),
            JudgeOnlyAI(),
            minimum_confidence=0.78,
            minimum_evidence_score=0.78,
            strict_grounding=True,
        )

        result = service.answer(question)

        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "پاسخ تأییدشده پایگاه دانش")
        self.assertEqual(result["confidence"], 0.57)
        self.assertEqual(result["matched_questions"], [
            "ارسال به سامانه مودیان انجام نمی‌شود، چه مواردی باید بررسی شود؟"
        ])

    def test_faq_judge_preserves_retrieval_scores(self):
        question = "صورتحسابم به سامانه مودیان نرفته؛ راه‌حل چیست؟"
        candidate = {
            "source_id": "faq:55",
            "title": "ارسال به سامانه مودیان انجام نمی‌شود، چه مواردی باید بررسی شود؟",
            "content": "پاسخ تأییدشده",
            "score": 0.57,
            "semantic_score": 0.58,
            "matched_query_scores": {question: 0.57},
        }

        class ConfidentJudge:
            def select_best_faq(self, value, candidates):
                return {"selected_id": "faq:55", "confidence": 0.99}

        service = KnowledgeAnswerService(
            retriever=None,
            ai=ConfidentJudge(),
            strict_grounding=True,
        )
        approved = service._recover_evidence_with_faq_judge(
            [question], [candidate]
        )

        self.assertEqual(len(approved), 1)
        self.assertEqual(approved[0]["score"], 0.57)
        self.assertEqual(approved[0]["matched_query_scores"], {question: 0.57})
        self.assertEqual(approved[0]["judge_confidence"], 0.99)

    def test_faq_judge_cannot_approve_wrong_action_or_subject(self):
        question = "چطور گزارش فروش را چاپ کنم؟"

        class OneCandidateRetriever:
            def __init__(self, title):
                self.title = title

            def find_evidence(self, subquestions, allowed_module_ids=None):
                return [{
                    "source_id": "faq:90",
                    "title": self.title,
                    "content": "پاسخ نامرتبط",
                    "category": "فروش",
                    "source_type": "faq",
                    "score": 0.61,
                    "semantic_score": 0.64,
                    "fuzzy_score": 0.58,
                    "phrase_score": 0.57,
                    "matched_query_scores": {question: 0.61},
                }]

        class ConfidentJudge:
            def decompose_question(self, value):
                return [value]

            def select_best_faq(self, value, candidates):
                return {"selected_id": "faq:90", "confidence": 0.99}

        for title in (
            "چطور گزارش فروش را حذف کنم؟",
            "چطور گزارش خرید را چاپ کنم؟",
        ):
            with self.subTest(title=title):
                service = KnowledgeAnswerService(
                    OneCandidateRetriever(title),
                    ConfidentJudge(),
                    minimum_confidence=0.78,
                    minimum_evidence_score=0.78,
                    strict_grounding=True,
                )
                self.assertIsNone(service.answer(question))

    def test_faq_judge_distinguishes_registration_status_from_how_to(self):
        question = "چطور بفهمم صورتحساب در سامانه مودیان ثبت شده؟"

        class StatusRetriever:
            def find_evidence(self, subquestions, allowed_module_ids=None):
                return [{
                    "source_id": "faq:91",
                    "title": "صورتحساب را در سامانه مودیان چطور ثبت کنم؟",
                    "content": "مراحل ثبت صورتحساب",
                    "category": "سامانه مودیان",
                    "source_type": "faq",
                    "score": 0.61,
                    "semantic_score": 0.64,
                    "matched_query_scores": {question: 0.61},
                }]

        class ConfidentJudge:
            def decompose_question(self, value):
                return [value]

            def select_best_faq(self, value, candidates):
                return {"selected_id": "faq:91", "confidence": 0.99}

        service = KnowledgeAnswerService(
            StatusRetriever(),
            ConfidentJudge(),
            strict_grounding=True,
        )
        self.assertIsNone(service.answer(question))

    def test_direct_match_abstains_when_two_faqs_have_near_equal_scores(self):
        question = "چطور گزارش فروش را چاپ کنم؟"

        class CloseMatchesRetriever:
            def __init__(self, scores):
                self.scores = scores

            def find_evidence(self, subquestions, allowed_module_ids=None):
                return [
                    {
                        "source_id": f"faq:{index}",
                        "title": title,
                        "content": f"پاسخ متفاوت {index}",
                        "category": "فروش",
                        "source_type": "faq",
                        "score": score,
                        "semantic_score": 0.92,
                        "fuzzy_score": 0.86,
                        "phrase_score": 0.92,
                        "matched_query_scores": {question: score},
                    }
                    for index, (title, score) in enumerate(zip(
                        (
                            "گزارش فروش را از کجا چاپ کنم؟",
                            "گزارش فروش را در کدام صفحه چاپ کنم؟",
                        ),
                        self.scores,
                    ), start=1)
                ]

        class NoComposeAI:
            def decompose_question(self, value):
                return [value]

            def compose_grounded_answer(self, *args, **kwargs):
                raise AssertionError("strict mode must not compose with AI")

        for scores in ((0.88, 0.86), (0.95, 0.93)):
            with self.subTest(scores=scores):
                service = KnowledgeAnswerService(
                    CloseMatchesRetriever(scores),
                    NoComposeAI(),
                    strict_grounding=True,
                )
                self.assertIsNone(service.answer(question))

    def test_strict_mode_composes_only_stored_answers_without_ai(self):
        class NoGenerateAI(FakeComposerAI):
            def compose_grounded_answer(self, question, subquestions, evidence):
                raise AssertionError("strict mode must not generate answer text")

        service = KnowledgeAnswerService(
            FakeRetriever(),
            NoGenerateAI(),
            minimum_confidence=0.78,
            minimum_evidence_score=0.78,
            strict_grounding=True,
        )
        result = service.answer("ثبت سند و کنترل موجودی را توضیح بده")

        self.assertIsNotNone(result)
        self.assertEqual(len(result["sources"]), 2)
        self.assertIn("مراحل ثبت سند", result["answer"])
        self.assertIn("راهنمای کنترل موجودی", result["answer"])

    def test_strict_mode_rejects_broadly_similar_but_unrelated_faq(self):
        question = "چطور گزارش فروش را چاپ کنم؟"

        class UnrelatedRetriever:
            def find_evidence(self, subquestions, allowed_module_ids=None):
                return [
                    {
                        "source_id": "faq:90",
                        "title": "چطور سند فروش را حذف کنم؟",
                        "content": "پاسخ نامرتبط حذف سند",
                        "category": "فروش",
                        "source_type": "faq",
                        "version": "",
                        "score": 0.79,
                        "semantic_score": 0.82,
                        "fuzzy_score": 0.38,
                        "phrase_score": 0.41,
                        "matched_query_scores": {question: 0.79},
                    }
                ]

        service = KnowledgeAnswerService(
            UnrelatedRetriever(),
            FakeComposerAI(),
            minimum_confidence=0.78,
            minimum_evidence_score=0.78,
            strict_grounding=True,
        )

        self.assertIsNone(service.answer(question))

    def test_combines_multiple_approved_sources(self):
        service = KnowledgeAnswerService(
            FakeRetriever(),
            FakeComposerAI(),
            minimum_confidence=0.7,
            strict_grounding=False,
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
            strict_grounding=False,
        )
        self.assertIsNone(service.answer("یک سؤال ترکیبی"))

    def test_rejects_low_confidence_answer(self):
        service = KnowledgeAnswerService(
            FakeRetriever(),
            FakeComposerAI(confidence=0.4),
            minimum_confidence=0.7,
            strict_grounding=False,
        )
        self.assertIsNone(service.answer("یک سؤال ترکیبی"))

    def test_rejects_model_answer_based_on_weak_retrieval(self):
        class WeakRetriever(FakeRetriever):
            def find_evidence(self, subquestions, allowed_module_ids=None):
                evidence = super().find_evidence(subquestions, allowed_module_ids)
                for item in evidence:
                    item["score"] = 0.51
                    item["matched_query_scores"] = {
                        query: 0.51
                        for query in item.get("matched_query_scores") or {}
                    }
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
            strict_grounding=False,
        )
        result = service.answer("ثبت سند و کنترل موجودی را توضیح بده")
        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "مراحل را انجام دهید.")
        self.assertNotIn("faq:", result["answer"])
        self.assertNotIn("SOURCE_ID", result["answer"])

    def test_removes_unsolicited_question_from_end_of_answer(self):
        class QuestionAppendingComposer(FakeComposerAI):
            def compose_grounded_answer(self, question, subquestions, evidence):
                result = super().compose_grounded_answer(
                    question, subquestions, evidence
                )
                result["answer"] = (
                    "بله، مدریک سامانه مودیان دارد. "
                    "سامانه مودیان در سیستم مدریک چگونه عمل می‌کند؟"
                )
                return result

        service = KnowledgeAnswerService(
            FakeRetriever(),
            QuestionAppendingComposer(),
            minimum_confidence=0.7,
            strict_grounding=False,
        )
        result = service.answer("آیا مدریک سامانه مودیان دارد؟")

        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "بله، مدریک سامانه مودیان دارد.")

    def test_removes_trailing_question_from_direct_faq_answer(self):
        class ExactRetriever:
            def find_exact_match(self, question, allowed_module_ids=None):
                return {
                    "source_id": "faq:77",
                    "title": question,
                    "content": (
                        "بله، مدریک سامانه مودیان دارد.\n\n"
                        "این سامانه چگونه عمل می‌کند؟"
                    ),
                    "category": "حسابداری",
                    "source_type": "faq",
                    "version": "",
                    "score": 1.0,
                    "phrase_score": 1.0,
                    "matched_query_scores": {question: 1.0},
                }

        service = KnowledgeAnswerService(
            ExactRetriever(),
            FakeComposerAI(),
            minimum_confidence=0.7,
        )
        result = service.answer("آیا مدریک سامانه مودیان دارد؟")

        self.assertIsNotNone(result)
        self.assertEqual(result["answer"], "بله، مدریک سامانه مودیان دارد.")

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
