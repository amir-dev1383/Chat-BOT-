import unittest
from unittest.mock import patch

import app as app_module


class AskFlowTests(unittest.TestCase):
    def setUp(self):
        self.client = app_module.app.test_client()
        app_module.app.config.update(TESTING=True)
        with self.client.session_transaction() as flask_session:
            flask_session["logged_in"] = True
            flask_session["user_id"] = 1
            flask_session["role"] = "admin"

        self.original_route_message = app_module.ai_engine.route_message
        self.original_clarify = app_module.ai_engine.clarify_previous_answer
        self.original_general_accounting = (
            app_module.ai_engine.generate_general_accounting_reply
        )
        self.original_support_clarification = (
            app_module.ai_engine.generate_support_clarifying_question
        )
        self.original_answer = app_module.knowledge_answer_service.answer
        self.original_find_matches = app_module.faq_vector_engine.find_matches
        self.original_access_context = app_module.get_chat_access_context
        self.original_credit_account = app_module.get_user_credit_account
        app_module.get_chat_access_context = lambda user_id: {
            "modules": [],
            "offline_ids": {1, 2},
            "online_ids": set(),
        }
        app_module.get_user_credit_account = lambda user_id: None
        app_module.faq_vector_engine.find_matches = lambda *args, **kwargs: []
        app_module.ai_engine.generate_support_clarifying_question = (
            lambda question, candidate_titles=None, clarification_round=1:
            "نام ماژول و مرحله‌ای که مشکل در آن رخ می‌دهد را بنویسید."
        )

    def tearDown(self):
        app_module.ai_engine.route_message = self.original_route_message
        app_module.ai_engine.clarify_previous_answer = self.original_clarify
        app_module.ai_engine.generate_general_accounting_reply = (
            self.original_general_accounting
        )
        app_module.ai_engine.generate_support_clarifying_question = (
            self.original_support_clarification
        )
        app_module.knowledge_answer_service.answer = self.original_answer
        app_module.faq_vector_engine.find_matches = self.original_find_matches
        app_module.get_chat_access_context = self.original_access_context
        app_module.get_user_credit_account = self.original_credit_account

    def test_two_step_clarification_preserves_original_answer(self):
        app_module.ai_engine.clarify_previous_answer = (
            lambda message, previous_question, previous_answer:
            "کدام قسمت پاسخ را متوجه نشدید؟"
        )
        first = self.client.post(
            "/ask",
            json={
                "question": "نفهمیدم",
                "previous_question": "چطور سند ثبت کنم؟",
                "previous_answer": "از منوی حسابداری وارد ثبت سند شوید.",
            },
        )
        first_data = first.get_json()
        self.assertTrue(first_data["preserve_context"])
        self.assertTrue(first_data["awaiting_clarification_detail"])

        app_module.ai_engine.clarify_previous_answer = (
            lambda message, previous_question, previous_answer:
            "برای ثبت سند، ابتدا وارد منوی حسابداری شوید."
        )
        second = self.client.post(
            "/ask",
            json={
                "question": "قسمت ثبت سند",
                "previous_question": "چطور سند ثبت کنم؟",
                "previous_answer": "از منوی حسابداری وارد ثبت سند شوید.",
                "awaiting_clarification_detail": True,
            },
        )
        second_data = second.get_json()
        self.assertTrue(second_data["preserve_context"])
        self.assertFalse(second_data["awaiting_clarification_detail"])
        self.assertIn("ثبت سند", second_data["answers"][0])

    def test_grounded_answer_returns_sources(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.99}
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: {
            "answer": "پاسخ ترکیبی تأییدشده",
            "matched_questions": ["ثبت سند", "کنترل موجودی"],
            "category": "حسابداری، انبار",
            "sources": [
                {"id": "faq:1", "title": "ثبت سند", "category": "حسابداری"},
                {"id": "doc:2", "title": "کنترل موجودی", "category": "انبار"},
            ],
            "answered_parts": ["ثبت سند", "کنترل موجودی"],
            "unanswered_parts": [],
        }
        response = self.client.post(
            "/ask",
            json={"question": "ثبت سند و کنترل موجودی را توضیح بده"},
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["answers"], ["پاسخ ترکیبی تأییدشده"])
        self.assertEqual(len(data["sources"]), 2)
        self.assertNotIn("id", data["sources"][0])
        self.assertEqual(data["unanswered_parts"], [])

    def test_json_response_hides_internal_source_ids(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.99}
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: {
            "answer": "راهنما (SOURCE_ID: faq:197)",
            "matched_questions": ["راهنما"],
            "category": "مدیریت سیستم",
            "sources": [{"id": "faq:197", "title": "راهنما"}],
            "answered_parts": [question],
            "unanswered_parts": [],
        }
        response = self.client.post("/ask", json={"question": "راهنما"})
        data = response.get_json()
        self.assertEqual(data["answers"], ["راهنما"])
        self.assertEqual(data["sources"], [{"title": "راهنما"}])

    def test_general_accounting_is_used_only_after_knowledge_has_no_answer(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {
                "type": "general_accounting",
                "confidence": 0.94,
            }
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None
        app_module.ai_engine.generate_general_accounting_reply = lambda question: {
            "answer": "حساب دریافتنی نشان‌دهنده طلب واحد تجاری از دیگران است.",
            "confidence": 0.91,
        }
        response = self.client.post(
            "/ask",
            json={"question": "حساب دریافتنی چیست؟"},
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertIn("پاسخ عمومی حسابداری", data["answers"][0])
        self.assertEqual(data["categories"], ["دانش عمومی حسابداری"])

    def test_denied_module_is_blocked_before_knowledge_search(self):
        app_module.get_chat_access_context = lambda user_id: {
            "modules": [
                {
                    "id": 2,
                    "name": "انبار",
                    "keywords_text": "انبار\nموجودی",
                }
            ],
            "offline_ids": set(),
            "online_ids": set(),
        }
        response = self.client.post(
            "/ask",
            json={"question": "موجودی انبار را چطور ببینم؟"},
        )
        data = response.get_json()
        self.assertEqual(response.status_code, 403)
        self.assertIn("ماژول انبار", data["answers"][0])

    def test_exhausted_online_credit_keeps_offline_search_then_shows_sales_message(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.99}
        )
        app_module.get_chat_access_context = lambda user_id: {
            "modules": [{"id": 1, "name": "حسابداری", "keywords_text": "حسابداری"}],
            "offline_ids": {1},
            "online_ids": {1},
        }
        app_module.get_user_credit_account = lambda user_id: {
            "balance": 0,
            "reserved_balance": 0,
            "online_enabled": 1,
        }
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None
        with patch.dict(
            "os.environ",
            {"AI_MODE": "auto", "AI_BILLING_READY": "1"},
        ):
            response = self.client.post(
                "/ask",
                json={"question": "یک سؤال حسابداری بدون پاسخ آفلاین"},
            )
        data = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertIn("اعتبار استفاده از هوش مصنوعی", data["answers"][0])
        self.assertIn("021-91303360", data["answers"][0])

    def test_missing_answer_asks_for_details_before_ticket(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.92}
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None

        response = self.client.post(
            "/ask",
            json={"question": "برنامه بالا نمیاد"},
        )
        data = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["categories"], ["نیازمند توضیح بیشتر"])
        self.assertEqual(data["support_clarification_round"], 1)
        self.assertEqual(data["support_clarification_context"], "برنامه بالا نمیاد")
        self.assertNotIn("حتماً باید", data["answers"][0])

    def test_clarification_detail_is_combined_with_original_question(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.92}
        )
        seen_questions = []

        def answer(question, **kwargs):
            seen_questions.append(question)
            return {
                "answer": "راه‌حل تأییدشده خطای ثبت سند",
                "matched_questions": ["خطای ثبت سند"],
                "category": "حسابداری",
                "sources": [],
                "answered_parts": [question],
                "unanswered_parts": [],
            }

        app_module.knowledge_answer_service.answer = answer
        response = self.client.post(
            "/ask",
            json={
                "question": "در ماژول حسابداری موقع ذخیره خطای ۱۰۱ می‌دهد",
                "support_clarification_round": 1,
                "support_clarification_context": "برنامه بالا نمیاد",
            },
        )
        data = response.get_json()

        self.assertIn("برنامه بالا نمیاد", seen_questions[0])
        self.assertIn("خطای ۱۰۱", seen_questions[0])
        self.assertEqual(data["answers"], ["راه‌حل تأییدشده خطای ثبت سند"])
        self.assertEqual(data["support_clarification_round"], 0)

    def test_ticket_is_offered_after_two_failed_clarifications(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.92}
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None
        with patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post(
                "/ask",
                json={
                    "question": "چیز بیشتری نمی‌دانم",
                    "support_clarification_round": 2,
                    "support_clarification_context": (
                        "برنامه بالا نمیاد\n"
                        "توضیح تکمیلی کاربر: در حسابداری"
                    ),
                },
            )
        data = response.get_json()

        self.assertEqual(data["categories"], ["راهنمای ثبت تیکت"])
        self.assertIn("حتماً باید", data["answers"][0])


if __name__ == "__main__":
    unittest.main()
