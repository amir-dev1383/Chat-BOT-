import os
import unittest
from unittest.mock import patch

os.environ.setdefault("APP_SECRET_KEY", "unit-test-secret-key-not-for-production-123456")
import app as app_module


class AskFlowTests(unittest.TestCase):
    def test_product_capability_wording_is_not_a_ticket_request(self):
        question = "مدریک کدام صورتحساب‌ها را پشتیبانی می‌کند؟"
        self.assertEqual(app_module.detect_message_intent(question), "faq")

    def test_full_what_does_it_mean_question_is_not_a_clarification(self):
        self.assertFalse(app_module.is_clarification_request("سند انبار یعنی چی؟"))

    def setUp(self):
        self.free_online_env_patch = patch.dict(
            "os.environ", {"FREE_ONLINE_AI_ENABLED": "0"}
        )
        self.free_online_env_patch.start()
        self.client = app_module.app.test_client()
        app_module.app.config.update(TESTING=True)
        self.test_user = {
            "id": 1,
            "username": "admin",
            "role": "admin",
            "is_active": 1,
            "password_hash": "test-hash",
        }
        self.user_lookup_patch = patch.object(
            app_module, "get_user_by_id", return_value=self.test_user
        )
        self.user_lookup_patch.start()
        self.client.environ_base["HTTP_X_CSRF_TOKEN"] = "test-csrf-token"
        with self.client.session_transaction() as flask_session:
            flask_session["logged_in"] = True
            flask_session["user_id"] = 1
            flask_session["role"] = "admin"
            flask_session["auth_fingerprint"] = app_module.user_auth_fingerprint(self.test_user)
            flask_session["csrf_token"] = "test-csrf-token"

        self.original_route_message = app_module.ai_engine.route_message
        self.original_clarify = app_module.ai_engine.clarify_previous_answer
        self.original_general_accounting = (
            app_module.ai_engine.generate_general_accounting_reply
        )
        self.original_support_clarification = (
            app_module.ai_engine.generate_support_clarifying_question
        )
        self.original_answer = app_module.knowledge_answer_service.answer
        self.original_find_exact_match = app_module.faq_vector_engine.find_exact_match
        self.original_find_matches = app_module.faq_vector_engine.find_matches
        self.original_access_context = app_module.get_chat_access_context
        self.original_credit_account = app_module.get_user_credit_account
        app_module.get_chat_access_context = lambda user_id: {
            "modules": [{"id": 1, "code": "accounting", "name": "حسابداری", "keywords_text": "حسابداری"}],
            "offline_ids": {1, 2},
            "online_ids": set(),
        }
        app_module.get_user_credit_account = lambda user_id: None
        app_module.faq_vector_engine.find_exact_match = lambda *args, **kwargs: None
        app_module.faq_vector_engine.find_matches = lambda *args, **kwargs: []
        app_module.ai_engine.generate_support_clarifying_question = (
            lambda question, candidate_titles=None, clarification_round=1:
            "نام ماژول و مرحله‌ای که مشکل در آن رخ می‌دهد را بنویسید."
        )

    def tearDown(self):
        self.free_online_env_patch.stop()
        self.user_lookup_patch.stop()
        app_module.ai_engine.route_message = self.original_route_message
        app_module.ai_engine.clarify_previous_answer = self.original_clarify
        app_module.ai_engine.generate_general_accounting_reply = (
            self.original_general_accounting
        )
        app_module.ai_engine.generate_support_clarifying_question = (
            self.original_support_clarification
        )
        app_module.knowledge_answer_service.answer = self.original_answer
        app_module.faq_vector_engine.find_exact_match = self.original_find_exact_match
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

    def test_short_how_followup_asks_for_the_specific_part_first(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: self.fail(
            "A short clarification must be handled before routing"
        )
        app_module.ai_engine.clarify_previous_answer = (
            lambda message, previous_question, previous_answer: (
                "دقیقاً کدام بخش از پاسخ قبلی را می‌خواهید مرحله‌به‌مرحله "
                "توضیح بدهم؟ نام همان مرحله یا عبارت را بنویسید."
            )
        )

        response = self.client.post(
            "/ask",
            json={
                "question": "چطوری؟",
                "previous_question": "اگر صورتحساب ارسال نشود چه باید کرد؟",
                "previous_answer": "ابتدا علت خطا را بررسی و اطلاعات را اصلاح کنید.",
            },
        )
        data = response.get_json()

        self.assertEqual(data["categories"], ["توضیح ساده‌تر"])
        self.assertTrue(data["awaiting_clarification_detail"])
        self.assertIn("کدام بخش", data["answers"][0])
        self.assertNotIn("مراحل زیر", data["answers"][0])

    def test_how_after_greeting_does_not_clarify_the_greeting(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.55
        }
        app_module.ai_engine.clarify_previous_answer = lambda **kwargs: self.fail(
            "A greeting must not become a technical answer to clarify"
        )

        response = self.client.post(
            "/ask",
            json={
                "question": "چطوری؟",
                "previous_question": "سلام",
                "previous_answer": app_module.GREETING_ANSWER,
            },
        )
        data = response.get_json()

        self.assertEqual(data["answers"], [app_module.GREETING_ANSWER])
        self.assertFalse(data["awaiting_clarification_detail"])

    def test_new_modian_question_escapes_old_answer_clarification(self):
        question = "در رابطه با مودیان باید چیکار کنیم"
        seen_questions = []
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.92
        }
        app_module.ai_engine.clarify_previous_answer = lambda **kwargs: self.fail(
            "An independent question must reach knowledge search"
        )

        def answer(asked, **kwargs):
            seen_questions.append(asked)
            return {
                "answer": "پاسخ تأییدشده درباره سامانه مؤدیان",
                "matched_questions": [question],
                "category": "سامانه مؤدیان",
                "sources": [],
                "answered_parts": [question],
                "unanswered_parts": [],
            }

        app_module.knowledge_answer_service.answer = answer
        response = self.client.post(
            "/ask",
            json={
                "question": question,
                "previous_question": "چطور سند ثبت کنم؟",
                "previous_answer": "از بخش حسابداری وارد ثبت سند شوید.",
                "awaiting_clarification_detail": True,
            },
        )
        data = response.get_json()

        self.assertEqual(seen_questions, [question])
        self.assertEqual(data["answers"], ["پاسخ تأییدشده درباره سامانه مؤدیان"])
        self.assertFalse(data["awaiting_clarification_detail"])

    def test_new_modian_question_without_faq_asks_for_the_task(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.92
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        faq_titles = [
            "سامانه مؤدیان چیست و چه کاری انجام می‌دهد؟",
            "برای راه اندازی سامانه مؤدیان مدریک چه اطلاعاتی لازم است؟",
            "ارسال به سامانه مؤدیان انجام نمی‌شود، چه مواردی باید بررسی شود؟",
        ]
        with patch.object(
            app_module.faq_vector_engine,
            "load_faqs",
            return_value=[
                {"question": title, "answer": "پاسخ", "module_id": 1}
                for title in faq_titles
            ],
        ), patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post(
                "/ask",
                json={
                    "question": "در رابطه با مودیان باید چیکار کنیم",
                    "previous_question": "چطوری",
                    "previous_answer": app_module.GREETING_ANSWER,
                    "awaiting_clarification_detail": True,
                },
            )

        data = response.get_json()
        self.assertEqual(data["categories"], ["نیازمند توضیح بیشتر"])
        self.assertIn("سامانه مؤدیان", data["answers"][0])
        self.assertIn("چه کاری", data["answers"][0])
        self.assertEqual(data["support_clarification_round"], 1)
        self.assertEqual(data["suggestions"], faq_titles)
        self.assertNotIn("خوشحالم می بینمت", app_module.normalize_text(data["answers"][0]))
        self.assertFalse(data["awaiting_clarification_detail"])

    def test_modian_task_detail_searches_faq_with_the_topic(self):
        seen_questions = []
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.92
        }

        def answer(asked, **kwargs):
            seen_questions.append(asked)
            if asked != "سامانه مؤدیان ارسال صورتحساب":
                return None
            return {
                "answer": "پاسخ تأییدشده ارسال صورتحساب",
                "matched_questions": ["ارسال صورتحساب چگونه انجام می‌شود؟"],
                "category": "سامانه مؤدیان",
                "sources": [],
                "answered_parts": [asked],
                "unanswered_parts": [],
            }

        app_module.knowledge_answer_service.answer = answer
        with patch.object(app_module.faq_vector_engine, "load_faqs", return_value=[]):
            response = self.client.post(
                "/ask",
                json={
                    "question": "ارسال صورتحساب",
                    "support_clarification_round": 1,
                    "support_clarification_context": "سامانه مؤدیان",
                },
            )

        self.assertEqual(
            seen_questions,
            ["ارسال صورتحساب", "سامانه مؤدیان ارسال صورتحساب"],
        )
        self.assertEqual(
            response.get_json()["answers"], ["پاسخ تأییدشده ارسال صورتحساب"]
        )

    def test_short_modian_detail_can_answer_one_permitted_faq(self):
        faq = {
            "question": "برای راه اندازی سامانه مؤدیان مدریک چه اطلاعاتی لازم است؟",
            "answer": "پاسخ تأییدشده راه اندازی",
            "category": "سامانه مؤدیان",
            "module_id": 1,
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: self.fail(
            "A unique title match should answer before semantic retrieval"
        )
        with patch.object(
            app_module.faq_vector_engine, "load_faqs", return_value=[faq]
        ):
            response = self.client.post(
                "/ask",
                json={
                    "question": "راه اندازی مدریک",
                    "support_clarification_round": 1,
                    "support_clarification_context": "سامانه مؤدیان",
                },
            )

        data = response.get_json()
        self.assertEqual(data["answers"], ["پاسخ تأییدشده راه اندازی"])
        self.assertEqual(data["matched_questions"], [faq["question"]])

    def test_short_detail_does_not_use_a_module_without_access(self):
        restricted_faq = {
            "question": "برای راه اندازی سامانه مؤدیان مدریک چه اطلاعاتی لازم است؟",
            "answer": "پاسخ ماژول غیرمجاز",
            "category": "سامانه مؤدیان",
            "module_id": 2,
        }
        with patch.object(
            app_module.faq_vector_engine,
            "load_faqs",
            return_value=[restricted_faq],
        ):
            candidates = app_module.faq_candidates_for_topic_detail(
                "سامانه مؤدیان", "راه اندازی مدریک", {1}
            )
        self.assertEqual(candidates, [])

    def test_broad_modian_workflow_needs_task_but_specific_failure_does_not(self):
        self.assertEqual(
            app_module.broad_workflow_topic("در رابطه با مؤدیان باید چیکار کنیم؟"),
            "سامانه مؤدیان",
        )
        self.assertEqual(
            app_module.broad_workflow_topic("صورتحساب به مؤدیان ارسال نشد، چیکار کنم؟"),
            "",
        )
        self.assertEqual(
            app_module.broad_workflow_topic("سامانه مودیان خطای 0103 میده چیکار کنم؟"),
            "",
        )
        self.assertEqual(
            app_module.broad_workflow_topic("سامانه مودیان پیام خطا میده چیکار کنم؟"),
            "",
        )

    def test_broad_workflow_asks_before_spending_agent_quota(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve"
        ) as reserve, patch.object(app_module, "run_support_agent") as agent, patch.object(
            app_module.faq_vector_engine, "load_faqs", return_value=[]
        ):
            response = self.client.post(
                "/ask", json={"question": "در رابطه با مؤدیان باید چیکار کنیم؟"}
            )
        self.assertEqual(response.get_json()["categories"], ["نیازمند توضیح بیشتر"])
        self.assertEqual(response.get_json()["support_clarification_round"], 1)
        reserve.assert_not_called()
        agent.assert_not_called()

    def test_independent_how_question_is_not_previous_answer_clarification(self):
        question = "چطور سند حسابداری ثبت کنم؟"
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.92
        }
        app_module.ai_engine.clarify_previous_answer = lambda **kwargs: self.fail(
            "A standalone how-question must reach knowledge search"
        )
        app_module.knowledge_answer_service.answer = lambda asked, **kwargs: {
            "answer": "پاسخ تأییدشده ثبت سند",
            "matched_questions": [question],
            "category": "حسابداری",
            "sources": [],
            "answered_parts": [asked],
            "unanswered_parts": [],
        }

        response = self.client.post(
            "/ask",
            json={
                "question": question,
                "previous_question": "تفاوت دارایی و بدهی چیست؟",
                "previous_answer": "دارایی منابع و بدهی تعهدات است.",
            },
        )

        self.assertEqual(response.get_json()["answers"], ["پاسخ تأییدشده ثبت سند"])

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
        with patch.dict("os.environ", {"STRICT_KNOWLEDGE_MODE": "1"}):
            response = self.client.post(
                "/ask",
                json={"question": "حساب دریافتنی چیست؟"},
            )
        data = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertIn("پاسخ عمومی حسابداری", data["answers"][0])
        self.assertEqual(data["categories"], ["دانش عمومی حسابداری"])

    def test_product_question_cannot_use_general_accounting_reply(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "general_accounting", "confidence": 0.99
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        app_module.ai_engine.generate_general_accounting_reply = lambda question: self.fail(
            "A Medrik procedure must not use ungrounded general accounting"
        )
        with patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post(
                "/ask", json={"question": "در مدریک حساب دریافتنی از کدام منو ثبت می‌شود؟"}
            )
        self.assertEqual(response.get_json()["categories"], ["راهنمای ثبت تیکت"])

    def test_free_agent_answer_is_reserved_and_settled_before_display(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        result = {
            "status": "answered",
            "kind": "grounded",
            "answer": "راه‌حل تأییدشده گزارش فروش",
            "source_ids": ["faq:42"],
            "actual_micro_usd": 125,
            "input_tokens": 750,
            "output_tokens": 100,
            "usage_missing": False,
        }
        events = []
        def settle(*args):
            events.append("settled")
            return {"settled": True}
        def generate(*args, **kwargs):
            events.append("generated")
            return result
        with patch.dict("os.environ", {"AI_MODE": "offline", "FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True, "reason": "reserved"}
        ) as reserve, patch.object(
            app_module.free_online_quota, "settle", side_effect=settle
        ) as settle, patch.object(
            app_module, "run_support_agent", side_effect=generate
        ) as agent, patch.object(
            app_module.faq_vector_engine, "load_faqs",
            return_value=[{"id": 42, "module_id": 1}],
        ), patch.object(
            app_module.faq_vector_engine, "_load_documents", return_value=[]
        ), patch.object(
            app_module.app.logger, "info"
        ) as log_info:
            response = self.client.post("/ask", json={"question": "در حسابداری چطور گزارش فروش بگیرم؟"})
        self.assertEqual(response.get_json()["categories"], ["پاسخ هوشمند مدریک"])
        self.assertEqual(response.get_json()["answers"], [result["answer"]])
        self.assertEqual(events, ["generated", "settled"])
        reserve.assert_called_once()
        self.assertEqual(reserve.call_args.kwargs["reservation_micro_usd"], app_module.RESERVATION_MICRO_USD)
        agent.assert_called_once()
        self.assertEqual(agent.call_args.kwargs["allowed_module_ids"], [1, 2])
        settle.assert_called_once_with(reserve.call_args.kwargs["request_id"], 125, 750, 100)
        self.assertIn(reserve.call_args.kwargs["request_id"], log_info.call_args.args)
        self.assertIn("answered", log_info.call_args.args)
        self.assertIn(["faq:42"], log_info.call_args.args)
        self.assertEqual(log_info.call_args.args[-3:], (750, 100, 125))
        self.assertNotIn("test-key", repr(log_info.call_args))

    def test_free_online_quota_blocks_provider_call(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "general_accounting", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        with patch.dict("os.environ", {"AI_MODE": "offline", "FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": False, "reason": "monthly_budget_exhausted"}
        ), patch.object(app_module, "run_support_agent") as generate, patch.object(
            app_module.app.logger, "info"
        ) as log_info:
            response = self.client.post("/ask", json={"question": "ماهیت حساب دریافتنی چیست؟"})
        self.assertEqual(response.get_json()["categories"], ["سهمیه هوش مصنوعی"])
        generate.assert_not_called()
        self.assertIn("quota_exhausted", log_info.call_args.args)
        self.assertRegex(log_info.call_args.args[1], r"^[0-9a-f-]{36}$")

    def test_complete_faq_answer_never_calls_free_agent(self):
        question = "چطور سند حسابداری را ثبت کنم؟"
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: {
            "answer": "پاسخ کامل تأییدشده",
            "matched_questions": [question],
            "category": "حسابداری",
            "sources": [],
            "answered_parts": [question],
            "unanswered_parts": [],
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve"
        ) as reserve, patch.object(app_module, "run_support_agent") as agent:
            response = self.client.post("/ask", json={"question": question})
        self.assertEqual(response.get_json()["answers"], ["پاسخ کامل تأییدشده"])
        reserve.assert_not_called()
        agent.assert_not_called()

    def test_partial_faq_answer_keeps_known_part_and_answers_missing_part(self):
        question = "سند حسابداری را چطور ثبت کنم و گزارش فروش را چطور ببینم؟"
        missing = "گزارش فروش را چطور ببینم؟"
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: {
            "answer": "پاسخ تأییدشده ثبت سند",
            "matched_questions": ["ثبت سند حسابداری"],
            "category": "حسابداری",
            "sources": [],
            "answered_parts": ["سند حسابداری را چطور ثبت کنم؟"],
            "unanswered_parts": [missing],
        }
        agent_answer = {
            "status": "answered", "kind": "grounded",
            "answer": "پاسخ بررسی‌شده گزارش فروش", "source_ids": ["faq:42"],
            "actual_micro_usd": 300, "input_tokens": 1000,
            "output_tokens": 100, "usage_missing": False,
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True}
        ), patch.object(
            app_module.free_online_quota, "settle", return_value={"settled": True}
        ), patch.object(
            app_module, "run_support_agent", return_value=agent_answer
        ) as agent, patch.object(
            app_module.faq_vector_engine, "load_faqs", return_value=[{"id": 42, "module_id": 1}]
        ), patch.object(
            app_module.faq_vector_engine, "_load_documents", return_value=[]
        ):
            response = self.client.post("/ask", json={"question": question})
        data = response.get_json()
        self.assertIn("پاسخ تأییدشده ثبت سند", data["answers"][0])
        self.assertIn("پاسخ بررسی‌شده گزارش فروش", data["answers"][0])
        self.assertEqual(data["unanswered_parts"], [])
        self.assertEqual(agent.call_args.args[0], missing)

    def test_agent_cannot_show_answer_from_forbidden_module(self):
        app_module.get_chat_access_context = lambda user_id: {
            "modules": [
                {"id": 1, "code": "accounting", "name": "حسابداری", "keywords_text": "حسابداری"},
                {"id": 2, "code": "inventory", "name": "انبار", "keywords_text": "انبار"},
            ],
            "offline_ids": {1}, "online_ids": set(),
        }
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        agent_answer = {
            "status": "answered", "kind": "grounded",
            "answer": "برای این کار از ماژول انبار استفاده کنید.",
            "source_ids": ["faq:42"], "actual_micro_usd": 200,
            "input_tokens": 700, "output_tokens": 80, "usage_missing": False,
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True}
        ), patch.object(
            app_module.free_online_quota, "settle", return_value={"settled": True}
        ), patch.object(
            app_module, "run_support_agent", return_value=agent_answer
        ), patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post("/ask", json={"question": "در حسابداری چطور گزارش فروش بگیرم؟"})
        self.assertNotIn(agent_answer["answer"], response.get_json()["answers"][0])
        self.assertEqual(response.get_json()["categories"], ["راهنمای ثبت تیکت"])

    def test_agent_cannot_cite_a_forbidden_module_even_without_naming_it(self):
        access = {
            "modules": [
                {"id": 1, "code": "accounting", "name": "حسابداری"},
                {"id": 2, "code": "inventory", "name": "انبار"},
            ],
            "offline_ids": {1}, "online_ids": set(),
        }
        result = {
            "status": "answered", "kind": "grounded",
            "answer": "از بخش گزارش‌ها استفاده کنید.", "source_ids": ["faq:42"],
        }
        with patch.object(
            app_module.faq_vector_engine, "load_faqs", return_value=[{"id": 42, "module_id": 2}]
        ), patch.object(app_module.faq_vector_engine, "_load_documents", return_value=[]):
            self.assertFalse(app_module.support_agent_answer_is_in_scope(result, "گزارش کجاست؟", access))

    def test_agent_accepts_approved_faq_and_document_in_permitted_module(self):
        access = {
            "modules": [{"id": 1, "code": "accounting", "name": "حسابداری"}],
            "offline_ids": {1}, "online_ids": set(),
        }
        with patch.object(
            app_module.faq_vector_engine, "load_faqs", return_value=[{"id": 42, "module_id": 1}]
        ), patch.object(
            app_module.faq_vector_engine, "_load_documents",
            return_value=[{"id": 7, "module_id": 1, "approval_status": "approved"}],
        ):
            for source_id in ("faq:42", "doc:7"):
                with self.subTest(source_id=source_id):
                    result = {
                        "status": "answered", "kind": "grounded",
                        "answer": "راه‌حل تأییدشده", "source_ids": [source_id],
                    }
                    self.assertTrue(
                        app_module.support_agent_answer_is_in_scope(
                            result, "مشکل چگونه حل می‌شود؟", access
                        )
                    )

    def test_source_less_general_label_cannot_hide_medrik_instruction(self):
        access = {
            "modules": [{"id": 1, "code": "accounting", "name": "حسابداری"}],
            "offline_ids": {1}, "online_ids": set(),
        }
        result = {
            "status": "answered", "kind": "general_accounting",
            "answer": "در مدریک از منوی ثبت سند استفاده کنید.", "source_ids": [],
        }
        self.assertFalse(
            app_module.support_agent_answer_is_in_scope(
                result, "چطور سند حسابداری ثبت کنم؟", access
            )
        )

    def test_agent_clarification_without_sources_still_blocks_denied_module(self):
        app_module.get_chat_access_context = lambda user_id: {
            "modules": [
                {"id": 1, "code": "accounting", "name": "حسابداری", "keywords_text": "حسابداری"},
                {"id": 2, "code": "inventory", "name": "انبار", "keywords_text": "انبار"},
            ],
            "offline_ids": {1}, "online_ids": set(),
        }
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        clarification = {
            "status": "clarify", "kind": "none",
            "answer": "کدام بخش انبار را می‌خواهید؟", "source_ids": [],
            "actual_micro_usd": 100, "input_tokens": 500,
            "output_tokens": 50, "usage_missing": False,
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True}
        ), patch.object(
            app_module.free_online_quota, "settle", return_value={"settled": True}
        ), patch.object(
            app_module, "run_support_agent", return_value=clarification
        ), patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post("/ask", json={"question": "گزارش فروش را کجا ببینم؟"})
        self.assertEqual(response.get_json()["categories"], ["راهنمای ثبت تیکت"])
        self.assertNotIn(clarification["answer"], response.get_json()["answers"][0])

    def test_local_general_fallback_denies_user_without_accounting_module(self):
        app_module.get_chat_access_context = lambda user_id: {
            "modules": [{"id": 2, "code": "system", "name": "مدیریت سیستم", "keywords_text": "سیستم"}],
            "offline_ids": {2}, "online_ids": set(),
        }
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "general_accounting", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        app_module.ai_engine.generate_general_accounting_reply = lambda *args: self.fail(
            "General accounting must be blocked without accounting access"
        )
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "0"}):
            response = self.client.post("/ask", json={"question": "حساب دریافتنی چیست؟"})
        self.assertEqual(response.status_code, 403)
        self.assertEqual(response.get_json()["categories"], ["محدودیت دسترسی ماژول"])

    def test_agent_general_concept_can_answer_without_citation_only_with_accounting_access(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "general_accounting", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        app_module.ai_engine.generate_general_accounting_reply = lambda *args: self.fail(
            "Online agent must not fall through to a second local model"
        )
        result = {
            "status": "answered", "kind": "general_accounting",
            "answer": "حساب دریافتنی، طلب واحد تجاری از دیگران است.",
            "source_ids": [], "actual_micro_usd": 150,
            "input_tokens": 500, "output_tokens": 80, "usage_missing": False,
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True}
        ), patch.object(
            app_module.free_online_quota, "settle", return_value={"settled": True}
        ), patch.object(app_module, "run_support_agent", return_value=result) as agent:
            response = self.client.post("/ask", json={"question": "حساب دریافتنی چیست؟"})
        self.assertEqual(response.get_json()["answers"], [result["answer"]])
        self.assertEqual(response.get_json()["categories"], ["دانش عمومی حسابداری"])
        self.assertTrue(agent.call_args.kwargs["allow_general_accounting"])

    def test_oversized_agent_question_asks_to_shorten_without_spending_quota(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        question = "در حسابداری درباره گزارش فروش توضیح بده " + ("الف" * 2000)
        self.assertGreater(len(question.encode("utf-8")), app_module.MAX_QUESTION_BYTES)
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve"
        ) as reserve, patch.object(app_module, "run_support_agent") as agent:
            response = self.client.post("/ask", json={"question": question})
        self.assertEqual(response.get_json()["categories"], ["نیازمند توضیح بیشتر"])
        self.assertIn("کوتاه‌تر", response.get_json()["answers"][0])
        reserve.assert_not_called()
        agent.assert_not_called()

    def test_partial_answer_is_preserved_when_quota_is_exhausted(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: {
            "answer": "پاسخ معتبر بخش اول", "matched_questions": [],
            "category": "حسابداری", "sources": [],
            "answered_parts": ["بخش اول"], "unanswered_parts": ["بخش دوم"],
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve",
            return_value={"allowed": False, "reason": "monthly_budget_exhausted"},
        ), patch.object(app_module, "run_support_agent") as agent, patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post("/ask", json={"question": "بخش اول و بخش دوم"})
        self.assertIn("پاسخ معتبر بخش اول", response.get_json()["answers"][0])
        self.assertIn("سهمیه پاسخ آنلاین", response.get_json()["answers"][0])
        self.assertEqual(response.get_json()["unanswered_parts"], ["بخش دوم"])
        agent.assert_not_called()

    def test_agent_clarification_preserves_context_and_stops_after_two_rounds(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        clarification = {
            "status": "clarify", "kind": "none",
            "answer": "کدام گزارش فروش را می‌خواهید؟", "source_ids": [],
            "actual_micro_usd": 100, "input_tokens": 500,
            "output_tokens": 50, "usage_missing": False,
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True}
        ), patch.object(
            app_module.free_online_quota, "settle", return_value={"settled": True}
        ), patch.object(
            app_module, "run_support_agent", return_value=clarification
        ) as agent, patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            first = self.client.post("/ask", json={"question": "گزارش فروش را کجا ببینم؟"})
            first_data = first.get_json()
            self.assertEqual(first_data["support_clarification_round"], 1)
            self.assertEqual(first_data["support_clarification_context"], "گزارش فروش را کجا ببینم؟")
            self.assertTrue(first_data["preserve_context"])
            second = self.client.post(
                "/ask",
                json={
                    "question": "گزارش ماهانه",
                    "support_clarification_round": 2,
                    "support_clarification_context": first_data["support_clarification_context"],
                },
            )
        self.assertEqual(second.get_json()["categories"], ["راهنمای ثبت تیکت"])
        self.assertEqual(agent.call_count, 2)
        self.assertIn("گزارش فروش", agent.call_args.args[0])
        self.assertIn("گزارش ماهانه", agent.call_args.args[0])

    def test_agent_exception_settles_full_reservation_once_and_reports_unavailable(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True}
        ) as reserve, patch.object(
            app_module.free_online_quota, "settle", return_value={"settled": True}
        ) as settle, patch.object(
            app_module, "run_support_agent", side_effect=TimeoutError("provider timeout")
        ):
            response = self.client.post("/ask", json={"question": "در حسابداری چطور گزارش فروش بگیرم؟"})
        self.assertEqual(response.get_json()["categories"], ["پاسخ‌گویی آنلاین در دسترس نیست"])
        settle.assert_called_once_with(
            reserve.call_args.kwargs["request_id"], app_module.RESERVATION_MICRO_USD, 0, 0
        )

    def test_unsettled_agent_answer_is_never_displayed(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "general_accounting", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        result = {
            "status": "answered", "kind": "general_accounting",
            "answer": "متن خصوصیِ پاسخ عامل", "source_ids": [],
            "actual_micro_usd": 100, "input_tokens": 400,
            "output_tokens": 50, "usage_missing": False,
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True}
        ), patch.object(
            app_module.free_online_quota, "settle", return_value={"settled": False}
        ) as settle, patch.object(
            app_module, "run_support_agent", return_value=result
        ), patch.object(app_module.app.logger, "info") as log_info:
            response = self.client.post("/ask", json={"question": "حساب دریافتنی چیست؟"})
        self.assertNotIn(result["answer"], response.get_json()["answers"][0])
        self.assertEqual(response.get_json()["categories"], ["پاسخ‌گویی آنلاین در دسترس نیست"])
        settle.assert_called_once()
        self.assertIn("settlement_failed", log_info.call_args.args)
        self.assertEqual(log_info.call_args.args[-3:], (400, 50, 100))

    def test_missing_provider_usage_settles_full_reservation(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.95
        }
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: None
        result = {
            "status": "unavailable", "kind": "none", "answer": "", "source_ids": [],
            "actual_micro_usd": 0, "input_tokens": 30,
            "output_tokens": 0, "usage_missing": True,
        }
        with patch.dict("os.environ", {"FREE_ONLINE_AI_ENABLED": "1", "OPENAI_API_KEY": "test-key"}), patch.object(
            app_module.free_online_quota, "reserve", return_value={"allowed": True}
        ) as reserve, patch.object(
            app_module.free_online_quota, "settle", return_value={"settled": True}
        ) as settle, patch.object(app_module, "run_support_agent", return_value=result):
            self.client.post("/ask", json={"question": "در حسابداری چطور گزارش فروش بگیرم؟"})
        settle.assert_called_once_with(
            reserve.call_args.kwargs["request_id"], app_module.RESERVATION_MICRO_USD, 30, 0
        )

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
        ), patch.object(app_module, "PAID_AI_METERING_IMPLEMENTED", True):
            response = self.client.post(
                "/ask",
                json={"question": "یک سؤال حسابداری بدون پاسخ آفلاین"},
            )
        data = response.get_json()
        self.assertEqual(response.status_code, 200)
        self.assertIn("اعتبار استفاده از هوش مصنوعی", data["answers"][0])
        self.assertIn("021-91303360", data["answers"][0])

    def test_paid_api_stays_closed_without_atomic_token_metering(self):
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.99
        }
        app_module.get_chat_access_context = lambda user_id: {
            "modules": [{"id": 1, "name": "حسابداری", "keywords_text": "حسابداری"}],
            "offline_ids": {1},
            "online_ids": {1},
        }
        app_module.get_user_credit_account = lambda user_id: {
            "balance": 3000,
            "reserved_balance": 0,
            "online_enabled": 1,
        }
        observed_providers = []

        def answer(question, **kwargs):
            observed_providers.append(app_module.ai_engine.active_provider)
            return None

        app_module.knowledge_answer_service.answer = answer
        with patch.dict(
            "os.environ",
            {"AI_MODE": "auto", "OLLAMA_ENABLED": "0", "AI_BILLING_READY": "1"},
        ), patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            self.client.post("/ask", json={"question": "راهنمای حسابداری در مدریک"})
        self.assertEqual(observed_providers, [""])

    def test_missing_answer_asks_for_details_before_ticket(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.92}
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None

        with patch.dict("os.environ", {"STRICT_KNOWLEDGE_MODE": "0"}):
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

    def test_clarification_question_is_not_removed_from_response(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.92}
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None

        with patch.dict("os.environ", {"STRICT_KNOWLEDGE_MODE": "0"}):
            response = self.client.post(
                "/ask",
                json={"question": "در ثبت سند مشکل دارم"},
            )
        data = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertTrue(data["answers"])
        self.assertTrue(data["answers"][0].endswith("."))
        self.assertIn("نام ماژول", data["answers"][0])

    def test_clear_unanswered_product_question_goes_to_ticket(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.95}
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None

        with patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post(
                "/ask",
                json={
                    "question": "در مدریک سند افتتاحیه را از کدام منو ثبت کنم؟"
                },
            )
        data = response.get_json()

        self.assertEqual(data["categories"], ["راهنمای ثبت تیکت"])
        self.assertNotIn("نام ماژول", data["answers"][0])
        self.assertIn(app_module.SUPPORT_TICKET_URL, data["answers"][0])

    def test_general_accounting_gap_does_not_ask_for_a_medrik_module(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "general_accounting", "confidence": 0.95}
        )
        app_module.ai_engine.generate_general_accounting_reply = lambda question: {
            "answer": "",
            "confidence": 0.0,
        }
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None

        with patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post(
                "/ask",
                json={"question": "تفاوت حساب دریافتنی و پرداختنی چیست؟"},
            )
        data = response.get_json()

        self.assertEqual(data["categories"], ["راهنمای ثبت تیکت"])
        self.assertNotIn("نام ماژول", data["answers"][0])

    def test_unclear_message_returns_ticket_link_and_phone(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "unclear", "confidence": 0.94}
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None
        with patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post(
                "/ask",
                json={"question": "ijhrtnb"},
            )
        data = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["categories"], ["راهنمای ثبت تیکت"])
        self.assertIn(app_module.SUPPORT_TICKET_URL, data["answers"][0])
        self.assertIn("021-91303360", data["answers"][0])

    def test_unreadable_low_confidence_message_returns_ticket_details(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {
                "type": "product_question",
                "confidence": 0.55,
            }
        )
        app_module.knowledge_answer_service.answer = lambda question, **kwargs: None
        with patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post(
                "/ask",
                json={"question": "ijhrtnb"},
            )
        data = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(data["categories"], ["راهنمای ثبت تیکت"])
        self.assertIn(app_module.SUPPORT_TICKET_URL, data["answers"][0])
        self.assertIn("021-91303360", data["answers"][0])

    def test_clarification_detail_is_combined_with_original_question(self):
        app_module.ai_engine.route_message = (
            lambda *args, **kwargs: {"type": "product_question", "confidence": 0.92}
        )
        seen_questions = []

        def answer(question, **kwargs):
            seen_questions.append(question)
            if "توضیح تکمیلی کاربر" not in question:
                return None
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

        self.assertEqual(
            seen_questions[0],
            "در ماژول حسابداری موقع ذخیره خطای ۱۰۱ می‌دهد",
        )
        self.assertIn("برنامه بالا نمیاد", seen_questions[1])
        self.assertIn("خطای ۱۰۱", seen_questions[1])
        self.assertEqual(data["answers"], ["راه‌حل تأییدشده خطای ثبت سند"])
        self.assertEqual(data["support_clarification_round"], 0)

    def test_new_exact_faq_question_escapes_old_clarification_context(self):
        question = "مدریک کدام موضوع‌ها و سناریوهای صورتحساب را پشتیبانی می‌کند؟"
        app_module.faq_vector_engine.find_exact_match = lambda asked, **kwargs: {
            "source_id": "faq:301",
            "source_type": "faq",
            "title": question,
            "content": "پاسخ تأییدشده سناریوهای صورتحساب مدریک",
            "category": "حسابداری > مدریک > سامانه مؤدیان",
            "module_id": 1,
        } if asked == question else None
        app_module.knowledge_answer_service.answer = lambda *args, **kwargs: self.fail(
            "An exact new FAQ must not be merged with the previous clarification"
        )

        response = self.client.post(
            "/ask",
            json={
                "question": question,
                "support_clarification_round": 1,
                "support_clarification_context": "برنامه بالا نمی‌آید",
            },
        )
        data = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            data["answers"],
            ["پاسخ تأییدشده سناریوهای صورتحساب مدریک"],
        )
        self.assertEqual(data["matched_questions"], [question])
        self.assertEqual(data["support_clarification_round"], 0)
        self.assertEqual(data["support_clarification_context"], "")

    def test_answerable_paraphrase_escapes_old_clarification_context(self):
        question = "چه مدل صورتحساب‌هایی را مدریک پوشش می‌دهد؟"
        app_module.knowledge_answer_service.answer = lambda asked, **kwargs: {
            "answer": "مدریک سناریوهای اصلی، اصلاحی و ابطالی را پوشش می‌دهد.",
            "matched_questions": [
                "مدریک کدام موضوع‌ها و سناریوهای صورتحساب را پشتیبانی می‌کند؟"
            ],
            "category": "حسابداری > مدریک > سامانه مؤدیان",
            "sources": [],
            "answered_parts": [asked],
            "unanswered_parts": [],
        }

        response = self.client.post(
            "/ask",
            json={
                "question": question,
                "support_clarification_round": 1,
                "support_clarification_context": "برنامه بالا نمی‌آید",
            },
        )
        data = response.get_json()

        self.assertEqual(response.status_code, 200)
        self.assertIn("سناریوهای اصلی", data["answers"][0])
        self.assertEqual(data["support_clarification_round"], 0)
        self.assertEqual(data["support_clarification_context"], "")

    def test_unanswered_new_question_does_not_inherit_old_support_problem(self):
        question = "چطور سند انبار ثبت کنم؟"
        seen_questions = []
        app_module.ai_engine.route_message = lambda *args, **kwargs: {
            "type": "product_question", "confidence": 0.96
        }

        def no_answer(asked, **kwargs):
            seen_questions.append(asked)
            return None

        app_module.knowledge_answer_service.answer = no_answer
        with patch.object(app_module, "log_unanswered_question"), patch.object(
            app_module, "queue_knowledge_candidate"
        ):
            response = self.client.post(
                "/ask",
                json={
                    "question": question,
                    "support_clarification_round": 1,
                    "support_clarification_context": "برنامه بالا نمی‌آید",
                },
            )
        data = response.get_json()
        self.assertEqual(seen_questions, [question, question])
        self.assertEqual(data["categories"], ["راهنمای ثبت تیکت"])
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
