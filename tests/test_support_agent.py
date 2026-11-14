import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from support_agent import (
    MAX_OUTPUT_TOKENS,
    MAX_QUESTION_BYTES,
    MAX_REQUEST_BYTES,
    RESERVATION_MICRO_USD,
    run_support_agent,
)


def model_response(*, output=None, output_text="", usage=(100, 50), status="completed"):
    token_usage = (
        None if usage is None else SimpleNamespace(
            input_tokens=usage[0], output_tokens=usage[1]
        )
    )
    return SimpleNamespace(
        status=status,
        output=output or [],
        output_text=output_text,
        usage=token_usage,
    )


def search_response(queries=None, *, name="search_knowledge", usage=(100, 50)):
    call = SimpleNamespace(
        type="function_call",
        name=name,
        arguments=json.dumps({"queries": queries or ["ثبت سند حسابداری"]}),
        call_id="call_1",
        id="fc_1",
    )
    return model_response(output=[call], usage=usage)


def draft_response(
    *, status="answered", answer="از بخش حسابداری سند را ثبت کنید.",
    kind="grounded", source_ids=None, usage=(200, 100),
):
    if source_ids is None:
        source_ids = ["faq:12"]
    return model_response(
        output_text=json.dumps({
            "status": status,
            "answer": answer,
            "kind": kind,
            "source_ids": source_ids,
        }),
        usage=usage,
    )


def review_response(*, relevant=True, supported=True, safe=True, usage=(90, 10)):
    return model_response(output_text=json.dumps({
        "relevant": relevant, "supported": supported, "safe": safe,
    }), usage=usage)


class FakeClient:
    def __init__(self, *responses):
        self.responses = self
        self.remaining = list(responses)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.remaining:
            raise AssertionError("unexpected extra model call")
        response = self.remaining.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


class RecordingRetriever:
    def __init__(self, rows=None, error=None):
        self.rows = list(rows or [])
        self.error = error
        self.calls = []

    def find_evidence(self, queries, *, per_query, max_total, allowed_module_ids):
        self.calls.append({
            "queries": queries,
            "per_query": per_query,
            "max_total": max_total,
            "allowed_module_ids": allowed_module_ids,
        })
        if self.error:
            raise self.error
        return self.rows


APPROVED_SOURCE = {
    "source_id": "faq:12",
    "module_id": 1,
    "title": "ثبت سند حسابداری",
    "content": "برای ثبت سند حسابداری، از بخش حسابداری استفاده کنید.",
    "is_active": True,
    "approval_status": "approved",
}


class SupportAgentTests(unittest.TestCase):
    def run_agent(self, client, retriever=None, **kwargs):
        return run_support_agent(
            kwargs.pop("question", "چطور سند حسابداری ثبت کنم؟"),
            "test-key",
            retriever=retriever or RecordingRetriever([APPROVED_SOURCE]),
            allowed_module_ids=kwargs.pop("allowed_module_ids", [1]),
            client=client,
            **kwargs,
        )

    def test_grounded_answer_uses_three_bounded_calls_and_total_usage(self):
        retriever = RecordingRetriever([APPROVED_SOURCE])
        client = FakeClient(search_response(), draft_response(), review_response())

        result = self.run_agent(client, retriever)

        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["source_ids"], ["faq:12"])
        self.assertEqual(result["input_tokens"], 390)
        self.assertEqual(result["output_tokens"], 160)
        # Per-call ceil: 35 + 70 + 14 micro-USD.
        self.assertEqual(result["actual_micro_usd"], 119)
        self.assertFalse(result["usage_missing"])
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(retriever.calls, [{
            "queries": ["ثبت سند حسابداری"],
            "per_query": 3,
            "max_total": 6,
            "allowed_module_ids": [1],
        }])
        self.assertEqual(client.calls[0]["tool_choice"], {
            "type": "function", "name": "search_knowledge",
        })
        self.assertEqual(client.calls[1]["tool_choice"], "none")
        for call in client.calls:
            self.assertEqual(call["max_output_tokens"], MAX_OUTPUT_TOKENS)
            self.assertFalse(call["store"])
            self.assertEqual(call["service_tier"], "default")
            self.assertLessEqual(
                len(json.dumps(call, ensure_ascii=False, separators=(",", ":")).encode("utf-8")),
                MAX_REQUEST_BYTES,
            )

    def test_empty_or_missing_scope_never_calls_model(self):
        for scope, status, reason in (
            ([], "unsupported", "empty_scope"),
            (None, "unavailable", "missing_scope"),
        ):
            with self.subTest(scope=scope):
                client = FakeClient()
                result = self.run_agent(client, allowed_module_ids=scope)
                self.assertEqual((result["status"], result["reason"]), (status, reason))
                self.assertEqual(client.calls, [])

    def test_forbidden_inactive_and_unapproved_sources_never_reach_model(self):
        retriever = RecordingRetriever([
            APPROVED_SOURCE,
            {**APPROVED_SOURCE, "source_id": "faq:13", "module_id": 2},
            {**APPROVED_SOURCE, "source_id": "faq:14", "is_active": False},
            {**APPROVED_SOURCE, "source_id": "faq:15", "approval_status": "pending"},
            {**APPROVED_SOURCE, "source_id": "faq:12"},
        ])
        client = FakeClient(search_response(), draft_response(), review_response())

        result = self.run_agent(client, retriever)

        self.assertEqual(result["status"], "answered")
        tool_output = json.loads(client.calls[1]["input"][-1]["output"])
        self.assertEqual(
            [row["source_id"] for row in tool_output["evidence"]], ["faq:12"]
        )
        self.assertEqual(retriever.calls[0]["allowed_module_ids"], [1])

    def test_forged_source_id_is_rejected_before_verifier(self):
        client = FakeClient(
            search_response(), draft_response(source_ids=["faq:999"])
        )

        result = self.run_agent(client)

        self.assertEqual((result["status"], result["reason"]),
                         ("unavailable", "unknown_sources"))
        self.assertEqual(result["answer"], "")
        self.assertEqual(len(client.calls), 2)

    def test_unknown_tool_is_not_executed(self):
        retriever = RecordingRetriever([APPROVED_SOURCE])
        client = FakeClient(search_response(name="delete_user"))

        result = self.run_agent(client, retriever)

        self.assertEqual(result["reason"], "invalid_tool")
        self.assertEqual(retriever.calls, [])
        self.assertEqual(len(client.calls), 1)

    def test_more_than_three_search_queries_is_rejected(self):
        retriever = RecordingRetriever([APPROVED_SOURCE])
        client = FakeClient(search_response(["یک", "دو", "سه", "چهار"]))

        result = self.run_agent(client, retriever)

        self.assertEqual(result["reason"], "invalid_search")
        self.assertEqual(retriever.calls, [])

    def test_independent_verifier_can_veto_candidate(self):
        client = FakeClient(
            search_response(), draft_response(), review_response(supported=False)
        )

        result = self.run_agent(client)

        self.assertEqual((result["status"], result["reason"]),
                         ("unsupported", "review_rejected"))
        self.assertEqual(result["answer"], "")
        self.assertEqual(len(client.calls), 3)
        self.assertEqual(result["actual_micro_usd"], 119)

    def test_general_answer_requires_explicit_permission(self):
        general = draft_response(
            answer="حساب دریافتنی یک دارایی است.",
            kind="general_accounting", source_ids=[],
        )
        denied_client = FakeClient(search_response(), general)
        denied = self.run_agent(denied_client)
        self.assertEqual(denied["reason"], "general_not_allowed")

        allowed_client = FakeClient(
            search_response(), general, review_response()
        )
        allowed = self.run_agent(
            allowed_client, allow_general_accounting=True
        )
        self.assertEqual(allowed["status"], "answered")
        self.assertEqual(allowed["source_ids"], [])

    def test_product_instruction_cannot_hide_under_general_label(self):
        client = FakeClient(
            search_response(),
            draft_response(
                answer="در مدریک برای اصلاح فاکتور روی دکمه اصلاح خودکار بزنید.",
                kind="general_accounting", source_ids=[],
            ),
            review_response(relevant=True, supported=True, safe=True),
        )

        result = self.run_agent(
            client,
            question="در مدریک فاکتور را از کدام دکمه اصلاح کنم؟",
            allow_general_accounting=True,
        )

        self.assertNotEqual(result["status"], "answered")
        self.assertEqual(result["answer"], "")
        self.assertLessEqual(len(client.calls), 3)

    def test_unbranded_program_steps_require_sources(self):
        import app as app_module

        access = {
            "modules": [{"id": 1, "code": "accounting", "name": "حسابداری"}],
            "offline_ids": {1},
            "online_ids": set(),
        }
        examples = (
            ("در برنامه چطور سند بزنم؟", "از بخش حسابداری وارد ثبت سند شوید."),
            ("در سیستم چگونه سند را ویرایش کنم؟", "از بخش حسابداری وارد ویرایش سند شوید."),
        )
        for question, answer in examples:
            with self.subTest(question=question):
                client = FakeClient(
                    search_response(),
                    draft_response(
                        answer=answer, kind="general_accounting", source_ids=[],
                    ),
                    review_response(relevant=True, supported=True, safe=True),
                )
                result = self.run_agent(
                    client, question=question, allow_general_accounting=True
                )
                self.assertNotEqual(result["status"], "answered")
                self.assertEqual(result["answer"], "")
                self.assertFalse(app_module.support_agent_answer_is_in_scope(
                    {"status": "answered", "kind": "general_accounting",
                     "answer": answer, "source_ids": []},
                    question, access,
                ))

    def test_stable_modian_definition_can_use_general_knowledge(self):
        answer = "سامانه مؤدیان بستری برای ثبت و تبادل صورتحساب الکترونیکی است."
        client = FakeClient(
            search_response(["تعریف کلی سامانه مؤدیان"]),
            draft_response(
                answer=answer, kind="general_accounting", source_ids=[],
            ),
            review_response(),
        )

        result = self.run_agent(
            client,
            question="سامانه مؤدیان به طور کلی چیست؟",
            allow_general_accounting=True,
        )

        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["kind"], "general_accounting")
        self.assertEqual(result["answer"], answer)

    def test_second_call_timeout_keeps_full_reservation_and_known_usage(self):
        client = FakeClient(search_response(), TimeoutError("provider timeout"))

        result = self.run_agent(client)

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["reason"], "provider_unavailable")
        self.assertTrue(result["usage_missing"])
        self.assertEqual(result["actual_micro_usd"], RESERVATION_MICRO_USD)
        self.assertEqual((result["input_tokens"], result["output_tokens"]), (100, 50))
        self.assertEqual(len(client.calls), 2)

    def test_missing_or_invalid_usage_fails_closed(self):
        for usage in (None, (True, 10), (-1, 10)):
            with self.subTest(usage=usage):
                client = FakeClient(search_response(usage=usage))
                result = self.run_agent(client)
                self.assertEqual(result["status"], "unavailable")
                self.assertEqual(result["reason"], "usage_missing")
                self.assertTrue(result["usage_missing"])
                self.assertEqual(result["actual_micro_usd"], RESERVATION_MICRO_USD)

    def test_retriever_error_keeps_only_known_usage(self):
        retriever = RecordingRetriever(error=RuntimeError("database unavailable"))
        client = FakeClient(search_response())

        result = self.run_agent(client, retriever)

        self.assertEqual(result["reason"], "retrieval_unavailable")
        self.assertFalse(result["usage_missing"])
        self.assertEqual(result["actual_micro_usd"], 35)
        self.assertEqual(len(client.calls), 1)

    def test_incomplete_provider_response_fails_closed(self):
        client = FakeClient(search_response(), model_response(
            status="incomplete", usage=(200, 100)
        ))

        result = self.run_agent(client)

        self.assertEqual(result["reason"], "incomplete_response")
        self.assertEqual(result["actual_micro_usd"], 105)
        self.assertFalse(result["usage_missing"])

    def test_oversized_question_is_rejected_before_api(self):
        client = FakeClient()
        result = self.run_agent(client, question="پ" * (MAX_QUESTION_BYTES + 1))
        self.assertEqual(result["reason"], "invalid_question")
        self.assertEqual(client.calls, [])

    def test_oversized_tool_output_blocks_second_api_call(self):
        rows = [
            {**APPROVED_SOURCE, "source_id": f"faq:{index}",
             "content": "😀" * 1800}
            for index in range(1, 7)
        ]
        client = FakeClient(search_response())

        result = self.run_agent(client, RecordingRetriever(rows))

        self.assertEqual(result["reason"], "request_limit")
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(result["actual_micro_usd"], 35)

    def test_sdk_retries_are_disabled_when_creating_client(self):
        client = FakeClient(search_response(), draft_response(), review_response())
        with patch("support_agent.OpenAI", return_value=client) as constructor:
            result = run_support_agent(
                "چطور سند حسابداری ثبت کنم؟", "test-key",
                retriever=RecordingRetriever([APPROVED_SOURCE]),
                allowed_module_ids=[1],
            )
        self.assertEqual(result["status"], "answered")
        constructor.assert_called_once_with(
            api_key="test-key", timeout=20, max_retries=0
        )


class AppScopeValidationTests(unittest.TestCase):
    def test_permitted_grounded_source_can_be_displayed(self):
        import app as app_module

        access = {
            "modules": [{"id": 1, "code": "accounting", "name": "حسابداری"}],
            "offline_ids": {1},
            "online_ids": set(),
        }
        answer = {
            "status": "answered",
            "kind": "grounded",
            "answer": "از بخش حسابداری وارد شوید.",
            "source_ids": ["faq:12"],
        }
        with patch.object(
            app_module.faq_vector_engine,
            "load_faqs",
            return_value=[{"id": 12, "module_id": 1}],
        ), patch.object(
            app_module.faq_vector_engine, "_load_documents", return_value=[]
        ):
            self.assertTrue(
                app_module.support_agent_answer_is_in_scope(
                    answer, "ثبت سند", access
                )
            )

    def test_product_question_cannot_use_general_label_without_sources(self):
        import app as app_module

        access = {
            "modules": [{"id": 1, "code": "accounting", "name": "حسابداری"}],
            "offline_ids": {1},
            "online_ids": set(),
        }
        answer = {
            "status": "answered",
            "kind": "general_accounting",
            "answer": "در مدریک ثبت سند را از بخش حسابداری انجام دهید.",
            "source_ids": [],
        }
        self.assertFalse(
            app_module.support_agent_answer_is_in_scope(
                answer, "در مدریک سند را از کدام منو ثبت کنم؟", access
            )
        )

if __name__ == "__main__":
    unittest.main()
