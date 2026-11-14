import json
import unittest
from types import SimpleNamespace

from online_accounting_answer import (
    actual_cost,
    estimate_max_cost,
    generate_online_accounting_answer,
)


class OnlineAccountingAnswerTests(unittest.TestCase):
    def test_valid_answer_returns_provider_usage_and_cost(self):
        calls = []

        def create(**kwargs):
            calls.append(kwargs)
            return SimpleNamespace(
                output_text=json.dumps({"answer": "حساب دریافتنی یک دارایی است.", "confidence": 0.9}),
                usage=SimpleNamespace(input_tokens=800, output_tokens=100),
            )

        client = SimpleNamespace(responses=SimpleNamespace(create=create))
        result = generate_online_accounting_answer("ماهیت حساب دریافتنی چیست؟", "", client=client)
        self.assertEqual(result["answer"], "حساب دریافتنی یک دارایی است.")
        self.assertEqual(result["actual_micro_usd"], actual_cost(800, 100))
        self.assertEqual(calls[0]["model"], "gpt-6-luna")
        self.assertEqual(calls[0]["max_output_tokens"], 400)
        self.assertFalse(calls[0]["store"])

    def test_product_question_is_rejected_before_api_call(self):
        client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: self.fail("API called")))
        self.assertEqual(estimate_max_cost("در مدریک سند را از کدام منو ثبت کنم؟"), 0)
        result = generate_online_accounting_answer("در مدریک سند را از کدام منو ثبت کنم؟", "", client=client)
        self.assertEqual(result["answer"], "")

    def test_missing_usage_never_produces_public_answer(self):
        client = SimpleNamespace(responses=SimpleNamespace(create=lambda **kwargs: SimpleNamespace(
            output_text='{"answer":"حدس","confidence":0.99}', usage=None
        )))
        result = generate_online_accounting_answer("ماهیت حساب دریافتنی چیست؟", "", client=client)
        self.assertEqual(result["answer"], "")
        self.assertEqual(result["actual_micro_usd"], 10_000)


if __name__ == "__main__":
    unittest.main()
