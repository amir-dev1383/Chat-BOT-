import unittest

from ai_engine import AIEngine


class GeneralAccountingGateTests(unittest.TestCase):
    def test_offline_router_recognizes_stable_accounting_concept(self):
        for question in (
            "ماهیت حساب دریافتنی چیست؟",
            "تفاوت دریافتنی و پرداختنی چیست؟",
        ):
            with self.subTest(question=question):
                result = AIEngine._route_message_offline(question, "")
                self.assertEqual(result["type"], "general_accounting")
                self.assertGreaterEqual(result["confidence"], 0.70)

    def test_product_and_current_tax_questions_are_not_general_accounting(self):
        questions = (
            "در مدریک حساب دریافتنی را از کدام منو ثبت کنم؟",
            "نرخ مالیات بر ارزش افزوده در سال ۱۴۰۵ چقدر است؟",
        )
        for question in questions:
            with self.subTest(question=question):
                self.assertFalse(AIEngine.is_general_accounting_eligible(question))
                self.assertEqual(
                    AIEngine._route_message_offline(question, "")["type"],
                    "product_question",
                )

    def test_supports_feature_question_is_not_human_support_request(self):
        question = "مدریک کدام موضوع‌ها و سناریوهای صورتحساب را پشتیبانی می‌کند؟"
        self.assertEqual(AIEngine._route_message_offline(question, "")["type"], "product_question")


if __name__ == "__main__":
    unittest.main()
