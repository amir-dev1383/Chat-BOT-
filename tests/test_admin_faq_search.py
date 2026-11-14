import os
import unittest

os.environ.setdefault("APP_SECRET_KEY", "unit-test-secret-key-not-for-production-123456")
import app as app_module


class AdminFAQSearchTests(unittest.TestCase):
    def setUp(self):
        app_module.app.config.update(TESTING=True)
        self.client = app_module.app.test_client()
        with self.client.session_transaction() as flask_session:
            flask_session["logged_in"] = True
            flask_session["user_id"] = 1
            flask_session["role"] = "admin"
            flask_session["auth_fingerprint"] = app_module.user_auth_fingerprint(
                {"password_hash": "test-hash"}
            )
        self.original_db_fetchall = app_module.db_fetchall
        self.original_db_fetchone = app_module.db_fetchone
        app_module.db_fetchone = lambda *args, **kwargs: {
            "id": 1,
            "username": "admin",
            "full_name": "مدیر سیستم",
            "email": "admin@example.com",
            "role": "admin",
            "is_active": 1,
            "password_hash": "test-hash",
            "must_change_password": 0,
        }

    def tearDown(self):
        app_module.db_fetchall = self.original_db_fetchall
        app_module.db_fetchone = self.original_db_fetchone

    def test_searches_question_answer_category_and_keywords(self):
        captured = {}

        def fake_db_fetchall(sql, params=None):
            captured["sql"] = sql
            captured["params"] = params
            return [
                {
                    "id": 239,
                    "question": "مالیات عملکرد چیست؟",
                    "answer": "پاسخ آزمایشی",
                    "category": "حسابداری > مالیات عملکرد",
                    "keywords_text": "مالیات درآمد",
                    "priority": "medium",
                    "is_active": 1,
                    "created_at": "",
                    "updated_at": "",
                }
            ]

        app_module.db_fetchall = fake_db_fetchall
        response = self.client.get("/admin/faq?q=مالیات+عملکرد")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            captured["params"],
            {"faq_search_term": "%مالیات عملکرد%"},
        )
        for column in ("question", "answer", "category", "keywords_text"):
            self.assertIn(f"{column} LIKE :faq_search_term", captured["sql"])
        page = response.get_data(as_text=True)
        self.assertIn("مالیات عملکرد چیست؟", page)
        self.assertIn("1 نتیجه برای «مالیات عملکرد» پیدا شد.", page)


if __name__ == "__main__":
    unittest.main()
