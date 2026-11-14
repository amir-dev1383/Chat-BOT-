import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("APP_SECRET_KEY", "unit-test-secret-key-not-for-production-123456")
import app as app_module


class AuthSecurityTests(unittest.TestCase):
    def setUp(self):
        app_module.app.config.update(TESTING=True)
        self.client = app_module.app.test_client()
        self.user = {
            "id": 7,
            "username": "admin",
            "role": "admin",
            "is_active": 1,
            "password_hash": "original-password-hash",
        }
        self.lookup_patch = patch.object(
            app_module, "get_user_by_id", side_effect=lambda user_id: self.user
        )
        self.lookup_patch.start()
        with self.client.session_transaction() as flask_session:
            flask_session["logged_in"] = True
            flask_session["user_id"] = self.user["id"]
            flask_session["role"] = self.user["role"]
            flask_session["auth_fingerprint"] = app_module.user_auth_fingerprint(self.user)
            flask_session["csrf_token"] = "valid-test-token"
            flask_session["last_activity_at"] = time.time()

    def tearDown(self):
        self.lookup_patch.stop()

    def test_deactivated_user_is_logged_out_before_api_request(self):
        self.user["is_active"] = 0
        response = self.client.post(
            "/session/activity",
            headers={"Accept": "application/json", "X-CSRF-Token": "valid-test-token"},
        )
        self.assertEqual(response.status_code, 401)
        with self.client.session_transaction() as flask_session:
            self.assertNotIn("logged_in", flask_session)

    def test_role_change_revokes_old_admin_session(self):
        self.user["role"] = "customer"
        response = self.client.get("/admin/faq")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.headers["Location"])
        with self.client.session_transaction() as flask_session:
            self.assertNotIn("logged_in", flask_session)

    def test_password_reset_revokes_existing_session(self):
        self.user["password_hash"] = "new-password-hash"
        response = self.client.post(
            "/session/activity",
            headers={"Accept": "application/json", "X-CSRF-Token": "valid-test-token"},
        )
        self.assertEqual(response.status_code, 401)

    def test_api_requires_matching_csrf_header(self):
        missing = self.client.post(
            "/session/activity", headers={"Accept": "application/json"}
        )
        wrong = self.client.post(
            "/session/activity",
            headers={"Accept": "application/json", "X-CSRF-Token": "wrong"},
        )
        valid = self.client.post(
            "/session/activity",
            headers={"Accept": "application/json", "X-CSRF-Token": "valid-test-token"},
        )
        self.assertEqual(missing.status_code, 403)
        self.assertEqual(wrong.status_code, 403)
        self.assertEqual(valid.status_code, 200)

    def test_admin_form_requires_csrf_field(self):
        response = self.client.post(
            "/admin/commerce/packages",
            data={"name": "test", "duration_months": "1", "credit_amount": "1", "price_usd": "1"},
        )
        self.assertEqual(response.status_code, 403)

    def test_admin_page_renders_csrf_field(self):
        with patch.object(app_module, "db_fetchall", return_value=[]):
            response = self.client.get("/admin/commerce")
        self.assertEqual(response.status_code, 200)
        self.assertIn('name="_csrf_token"', response.get_data(as_text=True))

    def test_chat_page_renders_protected_logout_and_api_token(self):
        with patch.object(app_module, "get_user_credit_account", return_value=None):
            response = self.client.get("/home")
        self.assertEqual(response.status_code, 200)
        page = response.get_data(as_text=True)
        self.assertIn('name="csrf-token"', page)
        self.assertIn('action="/logout" method="post"', page)
        self.assertIn('name="_csrf_token"', page)

    def test_json_login_returns_csrf_token(self):
        with patch.object(app_module, "get_user_by_username", return_value=self.user), \
             patch.object(app_module, "is_user_locked", return_value=False), \
             patch.object(app_module, "check_password_hash", return_value=True), \
             patch.object(app_module, "handle_successful_login"):
            response = self.client.post(
                "/login",
                json={"username": "admin", "password": "correct-password"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.get_json()["csrf_token"])

    def test_logout_requires_protected_post(self):
        self.assertEqual(self.client.get("/logout").status_code, 405)
        self.assertEqual(self.client.post("/logout").status_code, 403)
        with patch.object(app_module, "record_auth_event"):
            response = self.client.post(
                "/logout", data={"_csrf_token": "valid-test-token"}
            )
        self.assertEqual(response.status_code, 302)
        self.assertIn("/login", response.headers["Location"])
        with self.client.session_transaction() as flask_session:
            self.assertNotIn("logged_in", flask_session)

    def test_root_does_not_clear_an_active_session(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 302)
        self.assertIn("/home", response.headers["Location"])
        with self.client.session_transaction() as flask_session:
            self.assertTrue(flask_session["logged_in"])


if __name__ == "__main__":
    unittest.main()
