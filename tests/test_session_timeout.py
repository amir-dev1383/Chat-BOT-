import os
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("APP_SECRET_KEY", "unit-test-secret-key-not-for-production-123456")
import app as app_module


class SessionTimeoutTests(unittest.TestCase):
    def setUp(self):
        self.client = app_module.app.test_client()
        app_module.app.config.update(TESTING=True)
        self.test_user = {
            "id": 1,
            "username": "customer",
            "role": "customer",
            "is_active": 1,
            "password_hash": "test-hash",
        }
        self.user_lookup_patch = patch.object(
            app_module, "get_user_by_id", return_value=self.test_user
        )
        self.user_lookup_patch.start()
        self.client.environ_base["HTTP_X_CSRF_TOKEN"] = "test-csrf-token"

    def tearDown(self):
        self.user_lookup_patch.stop()

    def sign_in_at(self, last_activity_at):
        with self.client.session_transaction() as flask_session:
            flask_session["logged_in"] = True
            flask_session["user_id"] = 1
            flask_session["role"] = "customer"
            flask_session["auth_fingerprint"] = app_module.user_auth_fingerprint(self.test_user)
            flask_session["csrf_token"] = "test-csrf-token"
            flask_session["last_activity_at"] = last_activity_at

    def test_idle_api_request_requires_login_and_clears_session(self):
        self.sign_in_at(time.time() - 46 * 60)

        response = self.client.post(
            "/session/activity",
            headers={"Accept": "application/json"},
        )

        self.assertEqual(response.status_code, 401)
        self.assertIn("۴۵ دقیقه", response.get_json()["answers"][0])
        with self.client.session_transaction() as flask_session:
            self.assertNotIn("logged_in", flask_session)

    def test_idle_page_redirects_to_login(self):
        self.sign_in_at(time.time() - 46 * 60)

        response = self.client.get("/home")

        self.assertEqual(response.status_code, 302)
        self.assertIn("/login?expired=1", response.headers["Location"])
        login = self.client.get(response.headers["Location"])
        self.assertEqual(login.status_code, 200)
        self.assertIn("۴۵ دقیقه".encode("utf-8"), login.data)

    def test_real_activity_extends_the_session(self):
        earlier = time.time() - 44 * 60
        self.sign_in_at(earlier)

        response = self.client.post("/session/activity")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.get_json(), {"active": True})
        with self.client.session_transaction() as flask_session:
            self.assertGreater(flask_session["last_activity_at"], earlier)

    def test_static_assets_do_not_extend_session(self):
        earlier = time.time() - 10 * 60
        self.sign_in_at(earlier)

        response = self.client.get("/static/session_idle.js")

        self.assertEqual(response.status_code, 200)
        response.close()
        with self.client.session_transaction() as flask_session:
            self.assertEqual(flask_session["last_activity_at"], earlier)

    def test_login_starts_a_new_idle_clock(self):
        user = {
            "id": 4,
            "username": "sample",
            "role": "customer",
            "is_active": 1,
            "locked_until": None,
            "password_hash": "test-hash",
        }
        with patch.object(app_module, "get_user_by_username", return_value=user), \
             patch.object(app_module, "is_user_locked", return_value=False), \
             patch.object(app_module, "check_password_hash", return_value=True), \
             patch.object(app_module, "handle_successful_login"):
            response = self.client.post(
                "/login",
                data={"username": "sample", "password": "password"},
            )

        self.assertEqual(response.status_code, 302)
        with self.client.session_transaction() as flask_session:
            self.assertGreater(flask_session["last_activity_at"], time.time() - 10)
            self.assertTrue(flask_session["csrf_token"])
            self.assertEqual(
                flask_session["auth_fingerprint"],
                app_module.user_auth_fingerprint(user),
            )


if __name__ == "__main__":
    unittest.main()
