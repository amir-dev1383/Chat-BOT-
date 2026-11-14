import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from sqlalchemy import create_engine, select

from online_ai_quota import OnlineAIQuota


class OnlineAIQuotaSQLiteTests(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite+pysqlite:///:memory:")
        self.quota = OnlineAIQuota(self.engine)
        self.quota.ensure_schema()

    def tearDown(self):
        self.engine.dispose()

    def _budget(self, month="2026-11"):
        with self.engine.connect() as connection:
            return connection.execute(
                select(self.quota.monthly_budgets).where(
                    self.quota.monthly_budgets.c.month_key == month
                )
            ).mappings().one()

    def _user(self, user_id, month="2026-11"):
        with self.engine.connect() as connection:
            return connection.execute(
                select(self.quota.user_quotas).where(
                    self.quota.user_quotas.c.month_key == month,
                    self.quota.user_quotas.c.user_id == user_id,
                )
            ).mappings().one()

    def test_user_limit_counts_pending_and_settled_requests(self):
        reserve = self.quota.reserve
        options = {"monthly_user_limit": 2}
        self.assertTrue(reserve(7, "2026-11", "first", **options)["allowed"])
        self.assertEqual(
            reserve(7, "2026-11", "first", **options)["reason"],
            "already_reserved",
        )
        self.assertTrue(reserve(7, "2026-11", "second", **options)["allowed"])
        self.assertEqual(
            reserve(7, "2026-11", "third", **options)["reason"],
            "user_limit_reached",
        )

        self.quota.settle("first", 2_000, 100, 50)
        self.assertEqual(
            reserve(7, "2026-11", "third", **options)["reason"],
            "user_limit_reached",
        )
        self.assertEqual(self._user(7)["settled_requests"], 1)
        self.assertEqual(self._user(7)["reserved_requests"], 1)

    def test_existing_monthly_user_limit_can_be_raised(self):
        self.assertTrue(
            self.quota.reserve(7, "2026-11", "first", monthly_user_limit=1)["allowed"]
        )
        self.quota.settle("first", 20, 10, 5)
        self.assertTrue(
            self.quota.reserve(7, "2026-11", "second", monthly_user_limit=100)["allowed"]
        )
        self.assertEqual(self._user(7)["request_limit"], 100)

    def test_monthly_budget_is_shared_by_all_users_and_frozen(self):
        first = self.quota.reserve(
            1, "2026-11", "one", monthly_budget_micro_usd=15_000
        )
        second = self.quota.reserve(
            2, "2026-11", "two", monthly_budget_micro_usd=1_000_000
        )
        self.assertTrue(first["allowed"])
        self.assertEqual(second, {
            "allowed": False,
            "reason": "monthly_budget_exhausted",
        })
        self.assertEqual(self._budget()["budget_micro_usd"], 15_000)
        self.assertEqual(self._budget()["reserved_micro_usd"], 10_000)

    def test_release_restores_user_slot_and_budget(self):
        options = {"monthly_user_limit": 1, "monthly_budget_micro_usd": 10_000}
        self.assertTrue(self.quota.reserve(1, "2026-11", "one", **options)["allowed"])
        self.assertEqual(
            self.quota.reserve(2, "2026-11", "two", **options)["reason"],
            "monthly_budget_exhausted",
        )
        self.assertEqual(self.quota.release("one")["reason"], "released")
        self.assertEqual(self.quota.release("one")["reason"], "already_released")
        self.assertEqual(self._budget()["reserved_micro_usd"], 0)
        self.assertEqual(self._user(1)["reserved_requests"], 0)
        self.assertTrue(self.quota.reserve(1, "2026-11", "replacement", **options)["allowed"])

    def test_settle_replaces_reservation_with_actual_cost_and_usage(self):
        options = {"monthly_budget_micro_usd": 12_000}
        self.assertTrue(self.quota.reserve(1, "2026-11", "one", **options)["allowed"])
        self.assertEqual(
            self.quota.settle("one", 1_500, 120, 45)["reason"], "settled"
        )
        self.assertEqual(
            self.quota.settle("one", 1_500, 120, 45)["reason"],
            "already_settled",
        )
        self.assertEqual(self.quota.release("one")["reason"], "already_settled")
        self.assertEqual(self._budget()["spent_micro_usd"], 1_500)
        self.assertEqual(self._budget()["reserved_micro_usd"], 0)
        self.assertEqual(self._user(1)["settled_requests"], 1)
        self.assertEqual(self._user(1)["reserved_requests"], 0)

        with self.engine.connect() as connection:
            request = connection.execute(
                select(self.quota.requests).where(
                    self.quota.requests.c.request_id == "one"
                )
            ).mappings().one()
        self.assertEqual(request["actual_micro_usd"], 1_500)
        self.assertEqual(request["input_tokens"], 120)
        self.assertEqual(request["output_tokens"], 45)
        self.assertTrue(self.quota.reserve(2, "2026-11", "two", **options)["allowed"])

    def test_cost_above_reservation_fails_without_changing_ledger(self):
        self.quota.reserve(1, "2026-11", "one")
        with self.assertRaisesRegex(ValueError, "exceeds the reservation"):
            self.quota.settle("one", 10_001, 100, 100)
        self.assertEqual(self._budget()["spent_micro_usd"], 0)
        self.assertEqual(self._budget()["reserved_micro_usd"], 10_000)
        self.assertEqual(self._user(1)["reserved_requests"], 1)
        self.assertTrue(self.quota.release("one")["released"])

    def test_new_month_starts_a_new_budget_and_user_allowance(self):
        self.assertTrue(
            self.quota.reserve(1, "2026-11", "november", monthly_user_limit=1)["allowed"]
        )
        self.assertTrue(
            self.quota.reserve(1, "2026-12", "december", monthly_user_limit=1)["allowed"]
        )
        self.assertEqual(self._user(1, "2026-12")["reserved_requests"], 1)


class SQLServerLockTests(unittest.TestCase):
    def test_sql_server_transaction_requests_exclusive_app_lock(self):
        engine = MagicMock()
        engine.dialect.name = "mssql"
        connection = MagicMock()
        connection.dialect.name = "mssql"
        connection.execute.return_value.scalar_one.return_value = 0
        engine.begin.return_value.__enter__.return_value = connection

        quota = OnlineAIQuota(engine)
        with quota._locked_transaction():
            pass

        statement, values = connection.execute.call_args.args
        self.assertIn("sp_getapplock", str(statement))
        self.assertIn("@LockOwner = 'Transaction'", str(statement))
        self.assertEqual(values["resource"], quota._LOCK_RESOURCE)
        self.assertEqual(quota.monthly_budgets.schema, "dbo")


if __name__ == "__main__":
    unittest.main()
