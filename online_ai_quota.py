"""Separate, transaction-safe monthly quotas for free online AI requests.

The reservation must cover the maximum possible provider charge. A response
that costs more than its reservation is rejected rather than undercounted.
"""

import re
from contextlib import contextmanager
from datetime import datetime, timezone

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    Column,
    Integer,
    MetaData,
    String,
    Table,
    and_,
    insert,
    select,
    text,
    update,
)


class OnlineAIQuota:
    """Reserve and settle a small free allowance, independent of paid credit."""

    _LOCK_RESOURCE = "medrik:online_ai_quota"

    def __init__(self, engine):
        self.engine = engine
        schema = "dbo" if engine.dialect.name == "mssql" else None
        self.metadata = MetaData()

        self.monthly_budgets = Table(
            "online_ai_monthly_budgets",
            self.metadata,
            Column("month_key", String(7), primary_key=True),
            Column("budget_micro_usd", BigInteger, nullable=False),
            Column("spent_micro_usd", BigInteger, nullable=False, default=0),
            Column("reserved_micro_usd", BigInteger, nullable=False, default=0),
            Column("updated_at", String(40), nullable=False),
            CheckConstraint(
                "budget_micro_usd > 0 AND spent_micro_usd >= 0 "
                "AND reserved_micro_usd >= 0",
                name="ck_online_ai_budget_nonnegative",
            ),
            schema=schema,
        )
        self.user_quotas = Table(
            "online_ai_user_monthly_quotas",
            self.metadata,
            Column("month_key", String(7), primary_key=True),
            Column("user_id", Integer, primary_key=True),
            Column("request_limit", Integer, nullable=False),
            Column("settled_requests", Integer, nullable=False, default=0),
            Column("reserved_requests", Integer, nullable=False, default=0),
            Column("updated_at", String(40), nullable=False),
            CheckConstraint(
                "request_limit > 0 AND settled_requests >= 0 "
                "AND reserved_requests >= 0",
                name="ck_online_ai_user_quota_nonnegative",
            ),
            schema=schema,
        )
        self.requests = Table(
            "online_ai_request_reservations",
            self.metadata,
            Column("request_id", String(128), primary_key=True),
            Column("month_key", String(7), nullable=False),
            Column("user_id", Integer, nullable=False),
            Column("reserved_micro_usd", BigInteger, nullable=False),
            Column("actual_micro_usd", BigInteger, nullable=True),
            Column("input_tokens", Integer, nullable=True),
            Column("output_tokens", Integer, nullable=True),
            Column("status", String(16), nullable=False),
            Column("created_at", String(40), nullable=False),
            Column("updated_at", String(40), nullable=False),
            CheckConstraint(
                "reserved_micro_usd > 0 AND "
                "(actual_micro_usd IS NULL OR "
                "(actual_micro_usd >= 0 AND actual_micro_usd <= reserved_micro_usd))",
                name="ck_online_ai_request_cost",
            ),
            CheckConstraint(
                "status IN ('reserved', 'settled', 'released')",
                name="ck_online_ai_request_status",
            ),
            schema=schema,
        )

    @staticmethod
    def _timestamp():
        return datetime.now(timezone.utc).isoformat(timespec="seconds")

    @staticmethod
    def _integer(name, value, *, minimum):
        if isinstance(value, bool):
            raise ValueError(f"{name} must be an integer >= {minimum}")
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer >= {minimum}") from exc
        if number < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
        return number

    @staticmethod
    def _request_id(value):
        identifier = str(value or "").strip()
        if not identifier or len(identifier) > 128:
            raise ValueError("request_id must contain 1 to 128 characters")
        return identifier

    @staticmethod
    def _month_key(value):
        month = str(value or "").strip()
        if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
            raise ValueError("month_key must have YYYY-MM format")
        return month

    @contextmanager
    def _locked_transaction(self):
        with self.engine.begin() as connection:
            dialect = connection.dialect.name
            if dialect == "mssql":
                result = connection.execute(
                    text(
                        "SET NOCOUNT ON; "
                        "DECLARE @lock_result int; "
                        "EXEC @lock_result = sys.sp_getapplock "
                        "@Resource = :resource, @LockMode = 'Exclusive', "
                        "@LockOwner = 'Transaction', @LockTimeout = 10000; "
                        "SELECT @lock_result"
                    ),
                    {"resource": self._LOCK_RESOURCE},
                ).scalar_one()
                if int(result) < 0:
                    raise RuntimeError("online AI quota lock could not be acquired")
            elif dialect == "sqlite":
                connection.exec_driver_sql("BEGIN IMMEDIATE")
            else:
                raise RuntimeError(f"unsupported online AI quota dialect: {dialect}")
            yield connection

    def ensure_schema(self):
        """Create the three quota tables once at application startup."""
        with self._locked_transaction() as connection:
            self.metadata.create_all(connection, checkfirst=True)

    def reserve(
        self,
        user_id,
        month_key,
        request_id,
        monthly_user_limit=100,
        monthly_budget_micro_usd=10_000_000,
        reservation_micro_usd=10_000,
    ) -> dict:
        """Atomically reserve one request and its worst-case provider cost.

        Monthly limits are fixed by the first successful reservation in that
        month. Repeating a pending request_id is idempotent.
        """
        user_id = self._integer("user_id", user_id, minimum=1)
        month_key = self._month_key(month_key)
        request_id = self._request_id(request_id)
        user_limit = self._integer("monthly_user_limit", monthly_user_limit, minimum=1)
        budget_limit = self._integer(
            "monthly_budget_micro_usd", monthly_budget_micro_usd, minimum=1
        )
        amount = self._integer(
            "reservation_micro_usd", reservation_micro_usd, minimum=1
        )

        with self._locked_transaction() as connection:
            existing = connection.execute(
                select(self.requests).where(self.requests.c.request_id == request_id)
            ).mappings().first()
            if existing:
                if (
                    int(existing["user_id"]) != user_id
                    or existing["month_key"] != month_key
                    or int(existing["reserved_micro_usd"]) != amount
                ):
                    return {"allowed": False, "reason": "request_id_conflict"}
                if existing["status"] == "reserved":
                    return {"allowed": True, "reason": "already_reserved"}
                return {"allowed": False, "reason": f"already_{existing['status']}"}

            budget = connection.execute(
                select(self.monthly_budgets).where(
                    self.monthly_budgets.c.month_key == month_key
                )
            ).mappings().first()
            user_quota = connection.execute(
                select(self.user_quotas).where(
                    and_(
                        self.user_quotas.c.month_key == month_key,
                        self.user_quotas.c.user_id == user_id,
                    )
                )
            ).mappings().first()

            effective_budget = int(budget["budget_micro_usd"]) if budget else budget_limit
            spent = int(budget["spent_micro_usd"]) if budget else 0
            reserved = int(budget["reserved_micro_usd"]) if budget else 0
            effective_user_limit = (
                max(int(user_quota["request_limit"]), user_limit)
                if user_quota else user_limit
            )
            used_requests = int(user_quota["settled_requests"]) if user_quota else 0
            pending_requests = int(user_quota["reserved_requests"]) if user_quota else 0

            if used_requests + pending_requests >= effective_user_limit:
                return {"allowed": False, "reason": "user_limit_reached"}
            if spent + reserved + amount > effective_budget:
                return {"allowed": False, "reason": "monthly_budget_exhausted"}

            now = self._timestamp()
            if budget is None:
                connection.execute(
                    insert(self.monthly_budgets).values(
                        month_key=month_key,
                        budget_micro_usd=budget_limit,
                        spent_micro_usd=0,
                        reserved_micro_usd=0,
                        updated_at=now,
                    )
                )
            if user_quota is None:
                connection.execute(
                    insert(self.user_quotas).values(
                        month_key=month_key,
                        user_id=user_id,
                        request_limit=user_limit,
                        settled_requests=0,
                        reserved_requests=0,
                        updated_at=now,
                    )
                )
            elif effective_user_limit > int(user_quota["request_limit"]):
                connection.execute(
                    update(self.user_quotas)
                    .where(
                        and_(
                            self.user_quotas.c.month_key == month_key,
                            self.user_quotas.c.user_id == user_id,
                        )
                    )
                    .values(request_limit=effective_user_limit, updated_at=now)
                )
            connection.execute(
                update(self.monthly_budgets)
                .where(self.monthly_budgets.c.month_key == month_key)
                .values(
                    reserved_micro_usd=self.monthly_budgets.c.reserved_micro_usd + amount,
                    updated_at=now,
                )
            )
            connection.execute(
                update(self.user_quotas)
                .where(
                    and_(
                        self.user_quotas.c.month_key == month_key,
                        self.user_quotas.c.user_id == user_id,
                    )
                )
                .values(
                    reserved_requests=self.user_quotas.c.reserved_requests + 1,
                    updated_at=now,
                )
            )
            connection.execute(
                insert(self.requests).values(
                    request_id=request_id,
                    month_key=month_key,
                    user_id=user_id,
                    reserved_micro_usd=amount,
                    status="reserved",
                    created_at=now,
                    updated_at=now,
                )
            )
            return {"allowed": True, "reason": "reserved"}

    def settle(self, request_id, actual_micro_usd, input_tokens, output_tokens):
        """Replace a reservation with actual usage, at most its reserved cost."""
        request_id = self._request_id(request_id)
        actual = self._integer("actual_micro_usd", actual_micro_usd, minimum=0)
        input_count = self._integer("input_tokens", input_tokens, minimum=0)
        output_count = self._integer("output_tokens", output_tokens, minimum=0)

        with self._locked_transaction() as connection:
            request = connection.execute(
                select(self.requests).where(self.requests.c.request_id == request_id)
            ).mappings().first()
            if request is None:
                return {"settled": False, "reason": "not_found"}
            if request["status"] == "settled":
                if (
                    int(request["actual_micro_usd"]) != actual
                    or int(request["input_tokens"]) != input_count
                    or int(request["output_tokens"]) != output_count
                ):
                    raise ValueError("request_id already settled with different usage")
                return {"settled": True, "reason": "already_settled"}
            if request["status"] != "reserved":
                return {"settled": False, "reason": "already_released"}

            reserved = int(request["reserved_micro_usd"])
            if actual > reserved:
                raise ValueError("actual_micro_usd exceeds the reservation")

            now = self._timestamp()
            month_key = request["month_key"]
            user_id = int(request["user_id"])
            connection.execute(
                update(self.monthly_budgets)
                .where(self.monthly_budgets.c.month_key == month_key)
                .values(
                    spent_micro_usd=self.monthly_budgets.c.spent_micro_usd + actual,
                    reserved_micro_usd=self.monthly_budgets.c.reserved_micro_usd - reserved,
                    updated_at=now,
                )
            )
            connection.execute(
                update(self.user_quotas)
                .where(
                    and_(
                        self.user_quotas.c.month_key == month_key,
                        self.user_quotas.c.user_id == user_id,
                    )
                )
                .values(
                    settled_requests=self.user_quotas.c.settled_requests + 1,
                    reserved_requests=self.user_quotas.c.reserved_requests - 1,
                    updated_at=now,
                )
            )
            connection.execute(
                update(self.requests)
                .where(self.requests.c.request_id == request_id)
                .values(
                    actual_micro_usd=actual,
                    input_tokens=input_count,
                    output_tokens=output_count,
                    status="settled",
                    updated_at=now,
                )
            )
            return {"settled": True, "reason": "settled"}

    def release(self, request_id):
        """Free a pending reservation after a failed or cancelled API call."""
        request_id = self._request_id(request_id)
        with self._locked_transaction() as connection:
            request = connection.execute(
                select(self.requests).where(self.requests.c.request_id == request_id)
            ).mappings().first()
            if request is None:
                return {"released": False, "reason": "not_found"}
            if request["status"] == "released":
                return {"released": True, "reason": "already_released"}
            if request["status"] == "settled":
                return {"released": False, "reason": "already_settled"}

            now = self._timestamp()
            connection.execute(
                update(self.monthly_budgets)
                .where(self.monthly_budgets.c.month_key == request["month_key"])
                .values(
                    reserved_micro_usd=(
                        self.monthly_budgets.c.reserved_micro_usd
                        - int(request["reserved_micro_usd"])
                    ),
                    updated_at=now,
                )
            )
            connection.execute(
                update(self.user_quotas)
                .where(
                    and_(
                        self.user_quotas.c.month_key == request["month_key"],
                        self.user_quotas.c.user_id == int(request["user_id"]),
                    )
                )
                .values(
                    reserved_requests=self.user_quotas.c.reserved_requests - 1,
                    updated_at=now,
                )
            )
            connection.execute(
                update(self.requests)
                .where(self.requests.c.request_id == request_id)
                .values(status="released", updated_at=now)
            )
            return {"released": True, "reason": "released"}
