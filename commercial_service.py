from typing import Any


def available_credit(balance: Any, reserved_balance: Any = 0) -> int:
    return max(0, int(balance or 0) - int(reserved_balance or 0))


def can_reserve_credit(
    balance: Any,
    reserved_balance: Any,
    requested_credit: Any,
) -> bool:
    requested = int(requested_credit or 0)
    return requested > 0 and available_credit(balance, reserved_balance) >= requested


def credit_exhausted_message(sales_phone: str = "021-91303360") -> str:
    return (
        "اعتبار استفاده از هوش مصنوعی آنلاین شما به پایان رسیده است.\n\n"
        "پاسخ گویی آفلاین از طریق پایگاه دانش همچنان فعال است. "
        "برای خرید اعتبار جدید لطفاً با بخش فروش مدریک تماس بگیرید.\n"
        f"تلفن: {sales_phone}"
    )

