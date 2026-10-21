from abc import ABC, abstractmethod
from typing import Any, Dict


class PaymentProvider(ABC):
    """Provider boundary for a future Iranian payment gateway integration."""

    @property
    @abstractmethod
    def enabled(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def create_payment(self, order: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def verify_payment(self, callback_data: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError


class UnavailablePaymentProvider(PaymentProvider):
    @property
    def enabled(self) -> bool:
        return False

    def create_payment(self, order: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError("درگاه پرداخت هنوز پیکربندی نشده است.")

    def verify_payment(self, callback_data: Dict[str, Any]) -> Dict[str, Any]:
        raise RuntimeError("درگاه پرداخت هنوز پیکربندی نشده است.")


payment_provider = UnavailablePaymentProvider()

