import unittest

from commercial_service import (
    available_credit,
    can_reserve_credit,
    credit_exhausted_message,
)
from payment_provider import UnavailablePaymentProvider


class CommercialServiceTests(unittest.TestCase):
    def test_available_credit_excludes_reservations(self):
        self.assertEqual(available_credit(3000, 800), 2200)
        self.assertTrue(can_reserve_credit(3000, 800, 2200))
        self.assertFalse(can_reserve_credit(3000, 800, 2201))

    def test_exhausted_message_keeps_offline_support_available(self):
        message = credit_exhausted_message()
        self.assertIn("آفلاین", message)
        self.assertIn("021-91303360", message)

    def test_unconfigured_gateway_fails_closed(self):
        provider = UnavailablePaymentProvider()
        self.assertFalse(provider.enabled)
        with self.assertRaises(RuntimeError):
            provider.create_payment({"id": 1})


if __name__ == "__main__":
    unittest.main()
