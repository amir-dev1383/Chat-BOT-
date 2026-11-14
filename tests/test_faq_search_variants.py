import unittest
from unittest.mock import patch

from faq_vector_engine import FAQVectorEngine


MANUAL_ALIAS = "ثبت سند حسابداری دستی چگونه است؟"


class EntityEmbeddingAI:
    """Keep each document type separate without depending on Ollama."""

    def create_embeddings(self, texts):
        embeddings = []
        for text in texts:
            if "انبار" in text:
                embeddings.append([1.0, 0.0, 0.0])
            elif "فروش" in text:
                embeddings.append([0.0, 1.0, 0.0])
            elif "حسابداری دستی" in text:
                embeddings.append([0.0, 0.0, 1.0])
            else:
                embeddings.append([0.0, 0.0, 0.0])
        return embeddings


class FAQSearchVariantTests(unittest.TestCase):
    def test_modian_spelling_is_equivalent_for_exact_search(self):
        self.assertEqual(
            FAQVectorEngine.normalize_question("سامانه مؤدیان"),
            FAQVectorEngine.normalize_question("سامانه مودیان"),
        )

    def setUp(self):
        self.retriever = FAQVectorEngine(engine=None, ai=EntityEmbeddingAI())
        self.retriever.minimum_score = 0.43
        self.sources = [
            {
                "source_id": "faq:manual",
                "title": "سند حسابداری دستی از چه مسیری ثبت می شود؟",
                "category": "حسابداری",
                "keywords": "",
                "_embedding": [0.0, 0.0, 1.0],
            },
            {
                "source_id": "faq:warehouse",
                "title": "چطور سند انبار ثبت کنم؟",
                "category": "انبار",
                "keywords": "",
                "_embedding": [1.0, 0.0, 0.0],
            },
            {
                "source_id": "faq:sales",
                "title": "چطور سند فروش ثبت کنم؟",
                "category": "فروش",
                "keywords": "",
                "_embedding": [0.0, 1.0, 0.0],
            },
        ]

    def _top_source(self, question):
        with patch.object(self.retriever, "load_sources", return_value=self.sources):
            return self.retriever.find_matches(question, limit=1)[0]["source_id"]

    def test_generic_manual_sanad_still_uses_manual_alias(self):
        question = "میخوام سند بزنم چیکار کنم"
        self.assertIn(MANUAL_ALIAS, FAQVectorEngine._search_variants(question))
        self.assertEqual(self._top_source(question), "faq:manual")

    def test_warehouse_sanad_does_not_become_manual_accounting(self):
        question = "میخوام سند انبار بزنم چیکار کنم"
        self.assertNotIn(MANUAL_ALIAS, FAQVectorEngine._search_variants(question))
        self.assertEqual(self._top_source(question), "faq:warehouse")

    def test_sales_sanad_does_not_become_manual_accounting(self):
        question = "سند فروش رو چطور بزنم"
        self.assertNotIn(MANUAL_ALIAS, FAQVectorEngine._search_variants(question))
        self.assertEqual(self._top_source(question), "faq:sales")


if __name__ == "__main__":
    unittest.main()
