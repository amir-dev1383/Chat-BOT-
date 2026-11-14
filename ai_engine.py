import json
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, List, Optional
from urllib import request as urllib_request

from dotenv import load_dotenv


load_dotenv()


_online_access_allowed = ContextVar("online_access_allowed", default=False)


class AIEngine:
    """Lazy, validated access to the language and embedding models."""

    def __init__(self) -> None:
        self.response_model = os.getenv("OPENAI_RESPONSE_MODEL", "gpt-5.6-luna")
        self.ollama_model = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
        self.ollama_base_url = os.getenv(
            "OLLAMA_BASE_URL",
            "http://127.0.0.1:11434/v1",
        ).rstrip("/")
        self.embedding_model_name = os.getenv(
            "EMBEDDING_MODEL",
            "paraphrase-multilingual-MiniLM-L12-v2",
        )
        self.timeout_seconds = float(os.getenv("OPENAI_TIMEOUT_SECONDS", "30"))
        self.ollama_timeout_seconds = float(
            os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")
        )
        self.ollama_max_output_tokens = int(
            os.getenv("OLLAMA_MAX_OUTPUT_TOKENS", "800")
        )
        self.ollama_num_ctx = int(os.getenv("OLLAMA_NUM_CTX", "2048"))
        self.retry_cooldown_seconds = int(
            os.getenv("OPENAI_RETRY_COOLDOWN_SECONDS", "60")
        )
        self._openai_client = None
        self._ollama_client = None
        self._embedding_model = None
        self._provider_unavailable_until = {
            "openai": 0.0,
            "ollama": 0.0,
        }

    @staticmethod
    def _env_flag(name: str, default: bool = False) -> bool:
        value = os.getenv(name)
        if value is None:
            return default
        return value.strip().lower() in {"1", "true", "yes", "on"}

    @property
    def active_provider(self) -> str:
        """Select paid OpenAI only when authorized; otherwise use free local AI."""
        mode = os.getenv("AI_MODE", "offline").strip().lower()
        paid_openai_allowed = (
            _online_access_allowed.get()
            and mode in {"online", "auto"}
            and bool(os.getenv("OPENAI_API_KEY", "").strip())
        )
        if paid_openai_allowed:
            return "openai"

        local_ollama_allowed = (
            mode in {"local", "auto"}
            and self._env_flag("OLLAMA_ENABLED", default=True)
            and bool(self.ollama_model)
        )
        if local_ollama_allowed:
            return "ollama"

        return ""

    @property
    def enabled(self) -> bool:
        return bool(self.active_provider)

    @contextmanager
    def online_access(self, allowed: bool):
        token = _online_access_allowed.set(bool(allowed))
        try:
            yield
        finally:
            _online_access_allowed.reset(token)

    def _get_client(self, provider: Optional[str] = None):
        provider_name = provider or self.active_provider
        if not provider_name:
            return None
        if time.monotonic() < self._provider_unavailable_until.get(
            provider_name,
            0.0,
        ):
            return None

        from openai import OpenAI

        if provider_name == "openai" and self._openai_client is None:
            self._openai_client = OpenAI(
                api_key=os.getenv("OPENAI_API_KEY"),
                timeout=self.timeout_seconds,
            )
        if provider_name == "ollama" and self._ollama_client is None:
            self._ollama_client = OpenAI(
                base_url=self.ollama_base_url,
                api_key="ollama-local",
                timeout=self.ollama_timeout_seconds,
            )

        if provider_name == "openai":
            return self._openai_client
        if provider_name == "ollama":
            return self._ollama_client
        return None

    def _get_embedding_model(self):
        if self._embedding_model is None:
            from sentence_transformers import SentenceTransformer

            self._embedding_model = SentenceTransformer(self.embedding_model_name)
        return self._embedding_model

    @staticmethod
    def _parse_json_object(value: str) -> Optional[Dict[str, Any]]:
        text_value = str(value or "").strip()
        if not text_value:
            return None

        text_value = re.sub(r"^\x60\x60\x60(?:json)?\s*", "", text_value, flags=re.IGNORECASE)
        text_value = re.sub(r"\s*\x60\x60\x60$", "", text_value)
        try:
            parsed = json.loads(text_value)
            return parsed if isinstance(parsed, dict) else None
        except (TypeError, ValueError, json.JSONDecodeError):
            pass

        start = text_value.find("{")
        end = text_value.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            parsed = json.loads(text_value[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except (TypeError, ValueError, json.JSONDecodeError):
            return None

    def _complete(self, prompt: str) -> str:
        provider = self.active_provider
        if provider == "ollama":
            return self._complete_ollama(prompt)

        client = self._get_client(provider)
        if client is None:
            return ""
        model = self.response_model
        try:
            response = client.responses.create(model=model, input=prompt)
        except Exception:
            self._provider_unavailable_until[provider] = (
                time.monotonic() + self.retry_cooldown_seconds
            )
            raise
        return str(response.output_text or "").strip()

    def _complete_ollama(self, prompt: str) -> str:
        """Use Ollama's native API so thinking can be disabled reliably."""
        base_url = self.ollama_base_url
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        payload = json.dumps(
            {
                "model": self.ollama_model,
                "prompt": prompt,
                "stream": False,
                "think": False,
                "options": {
                    "num_ctx": self.ollama_num_ctx,
                    "num_predict": self.ollama_max_output_tokens,
                    "temperature": 0.0,
                },
            }
        ).encode("utf-8")
        request = urllib_request.Request(
            f"{base_url}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib_request.urlopen(
                request,
                timeout=self.ollama_timeout_seconds,
            ) as response:
                result = json.loads(response.read().decode("utf-8"))
        except Exception:
            self._provider_unavailable_until["ollama"] = (
                time.monotonic() + self.retry_cooldown_seconds
            )
            raise
        return str(result.get("response") or "").strip()

    def create_embeddings(self, texts: List[str]) -> List[Any]:
        clean_texts = [str(item or "").strip() for item in texts]
        if not clean_texts:
            return []
        embeddings = self._get_embedding_model().encode(
            clean_texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return list(embeddings)

    def create_embedding(self, text: str):
        embeddings = self.create_embeddings([text])
        return embeddings[0] if embeddings else []

    def similarity(self, question1: str, question2: str) -> float:
        from sklearn.metrics.pairwise import cosine_similarity

        emb1, emb2 = self.create_embeddings([question1, question2])
        return float(cosine_similarity([emb1], [emb2])[0][0])

    def analyze_question(self, question: str, category: Optional[str] = None):
        return {
            "question": question,
            "category": category,
            "intent": None,
            "confidence": 0,
            "use_ai": False,
        }

    def should_use_ai(self, confidence: float) -> bool:
        return confidence < 60

    def rewrite_question(self, question: str) -> Dict[str, Any]:
        fallback = {
            "rewritten_question": question,
            "intent": None,
            "confidence": 0.0,
        }
        if not self.enabled:
            return fallback
        prompt = f"""
تو فقط باید سؤال کاربر را برای جستجو در پایگاه دانش مدریک بازنویسی کنی.
- جواب سؤال را نده و چیزی حدس نزن.
- فقط منظور سؤال را شفاف و رسمی کن.
- اگر سؤال مبهم است، همان ابهام را حفظ کن.
- اصطلاحات اصلی کاربر را حذف نکن.

سؤال کاربر:
{question}

فقط JSON برگردان:
{{"rewritten_question":"...","intent":"...","confidence":0.0}}
"""
        try:
            result = self._parse_json_object(self._complete(prompt)) or {}
        except Exception:
            return fallback
        rewritten = str(result.get("rewritten_question") or question).strip()
        return {
            "rewritten_question": rewritten or question,
            "intent": result.get("intent"),
            "confidence": self._safe_float(result.get("confidence")),
        }

    def select_best_faq(
        self,
        original_question: str,
        candidates: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        fallback = {
            "selected_id": None,
            "confidence": 0.0,
            "reason": "ai_unavailable",
        }
        if not self.enabled or not candidates:
            return fallback
        candidate_text = "\n".join(
            f'ID: {item.get("id", item.get("source_id"))} | '
            f'QUESTION: {item.get("question", item.get("title", ""))}'
            for item in candidates
        )
        prompt = f"""
وظیفه تو فقط انتخاب نزدیک‌ترین مورد از فهرست دانش مدریک است.
سؤال واقعی کاربر:
{original_question}

موارد پیشنهادی:
{candidate_text}

- جواب فنی تولید نکن و مورد جدید نساز.
- فقط یکی از IDهای داده‌شده را انتخاب کن.
- فقط معنی صریح سؤال کاربر را با متن QUESTION مقایسه کن؛ هدف تازه، نتیجه احتمالی یا راه مفیدتری برای کاربر حدس نزن.
- موضوع اصلی، موجودیت، کار موردنظر و وضعیت سؤال باید با گزینه انتخابی یکی باشد.
- شباهت کلمات عمومی مانند «ارسال»، «ثبت» و «چه باید کرد» به‌تنهایی کافی نیست.
- «ارسال انجام نمی‌شود»، «رد شده»، «دوبار ارسال شده» و «دیر ارسال شده» وضعیت‌های متفاوت‌اند.
- «نرفته/ارسال نشده/ارسال نمی‌شود» فقط با QUESTION مربوط به مشکل ارسال هم‌معنی است، نه با QUESTION مربوط به تشخیص ثبت‌شدن.
- «چطور بفهمم ثبت شده؟» فقط با QUESTION مربوط به بررسی وضعیت ثبت هم‌معنی است، نه با مشکل ارسال.
- وقتی خودِ مشکل دقیقاً یکی است، «راه‌حل چیست؟»، «چه کنم؟» و «چه مواردی را بررسی کنم؟» یک نیاز اطلاعاتی محسوب می‌شوند.
- اگر سؤال درباره محصول یا موضوع دیگری است selected_id را null بگذار.
- اگر ارتباط مستقیم و قابل دفاع نیست selected_id را null و confidence را صفر بگذار.

فقط JSON برگردان:
{{"selected_id":null,"confidence":0.0,"reason":"..."}}
"""
        try:
            result = self._parse_json_object(self._complete(prompt)) or {}
        except Exception:
            return fallback
        return {
            "selected_id": result.get("selected_id"),
            "confidence": self._safe_float(result.get("confidence")),
            "reason": str(result.get("reason") or ""),
        }

    def decompose_question(self, question: str, max_parts: int = 4) -> List[str]:
        clean_question = str(question or "").strip()
        if not clean_question:
            return []
        # Keep decomposition deterministic. A language model can add questions
        # the customer never asked and retrieve unrelated knowledge.
        return self._decompose_offline(clean_question, max_parts)

    def compose_grounded_answer(
        self,
        question: str,
        subquestions: List[str],
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not evidence:
            return self._empty_composition(subquestions)
        if not self.enabled:
            return self._compose_from_evidence(question, subquestions, evidence)

        evidence_text = "\n\n".join(
            (
                f'SOURCE_ID: {item.get("source_id")}\n'
                f'TITLE: {item.get("title", "")}\n'
                f'CATEGORY: {item.get("category", "")}\n'
                f'CONTENT:\n{str(item.get("content") or "")[:6000]}'
            )
            for item in evidence
        )
        parts_text = "\n".join(f"- {item}" for item in subquestions)
        prompt = f"""
تو دستیار پشتیبانی مدریک هستی. فقط با شواهد زیر پاسخ بده.

سؤال اصلی:
{question}

بخش‌های سؤال:
{parts_text}

شواهد تأییدشده:
{evidence_text}

- هیچ اطلاعات، مسیر، عدد یا راه‌حلی خارج از شواهد اضافه نکن.
- بخش‌های قابل پاسخ را یک پاسخ منسجم و مرحله‌ای کن.
- بخش بدون شاهد را در unanswered_parts بگذار و حدس نزن.
- used_source_ids فقط باید شامل SOURCE_IDهای بالا باشد.
- شناسه‌های داخلی SOURCE_ID، faq و doc را هرگز داخل متن answer ننویس.
- داخل answer از کاربر سؤال جدید یا سؤال تکمیلی نپرس؛ فقط به همان سؤال اصلی پاسخ بده.
- متن سؤال‌های شواهد را به انتهای answer اضافه نکن.
- اگر هیچ بخش قابل پاسخ نیست answer را خالی و confidence را صفر کن.

فقط JSON برگردان:
{{"answer":"...","used_source_ids":["faq:1"],"answered_parts":["..."],"unanswered_parts":["..."],"confidence":0.0}}
"""
        try:
            result = self._parse_json_object(self._complete(prompt)) or {}
        except Exception:
            return self._compose_from_evidence(question, subquestions, evidence)
        composition = {
            "answer": str(result.get("answer") or "").strip(),
            "used_source_ids": self._unique_strings(
                result.get("used_source_ids") or [], 20
            ),
            "answered_parts": self._unique_strings(
                result.get("answered_parts") or [], 20
            ),
            "unanswered_parts": self._unique_strings(
                result.get("unanswered_parts") or [], 20
            ),
            "confidence": self._safe_float(result.get("confidence")),
        }
        if not composition["answer"] or not composition["used_source_ids"]:
            return self._compose_from_evidence(question, subquestions, evidence)
        return composition

    def route_message(
        self,
        message: str,
        previous_question: str = "",
        previous_answer: str = "",
    ) -> Dict[str, Any]:
        fallback = self._route_message_offline(message, previous_answer)
        if not self.enabled:
            return fallback
        prompt = f"""
تو Router چت‌بات پشتیبانی مدریک هستی و فقط نوع پیام را تشخیص می‌دهی.

نوع پیام فقط یکی از این‌هاست:
- smalltalk: سلام، احوالپرسی، تشکر یا خداحافظی.
- product_question: سؤال درباره امکانات، خطاها، ماژول‌ها و محصولات مدریک.
- general_accounting: سؤال آموزشی درباره مفاهیم ثابت و عمومی حسابداری که مسیر نرم‌افزار مدریک یا قانون و نرخ روز را نمی‌خواهد.
- support_request: درخواست تیکت/انسان، دریافت‌نکردن پاسخ، یا حل‌نشدن مشکل پس از راه‌حل.
- clarification_request: کاربر پاسخ قبلی یا بخش مشخصی از آن را نفهمیده و توضیح ساده‌تر می‌خواهد. فقط با وجود پاسخ قبلی.
- unclear: هدف پیام واقعاً قابل تشخیص نیست.
- out_of_scope: سؤال نامرتبط با مدریک و پشتیبانی نرم‌افزار.

گفتن «قسمت ثبت سند را نفهمیدم» یا ادامه‌دادن درباره بخشی از پاسخ قبلی clarification_request است.
شرح یک خطای جدید product_question است. درخواست توضیح مجدد support_request نیست.
«حساب دریافتنی چیست؟» و «تفاوت دریافتنی و پرداختنی چیست؟» general_accounting هستند.
«در مدریک حساب دریافتنی را از کدام منو ثبت کنم؟» product_question است.

سؤال قبلی: {previous_question or "وجود ندارد"}
پاسخ قبلی: {previous_answer or "وجود ندارد"}
پیام جدید: {message}

فقط یک JSON با کلیدهای type و confidence برگردان. type باید دقیقاً یکی از نوع‌های بالا باشد.
"""
        try:
            result = self._parse_json_object(self._complete(prompt)) or {}
        except Exception:
            return fallback
        allowed_types = {
            "smalltalk",
            "product_question",
            "general_accounting",
            "support_request",
            "clarification_request",
            "unclear",
            "out_of_scope",
        }
        message_type = str(result.get("type") or "")
        if message_type not in allowed_types:
            return fallback
        return {
            "type": message_type,
            "confidence": self._safe_float(result.get("confidence")),
        }

    @staticmethod
    def is_general_accounting_eligible(question: str) -> bool:
        """Exclude product procedures and time-sensitive rules before model use."""
        normalized = str(question or "").strip().lower().replace("\u200c", " ")
        if not normalized:
            return False
        ascii_digits = normalized.translate(
            str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")
        )
        if re.search(r"\b(?:13|14)\d{2}\b", ascii_digits):
            return False
        blocked_topics = (
            "مدریک", "نرم افزار", "نرم‌افزار", "سامانه", "مودیان",
            "برنامه", "سیستم", "ماژول", "منو", "دکمه", "پنل", "خطا",
            "ارور", "مالیات", "بخشنامه", "قانون", "نرخ", "مهلت",
            "صورتحساب الکترونیکی",
        )
        if any(topic in normalized for topic in blocked_topics):
            return False
        stable_concepts = (
            "حسابداری", "حساب دریافتنی", "حساب پرداختنی",
            "دریافتنی", "پرداختنی", "دارایی",
            "بدهی", "سرمایه", "درآمد", "هزینه", "سود", "زیان",
            "بدهکار", "بستانکار", "ترازنامه", "استهلاک", "صورت مالی",
            "صورت سود", "ذخیره", "پیش پرداخت", "پیش دریافت",
        )
        return any(concept in normalized for concept in stable_concepts)

    def generate_general_accounting_reply(self, question: str) -> Dict[str, Any]:
        """Answer stable accounting concepts without inventing Medrik behavior."""
        fallback = {"answer": "", "confidence": 0.0}
        if not self.enabled or not self._env_flag(
            "GENERAL_ACCOUNTING_AI_ENABLED",
            default=False,
        ):
            return fallback
        if not self.is_general_accounting_eligible(question):
            return fallback
        prompt = f"""
تو یک مدرس ارشد حسابداری هستی. فقط یک مفهوم عمومی و پایدار حسابداری را به فارسی ساده و دقیق توضیح بده.

سؤال:
{question}

- اگر سؤال درباره مسیر منو، قابلیت، تنظیمات یا خطای نرم‌افزار مدریک است پاسخ نده.
- اگر پاسخ به قانون، نرخ، مهلت یا بخشنامه روز وابسته است پاسخ قطعی نده.
- نام دکمه، مسیر نرم‌افزار، عدد یا قانون را حدس نزن.
- تعریف استاندارد حسابداری و ماهیت بدهکار/بستانکار را قبل از پاسخ در ذهن خود کنترل کن.
- اگر از درستی پاسخ مطمئن نیستی answer را خالی و confidence را صفر کن.
- پاسخ را کوتاه، آموزشی و روشن بنویس.
- اگر سؤال مناسب دانش عمومی حسابداری نیست answer را خالی و confidence را صفر کن.

فقط JSON برگردان:
{{"answer":"...","confidence":0.0}}
"""
        try:
            result = self._parse_json_object(self._complete(prompt)) or {}
        except Exception:
            return fallback
        return {
            "answer": str(result.get("answer") or "").strip(),
            "confidence": self._safe_float(result.get("confidence")),
        }

    def clarify_previous_answer(
        self,
        message: str,
        previous_question: str,
        previous_answer: str,
    ) -> str:
        normalized_message = str(message or "").strip().casefold().rstrip("؟?!.")
        if normalized_message in {
            "چطوری",
            "چجوری",
            "چطور",
            "چگونه",
            "یعنی چی",
            "منظورت چیه",
        }:
            return (
                "دقیقاً کدام بخش از پاسخ قبلی را می‌خواهید مرحله‌به‌مرحله "
                "توضیح بدهم؟ نام همان مرحله یا عبارت را بنویسید."
            )

        if not self.enabled:
            return (
                "برای توضیح دقیق‌تر، لطفاً نام بخش یا مرحله‌ای را که "
                "نامفهوم بوده بنویسید."
            )
        prompt = f"""
تو دستیار پشتیبانی مدریک هستی. کاربر توضیح ساده‌ترِ پاسخ قبلی را می‌خواهد.
سؤال قبلی: {previous_question}
پاسخ قبلی: {previous_answer}
پیام جدید: {message}

- فقط همان پاسخ و بخش مورد اشاره کاربر را ساده و مرحله‌ای توضیح بده.
- اطلاعات جدید تولید نکن و چیزی حدس نزن.
- لینک، شماره، مسیر منو و عددهای مهم را تغییر نده.
- اگر جزئیات در پاسخ قبلی وجود ندارد، صریح بگو اطلاعات بیشتری در پاسخ قبلی نیست.
- فهرست یا مرحله جدید نساز؛ حداکثر سه جمله کوتاه بنویس.
- در پایان بپرس آیا همان بخش روشن شد.
"""
        try:
            reply = self._complete(prompt)
        except Exception:
            reply = ""
        return reply or (
            "برای توضیح دقیق‌تر، لطفاً نام بخش یا مرحله‌ای را که "
            "نامفهوم بوده بنویسید."
        )

    def generate_support_clarifying_question(
        self,
        question: str,
        candidate_titles: Optional[List[str]] = None,
        clarification_round: int = 1,
    ) -> str:
        """Ask one deterministic detail without letting the model change topic."""
        normalized = str(question or "").strip().casefold()
        broad_medrik_phrases = (
            "درباره مدریک",
            "در رابطه با مدریک",
            "مدریک چیا میدونی",
            "مدریک چی میدونی",
            "مدریک چه میدانی",
            "مدریک چه می دانی",
            "معرفی مدریک",
        )
        if any(phrase in normalized for phrase in broad_medrik_phrases):
            fallback = (
                "دقیقاً درباره کدام بخش یا قابلیت مدریک اطلاعات می‌خواهید؟ "
                "نام بخش یا کاری را که می‌خواهید انجام دهید بنویسید."
            )
        elif "خطا" in normalized:
            fallback = (
                "لطفاً نام ماژول و متن دقیق خطایی را که می‌بینید بنویسید؛ "
                "همچنین بگویید خطا بعد از انجام کدام مرحله نمایش داده می‌شود."
            )
        elif any(word in normalized for word in ("باز نمی", "بالا نمی", "اجرا نمی")):
            if clarification_round >= 2:
                fallback = (
                    "مشکل قبل از ورود نمایش داده می‌شود یا بعد از ورود؟ "
                    "اگر بعد از ورود است، نام صفحه یا ماژولی را که باز می‌کنید بنویسید."
                )
            else:
                fallback = (
                    "برنامه اصلاً اجرا نمی‌شود یا بعد از ورود متوقف می‌شود؟ "
                    "اگر پیام خطایی نمایش داده می‌شود، متن دقیق آن را هم بنویسید."
                )
        elif "ثبت سند" in normalized:
            fallback = (
                "هنگام ثبت سند دقیقاً در کدام مرحله متوقف می‌شوید؟ "
                "اگر ذخیره انجام نمی‌شود یا خطایی می‌بینید، همان نتیجه را بنویسید."
            )
        else:
            fallback = (
                "دقیقاً بعد از انجام کدام مرحله مشکل رخ می‌دهد؟ "
                "اگر پیام خطایی می‌بینید، متن کامل آن را هم بنویسید."
            )
        return fallback

    def generate_smalltalk_reply(self, message: str) -> str:
        if not self.enabled:
            return "سلام، در خدمتم. چه سؤالی درباره مدریک دارید؟"
        prompt = f"""
تو دستیار پشتیبانی مدریک هستی. به پیام روزمره کاربر کوتاه و دوستانه پاسخ بده.
وارد پاسخ فنی نشو و بحث را طولانی نکن.
پیام کاربر:
{message}
"""
        try:
            reply = self._complete(prompt)
        except Exception:
            reply = ""
        return reply or "سلام، در خدمتم. چه کمکی از دستم برمیاد؟"

    @staticmethod
    def _safe_float(value: Any) -> float:
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return 0.0

    @staticmethod
    def _unique_strings(values: Any, limit: int) -> List[str]:
        if not isinstance(values, list):
            return []
        result: List[str] = []
        seen = set()
        for value in values:
            clean_value = str(value or "").strip()
            key = clean_value.casefold()
            if not clean_value or key in seen:
                continue
            result.append(clean_value)
            seen.add(key)
            if len(result) >= limit:
                break
        return result

    @staticmethod
    def _is_context_dependent_fragment(value: str) -> bool:
        tokens = set(re.findall(r"[\wآ-ی]+", str(value or "").casefold()))
        if not tokens:
            return True
        generic_tokens = {
            "راه",
            "حل",
            "راهکار",
            "چیست",
            "چیه",
            "چطور",
            "چگونه",
            "چجوری",
            "چه",
            "باید",
            "کرد",
            "کنم",
            "کنیم",
            "است",
            "میشه",
            "می‌شود",
            "شود",
        }
        return not (tokens - generic_tokens)

    @staticmethod
    def _empty_composition(subquestions: List[str]) -> Dict[str, Any]:
        return {
            "answer": "",
            "used_source_ids": [],
            "answered_parts": [],
            "unanswered_parts": subquestions,
            "confidence": 0.0,
        }

    @classmethod
    def _decompose_offline(cls, question: str, max_parts: int = 4) -> List[str]:
        clean_question = " ".join(str(question or "").strip().split()).strip(
            "؟?؛; "
        )
        if not clean_question:
            return []

        explicit_parts = cls._unique_strings(
            re.split(
                r"[؟?]+|\s*(?:؛|;)\s*|\s+(?:همچنین|بعلاوه|به علاوه)\s+",
                clean_question,
            ),
            max_parts,
        )
        merged_parts: List[str] = []
        for part in explicit_parts:
            if merged_parts and cls._is_context_dependent_fragment(part):
                merged_parts[-1] = f"{merged_parts[-1]}؛ {part}"
            else:
                merged_parts.append(part)
        explicit_parts = merged_parts
        if len(explicit_parts) > 1:
            return explicit_parts

        conjunction_parts = cls._unique_strings(
            re.split(r"\s+و\s+", clean_question),
            max_parts,
        )
        if not 2 <= len(conjunction_parts) <= max_parts:
            return [clean_question]

        action_pattern = re.compile(
            r"(چطور|چگونه|کجا|میشه|می‌شود|می شود|"
            r"کنم|کنیم|بزنم|ببینم|بگیرم|بدهم|بدم|"
            r"می‌کنم|میکنم|می‌خواهم|میخوام|خطا)"
        )
        leading_action_pattern = re.compile(
            r"^(ثبت|تعریف|ایجاد|حذف|ویرایش|ارسال|کنترل|مشاهده)\s"
        )
        actionable_count = sum(
            1
            for part in conjunction_parts
            if action_pattern.search(part) or leading_action_pattern.search(part)
        )
        if actionable_count < 2:
            return [clean_question]
        return conjunction_parts

    def _compose_from_evidence(
        self,
        question: str,
        subquestions: List[str],
        evidence: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        minimum_score = float(os.getenv("KNOWLEDGE_OFFLINE_MIN_SCORE", "0.68"))
        ranked = sorted(
            evidence,
            key=lambda item: self._safe_float(item.get("score")),
            reverse=True,
        )
        if not ranked:
            return self._empty_composition(subquestions)

        top_score = self._safe_float(ranked[0].get("score"))
        if top_score < minimum_score:
            return self._empty_composition(subquestions)

        best_for_query: Dict[str, Any] = {}
        for item in ranked:
            query_scores = dict(item.get("matched_query_scores") or {})
            for matched_query, query_score in query_scores.items():
                clean_query = str(matched_query or "").strip()
                score = self._safe_float(query_score)
                previous = best_for_query.get(clean_query)
                if (
                    clean_query
                    and score >= minimum_score
                    and (previous is None or score > previous[0])
                ):
                    best_for_query[clean_query] = (score, item)

        if best_for_query:
            selected = []
            selected_ids = set()
            for _score, item in sorted(
                best_for_query.values(),
                key=lambda value: value[0],
                reverse=True,
            ):
                source_id = str(item.get("source_id") or "")
                if not source_id or source_id in selected_ids:
                    continue
                selected.append(item)
                selected_ids.add(source_id)
                if len(selected) >= 4:
                    break
        else:
            selected = [
                item
                for item in ranked
                if self._safe_float(item.get("score")) >= minimum_score
                and self._safe_float(item.get("score")) >= top_score - 0.06
            ][:3]
        selected = [
            item
            for item in selected
            if str(item.get("content") or "").strip() and item.get("source_id")
        ]
        if not selected:
            return self._empty_composition(subquestions)

        if len(selected) == 1:
            answer = str(selected[0].get("content") or "").strip()
        else:
            sections = []
            for index, item in enumerate(selected, start=1):
                title = str(item.get("title") or f"بخش {index}").strip()
                content = str(item.get("content") or "").strip()
                sections.append(f"{index}. {title}\n{content}")
            answer = "\n\n".join(sections)

        covered_queries = set()
        for item in selected:
            query_scores = dict(item.get("matched_query_scores") or {})
            if not query_scores:
                matched_queries = item.get("matched_queries") or [
                    item.get("matched_query")
                ]
                query_scores = {
                    str(matched_query or ""): item.get("score")
                    for matched_query in matched_queries
                }
            for matched_query, query_score in query_scores.items():
                clean_query = str(matched_query or "").strip()
                if clean_query and self._safe_float(query_score) >= minimum_score:
                    covered_queries.add(clean_query)
        answered_parts = [
            part for part in subquestions if str(part).strip() in covered_queries
        ]
        unanswered_parts = [
            part for part in subquestions if str(part).strip() not in covered_queries
        ]
        if not answered_parts:
            answered_parts = subquestions or [question]
            unanswered_parts = []

        return {
            "answer": answer,
            "used_source_ids": [str(item["source_id"]) for item in selected],
            "answered_parts": answered_parts,
            "unanswered_parts": unanswered_parts,
            "confidence": min(
                self._safe_float(item.get("score"))
                for item in selected
            ),
        }

    @staticmethod
    def _route_message_offline(message: str, previous_answer: str) -> Dict[str, Any]:
        normalized = str(message or "").strip().casefold()
        support_words = ("تیکت", "پشتیبان", "حل نشد", "جواب نگرفتم", "پاسخ نگرفتم")
        clarification_words = (
            "نفهمید",
            "متوجه نشد",
            "منظورت",
            "ساده تر",
            "ساده‌تر",
            "کدوم قسمت",
        )
        smalltalk_words = ("سلام", "خداحافظ", "ممنون", "مرسی", "تشکر")
        capability_question = bool(re.search(r"پشتیبانی\s+می\s*کن", normalized.replace("\u200c", " ")))
        explicit_support = any(word in normalized for word in ("تیکت", "کارشناس", "زنگ", "تماس"))
        if any(word in normalized for word in support_words) and not (
            capability_question and not explicit_support
        ):
            message_type = "support_request"
        elif previous_answer and any(word in normalized for word in clarification_words):
            message_type = "clarification_request"
        elif any(word in normalized for word in smalltalk_words) and len(normalized.split()) <= 8:
            message_type = "smalltalk"
        elif AIEngine.is_general_accounting_eligible(message):
            message_type = "general_accounting"
        elif len(normalized) < 3:
            message_type = "unclear"
        else:
            message_type = "product_question"
        return {
            "type": message_type,
            "confidence": 0.75 if message_type == "general_accounting" else 0.55,
        }


ai_engine = AIEngine()
