"""Metered online answers for stable, general accounting concepts."""

import json
import math
import re

from openai import OpenAI

from ai_engine import AIEngine

MODEL = "gpt-6-luna"
MAX_OUTPUT_TOKENS = 400
MAX_PROMPT_BYTES = 6000
RESERVATION_MICRO_USD = 10_000


def _prompt(question):
    if not AIEngine.is_general_accounting_eligible(question):
        return ""
    prompt = (
        "تو مدرس حسابداری هستی. فقط مفهوم عمومی و ثابت حسابداری را کوتاه و "
        "دقیق به فارسی توضیح بده. درباره مدریک، مسیر نرم افزار، قانون، مالیات، "
        "نرخ و مهلت روز حدس نزن. اگر مطمئن نیستی answer را خالی بگذار. "
        "فقط JSON با کلیدهای answer و confidence (عدد ۰ تا ۱) برگردان.\n"
        f"سؤال: {question.strip()}"
    )
    return prompt if len(prompt.encode("utf-8")) <= MAX_PROMPT_BYTES else ""


def estimate_max_cost(question):
    return RESERVATION_MICRO_USD if _prompt(question) else 0


def actual_cost(input_tokens, output_tokens):
    """At $0.10 input and $0.50 output per million tokens."""
    return math.ceil(max(0, int(input_tokens)) * 0.10 + max(0, int(output_tokens)) * 0.50)


def generate_online_accounting_answer(question, api_key, model=MODEL, client=None):
    """Caller reserves before use; usage is returned even for invalid answers."""
    prompt = _prompt(question)
    empty = {"answer": "", "confidence": 0.0, "input_tokens": 0,
             "output_tokens": 0, "actual_micro_usd": 0, "usage_missing": False}
    if not prompt:
        return empty
    if model != MODEL:
        raise ValueError("Unpriced online model")
    if not api_key and client is None:
        raise ValueError("OpenAI API key is missing")
    api = client or OpenAI(api_key=api_key, timeout=25, max_retries=0)
    response = api.responses.create(
        model=model, input=prompt, max_output_tokens=MAX_OUTPUT_TOKENS,
        reasoning={"effort": "none"}, store=False,
    )
    usage = getattr(response, "usage", None)
    if usage is None:
        return {**empty, "actual_micro_usd": RESERVATION_MICRO_USD,
                "usage_missing": True}
    input_tokens = int(getattr(usage, "input_tokens", 0) or 0)
    output_tokens = int(getattr(usage, "output_tokens", 0) or 0)
    cost = actual_cost(input_tokens, output_tokens)
    if cost > RESERVATION_MICRO_USD:
        raise ValueError("Online answer exceeded reserved cost")
    answer, confidence = "", 0.0
    try:
        value = json.loads(str(getattr(response, "output_text", "") or "").strip())
        if isinstance(value, dict):
            answer = str(value.get("answer") or "").strip()[:1200]
            confidence = max(0.0, min(1.0, float(value.get("confidence") or 0)))
    except (ValueError, TypeError, json.JSONDecodeError):
        pass
    if any(term in answer for term in ("مدریک", "سامانه", "مودیان", "نرخ مالیات", "بخشنامه", "از منوی")) or re.search(r"\b(?:13|14)\d{2}\b", answer):
        answer, confidence = "", 0.0
    return {"answer": answer, "confidence": confidence,
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "actual_micro_usd": cost, "usage_missing": False}
