from __future__ import annotations
import os, time, random
from typing import List, Dict, Any
from openai import OpenAI, OpenAIError
from .pricing import PRICES

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

API_KEY = (
    os.getenv("OPENAI_API_KEY")
    or os.getenv("OPENAI_APIKEY")
    or os.getenv("OPENAI_TOKEN")
)
BASE_URL = os.getenv("OPENAI_BASE_URL")

if not API_KEY:
    raise OpenAIError(
        "Błąd OpenAI."
    )

client = OpenAI(api_key=API_KEY, base_url=BASE_URL) if BASE_URL else OpenAI(api_key=API_KEY)


def _sleep_backoff(attempt: int):
    base = 0.5 * (2 ** attempt)
    time.sleep(base + random.uniform(0, 0.2))


MODELS_NO_TEMPERATURE = {
    "gpt-5-mini",
    "gpt-5",
}


def call_llm(model: str,
             messages: List[Dict[str, str]],
             *,
             temperature: float | None = None,
             max_retries: int = 3,
             timeout_s: float = 60.0) -> Dict[str, Any]:

    last_err = None
    omit_temperature = (model in MODELS_NO_TEMPERATURE) or (temperature is None)

    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            kwargs: Dict[str, Any] = {"model": model, "messages": messages, "timeout": timeout_s}
            if not omit_temperature:
                kwargs["temperature"] = float(temperature)

            resp = client.chat.completions.create(**kwargs)
            t1 = time.perf_counter()

            usage = getattr(resp, "usage", None)
            if hasattr(usage, "prompt_tokens"):
                prompt_tokens = usage.prompt_tokens
                completion_tokens = usage.completion_tokens
            else:
                prompt_tokens = (usage or {}).get("prompt_tokens", 0)
                completion_tokens = (usage or {}).get("completion_tokens", 0)
            price = PRICES.get(model, PRICES.get("gpt-4o-mini", {"in": 0.6, "out": 2.4}))
            cost_in  = (prompt_tokens   / 1_000_000) * price["in"]
            cost_out = (completion_tokens / 1_000_000) * price["out"]
            total_cost = cost_in + cost_out
            return {
                "text": resp.choices[0].message.content if resp.choices else "",
                "prompt_tokens": int(prompt_tokens or 0),
                "completion_tokens": int(completion_tokens or 0),
                "latency_s": t1 - t0,
                "cost_usd": float(total_cost),
            }
        except Exception as e:
            msg = str(e).lower()
            if ("unsupported" in msg or "unsupported_value" in msg) and "temperature" in msg:
                omit_temperature = True
                _sleep_backoff(attempt)
                continue
            last_err = e
            if attempt + 1 == max_retries:
                raise
            _sleep_backoff(attempt)
    raise last_err
