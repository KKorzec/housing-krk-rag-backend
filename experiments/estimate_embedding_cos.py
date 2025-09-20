import tiktoken
from __future__ import annotations
from typing import List, Dict, Any
from .pricing import EMBED_PRICES


def _estimate_tokens_offline(texts: List[str]) -> int:
    total_chars = sum(len((t or "")) for t in texts)
    return max(1, int(total_chars / 4))


def estimate_cost_for_texts(texts: List[str], embed_model: str = "text-embedding-3-small") -> Dict[str, Any]:
    total_tokens = 0
    try:
        try:
            enc = tiktoken.encoding_for_model("gpt-4o-mini")
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
        total_tokens = sum(len(enc.encode(t or "")) for t in texts)
    except Exception:
        total_tokens = _estimate_tokens_offline(texts)

    dollars = (total_tokens / 1_000_000) * EMBED_PRICES.get(embed_model, 0.02)
    return {"total_tokens": int(total_tokens), "cost_usd": float(dollars)}


if __name__ == "__main__":
    ex = ["Opis mieszkania 1 ...", "Opis mieszkania 2 ..."]
    print(estimate_cost_for_texts(ex))
