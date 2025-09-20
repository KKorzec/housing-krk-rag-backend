import os
import re
import json
from typing import Any, Dict, List, Optional, Tuple, Union

import chromadb
from chromadb import PersistentClient
from dotenv import load_dotenv

import openai
from openai import OpenAIError, APIError, OpenAI

from query import system_message


load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI()

chroma_client = PersistentClient(path="chroma_storage")
collection = chroma_client.get_or_create_collection(name="flats")

with open("known_place_names.json", "r", encoding="utf-8") as f:
    known_names = json.load(f)
known_places_lower = {place.lower(): place for place in known_names}


def get_flats_collection():
    client_local = PersistentClient(path="chroma_storage")
    return client_local.get_or_create_collection(name="flats")


def get_chroma_client():
    return PersistentClient(path="chroma_storage")


ROOMS_MIN, ROOMS_MAX = 1, 3


def parse_rooms_from_text(text: str) -> List[int]:
    t = text.lower()
    rooms_dash = re.findall(r"\b(\d{1,2})\s*-\s*pokojowe\b", t)
    rooms_word = re.findall(r"\b(\d{1,2})\s*pokojowe?\b", t)
    rooms_plain = re.findall(r"\b(\d{1,2})\s*(?:pokój|pokoje|pokojowe|pokojowy)\b", t)
    found = set()
    for src in (rooms_dash, rooms_word, rooms_plain):
        for val in src:
            try:
                n = int(val)
                if ROOMS_MIN <= n <= ROOMS_MAX:
                    found.add(n)
            except ValueError:
                pass
    return sorted(found)


def parse_price_range_from_text(text: str) -> Tuple[Optional[float], Optional[float]]:
    t = text.lower().replace("złotych", "zł").replace("pln", "zł")
    m = re.search(r"\b(\d{3,6})\s*[–-]\s*(\d{3,6})\s*(?:zł|zl)?", t)
    if m:
        lo = float(m.group(1))
        hi = float(m.group(2))
        if lo <= hi:
            return lo, hi
    m = re.search(r"\bod\s*(\d{3,6})\s*do\s*(\d{3,6})\s*(?:zł|zl)?", t)
    if m:
        lo = float(m.group(1))
        hi = float(m.group(2))
        if lo <= hi:
            return lo, hi
    m = re.search(r"\bdo\s*(\d{3,6})\s*(?:zł|zl)?", t)
    if m:
        return None, float(m.group(1))
    m = re.search(r"\bod\s*(\d{3,6})\s*(?:zł|zl)?", t)
    if m:
        return float(m.group(1)), None
    return None, None


def extract_named_filters(prompt: str, criteria: Optional[List[str]] = None) -> Dict[str, Any]:
    filters: Dict[str, Any] = {}
    prompt_lower = prompt.lower()
    criteria = criteria or []

    category_keywords = {
        "Stop": ["przystanek", "przystanku", "dworzec", "pętla"],
        "Cinema": ["kino", "kina"],
        "Park": ["park", "ogród", "parku", "ogrodu"],
        "Fitness": ["siłownia", "fitness", "siłownii"],
        "Shop": ["biedronka", "lewiatan", "sklep", "lidl", "auchan", "żabka", "zabka"],
        "Restaurant": ["restauracja", "bar", "pizzeria", "restauracji", "baru", "pizzerii"],
    }

    for lower_place, original_name in known_places_lower.items():
        if not re.search(rf"\b{re.escape(lower_place)}\b", prompt_lower):
            continue
        for category, keywords in category_keywords.items():
            if any(kw in prompt_lower for kw in keywords):
                if f"distance_{category}" not in (criteria or []):
                    filters[f"distance_{category}_name"] = original_name
                break
    return filters


def _str_to_float_safe(x: str) -> Optional[float]:
    try:
        return float(x.strip())
    except Exception:
        return None


def normalize_filters(user_prompt: str, parsed: Dict[str, Any]) -> Dict[str, Any]:
    filters = parsed.setdefault("filters", {})

    def _ensure_list_of_str(d: Dict[str, Any], key: str):
        if key not in d or d[key] is None:
            d[key] = []
        elif isinstance(d[key], str):
            d[key] = [d[key]]
        elif isinstance(d[key], (int, float)):
            d[key] = [str(d[key])]
        elif isinstance(d[key], list):
            d[key] = [str(x) for x in d[key]]
        else:
            d[key] = [str(d[key])]

    rooms_from_text = parse_rooms_from_text(user_prompt)
    _ensure_list_of_str(filters, "rooms")
    if rooms_from_text:
        filters["rooms"] = [f"== {n}" for n in sorted(set(rooms_from_text))]

    lo, hi = parse_price_range_from_text(user_prompt)
    _ensure_list_of_str(filters, "price")
    if lo is not None and not any(str(c).strip().startswith(">=") for c in filters["price"]):
        filters["price"].append(f">= {int(lo)}")
    if hi is not None and not any(str(c).strip().startswith("<=") for c in filters["price"]):
        filters["price"].append(f"<= {int(hi)}")
    if not filters["price"]:
        filters.pop("price", None)
    if "rooms" in filters:
        vals: List[int] = []
        for cond in filters["rooms"]:
            m = re.match(r"==\s*(\d{1,2})$", str(cond).strip())
            if m:
                v = int(m.group(1))
                if ROOMS_MIN <= v <= ROOMS_MAX:
                    vals.append(v)
        if vals:
            filters["rooms"] = [f"== {v}" for v in sorted(set(vals))]
        else:
            filters.pop("rooms", None)
    named_filters = extract_named_filters(user_prompt, parsed.get("criteria", []))
    for k, v in named_filters.items():
        if k not in filters:
            filters[k] = v
    return parsed


async def process_user_query(messages: List[Dict[str, str]]):
    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[{"role": "system", "content": system_message}] + messages,
        )
        content = response.choices[0].message.content.strip()
        print("\nOdpowiedź LLM:\n", content)
        try:

            parsed = json.loads(content)
        except json.JSONDecodeError:
            match = re.search(r"{.*}", content, re.DOTALL)
            if match:
                parsed = json.loads(match.group())
            else:
                raise json.JSONDecodeError("Nie znaleziono poprawnego obiektu JSON", content, 0)
        user_prompt = messages[-1]["content"] if messages else ""
        if "methods" not in parsed and re.search(r"\b(porówn|topsis|vikor)\b", user_prompt.lower()):
            parsed["methods"] = ["topsis", "vikor"]
        parsed = normalize_filters(user_prompt, parsed)
        parsed.setdefault("distances", {})
        parsed.setdefault("criteria", [])
        return parsed
    except json.JSONDecodeError as e:
        print(f"Błąd parsowania JSON: {e}")
        print("Treść odpowiedzi:\n", content)
        return {}
    except (OpenAIError, APIError) as e:
        print(f"Błąd w komunikacji z API OpenAI: {e}")
        return {}


def generate_query_embedding(criteria, distances, filters, weights=None):
    prompt_parts: List[str] = []
    if criteria:
        for c in criteria:
            if not c.startswith("distance_"):
                continue
            label = c.replace("distance_", "").capitalize()
            distance = distances.get(c, None)
            weight = (weights or {}).get(c, 1.0)
            importance = "(bardzo ważne)" if weight > 0.7 else "(ważne)" if weight > 0.4 else ""
            nearby_name = filters.get(f"{c}_name")
            if distance is None or distance == 0:
                if nearby_name:
                    prompt_parts.append(f"Szukam mieszkania bardzo blisko miejsca: {nearby_name}. {importance}")
                else:
                    prompt_parts.append(f"Szukam mieszkania blisko kategorii: {label}. {importance}")
            else:
                if nearby_name:
                    prompt_parts.append(
                        f"Szukam mieszkania blisko miejsca: {nearby_name}, najlepiej do {distance} metrów. {importance}"
                    )
                else:
                    prompt_parts.append(
                        f"Szukam mieszkania blisko {label}, najlepiej do {distance} metrów. {importance}"
                    )
    if filters:
        pretty_filters: List[str] = []
        for key, conditions in filters.items():
            if key.endswith("_name"):
                continue
            conds = conditions if isinstance(conditions, list) else [conditions]
            if key == "rooms":
                values = []
                for cond in conds:
                    m = re.match(r"==\s*(\d+)$", str(cond).strip())
                    if m:
                        values.append(m.group(1))
                if values:
                    pretty_filters.append(f"{key} ∈ {{{', '.join(values)}}}")
                    continue
            pretty_filters.append(f"{key} " + " i ".join([str(c) for c in conds]))
        if pretty_filters:
            prompt_parts.append("Warunki: " + "; ".join(pretty_filters) + ".")
    full_prompt = " ".join(prompt_parts) or "Szukam mieszkania w dobrej lokalizacji."
    print(f"{full_prompt}")
    response = client.embeddings.create(model="text-embedding-3-small", input=full_prompt)
    return response.data[0].embedding


def _parse_condition(cond: str) -> Tuple[str, Union[float, str]]:
    s = cond.strip()
    for op in (">=", "<=", "=="):
        if s.startswith(op):
            val_str = s[len(op):].strip()
            val_num = _str_to_float_safe(val_str)
            return op, (val_num if val_num is not None else val_str)
    val_num = _str_to_float_safe(s)
    return "==", (val_num if val_num is not None else s)


def _passes_numeric(value: Any, op: str, rhs: Union[float, str]) -> bool:
    if value is None:
        return False
    try:
        v = float(value)
    except Exception:
        return False
    if isinstance(rhs, str):
        return False
    if op == ">=":
        return v >= rhs
    if op == "<=":
        return v <= rhs
    if op == "==":
        return v == rhs
    return False


def search_with_llm(criteria, distances, filters, weights=None, top_k=10):
    print("Wyszukiwanie semantyczne mieszkań w ChromaDB")
    print(f"Kryteria: {criteria}")
    print(f"Wagi: {weights}")
    print(f"Filtry: {filters}")
    print(f"Odległości: {distances}")

    query_embedding = generate_query_embedding(criteria, distances, filters, weights or {})
    where_clauses = []

    for key, condition in filters.items():
        if key.endswith("_name"):
            continue
        
        conds = condition if isinstance(condition, list) else [condition]

        if key == "rooms":
            vals_in: List[float] = []
            for cond in conds:
                op, rhs = _parse_condition(str(cond))
                if op == "==":
                    if isinstance(rhs, (int, float)):
                        if ROOMS_MIN <= int(rhs) <= ROOMS_MAX:
                            vals_in.append(float(rhs))
            if vals_in:
                where_clauses.append({key: {"$in": sorted(set(vals_in))}})
            continue
        
        for cond in conds:
            op, rhs = _parse_condition(str(cond))
            if isinstance(rhs, (int, float, float)) and op in (">=", "<=", "=="):
                if op == ">=":
                    where_clauses.append({key: {"$gte": float(rhs)}})
                elif op == "<=":
                    where_clauses.append({key: {"$lte": float(rhs)}})
                elif op == "==":
                    where_clauses.append({key: {"$eq": float(rhs)}})
            else:
                print(f"Nieobsługiwany warunek: {cond} dla pola {key}")

    for c in criteria:
        if c.startswith("distance_"):
            where_clauses.append({c: {"$lte": 1750.0}})

    where_clause = {"$and": where_clauses} if len(where_clauses) > 1 else (where_clauses[0] if where_clauses else None)
    print(f"where_clause = {where_clause}")
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k * 5,
        where=where_clause,
        include=["metadatas"],
    )
    if not results.get("metadatas"):
        print("Brak wyników z ChromaDB")
        return []
    candidates = results["metadatas"][0]
    print(f"Liczba kandydatów po ChromaDB: {len(candidates)}")

    for meta in candidates[:10]:
        dynamic_info = [f"{c}: {meta.get(c)}" for c in criteria if isinstance(meta, dict)]
        print(f"ID: {meta.get('id')} | Cena: {meta.get('price')} | Pokoje: {meta.get('rooms')} | {' | '.join(dynamic_info)}")

    def record_passes_all(meta: Dict[str, Any]) -> bool:
        for key, condition in filters.items():
            conds = condition if isinstance(condition, list) else [condition]
            if key.endswith("_name"):
                base = key.replace("distance_", "").replace("_name", "")
                real_key = f"name_{base}"
                value = str(meta.get(real_key, "")).lower()
                for cond in conds:
                    if str(cond).lower() not in value:
                        print(f"ID: {meta.get('id')} | {real_key}='{value}' nie zawiera '{str(cond).lower()}'")
                        return False
                continue

            if key == "rooms":
                accepted: List[int] = []
                for cond in conds:
                    op, rhs = _parse_condition(str(cond))
                    if op == "==":
                        if isinstance(rhs, (int, float)) and ROOMS_MIN <= int(rhs) <= ROOMS_MAX:
                            accepted.append(int(rhs))
                if accepted:
                    if int(meta.get("rooms", -1)) not in accepted:
                        print(f"ID: {meta.get('id')} | rooms={meta.get('rooms')} nie w {accepted}")
                        return False
                continue
            for cond in conds:
                op, rhs = _parse_condition(str(cond))
                if not _passes_numeric(meta.get(key), op, rhs):
                    print(f"ID: {meta.get('id')} | {key}={meta.get(key)} nie spełnia {op} {rhs}")
                    return False
        return True

    filtered = [meta for meta in candidates if isinstance(meta, dict) and record_passes_all(meta)]
    print(f"Liczba po filtrowaniu: {len(filtered)}")
    if not filtered:
        return [{"info": "Brak wyników. Spróbuj zmniejszyć wymagania lub zmodyfikować filtry wyszukiwania."}]
    def sort_key(x: Dict[str, Any]) -> float:
        if not isinstance(x, dict):
            return float("inf")
        if not criteria:
            return float(x.get("price", float("inf")))

        score = 0.0
        for c in criteria:
            value = x.get(c, float("inf"))
            try:
                value = float(value)
            except Exception:
                value = float("inf")
            weight = (weights or {}).get(c, 1.0 / max(1, len(criteria)))
            score += weight * value
        return score

    filtered.sort(key=sort_key)
    print(f"Finalnie wybrane mieszkania (top {top_k}):")
    for meta in filtered[:top_k]:
        print(
            f"ID: {meta.get('id')} | Cena: {meta.get('price')} | Pokoje: {meta.get('rooms')} | "
            + str([(c, meta.get(c)) for c in criteria])
        )
    return filtered[:top_k]


def show_data_from_chroma():
    print("Rozpoczynam pobieranie danych z bazy Chroma")
    client_local = get_chroma_client()
    collections = client_local.list_collections()
    if not collections:
        print("Brak dostępnych kolekcji w bazie.")
        return
    print("Dostępne kolekcje:")
    for col_name in collections:
        print(f"- {col_name}")
    try:
        col = get_flats_collection()
        print("Kolekcja 'flats' znaleziona.")
        all_data = col.get(include=["embeddings", "metadatas", "documents"])
        embeddings = all_data.get("embeddings")
        metadatas = all_data.get("metadatas")
        if not embeddings:
            print("Brak zapisanych wektorów w kolekcji.")
            return
        for i, (embedding, metadata) in enumerate(zip(embeddings, metadatas)):
            print(f"Rekord {i + 1}:")
            print(f"Wektor: {embedding}")
            print(f"Metadane: {metadata}")
    except Exception as e:
        print(f"Błąd podczas pobierania kolekcji: {e}")


async def generate_recommendation_with_llm(method, flats, criteria, weights):
    if not flats:
        return "Brak mieszkań do analizy. Nie mogę wygenerować rekomendacji."

    prompt = (
        "Użytkownik szuka mieszkania zgodnie z kryteriami: "
        + ", ".join(criteria)
        + ". Poniżej znajdują się propozycje mieszkań. "
        "Oceń je krótko i wskaż najkorzystniejszą opcję (bez pokazywania obliczeń). "
        "Skup się na lokalizacji (odległościach), cenie i liczbie pokoi."
    )

    for i, flat in enumerate(flats, 1):
        parts = []
        for c in criteria:
            parts.append(f"{c}: {flat.get(c, 'brak')} m")
        prompt += f"\n{i}. ID: {flat.get('id')} — cena: {flat.get('price')} zł, pokoje: {flat.get('rooms')} | " + ", ".join(parts)

    try:
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {
                    "role": "system",
                    "content": "Jesteś asystentem pomagającym użytkownikowi wybrać najlepsze mieszkanie. "
                               "Oceniaj mieszkania na podstawie wag, kryteriów i ich wartości.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"Błąd podczas generowania rekomendacji: {e}"
