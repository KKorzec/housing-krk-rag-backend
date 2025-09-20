from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Any, Tuple, Optional
import math, unicodedata, re, statistics, time, json


try:
    import chromadb
    from chromadb import PersistentClient
except Exception:
    chromadb = None
    PersistentClient = None


from .llm_client import call_llm

QueryFn = Callable[[Dict[str, Any], int], List[Dict[str, Any]]]


def _strip_accents_lower(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _contains_token(haystack: str, needle: str) -> bool:
    if not haystack or not needle:
        return False
    H = _strip_accents_lower(haystack)
    N = _strip_accents_lower(needle)
    return N in H


@dataclass
class PipelineConfig:
    k_candidates: int = 400
    top_n: int = 20
    base_radius_m: float = 1750.0
    debug: bool = True
    extra_radius_steps: Tuple[float, ...] = (2500.0, 3500.0)


@dataclass
class SearchRequest:
    criteria: List[str]
    weights: Dict[str, float]
    filters: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResult:
    rows_for_mcda: List[Dict[str, Any]]
    used_radius_m: float
    removed_name_filters: bool
    relaxed_numeric_filters: bool
    n_candidates_raw: int
    n_candidates_after_filters: int


class _ChromaAdapter:
    def __init__(self, path: str = "chroma_storage", collection_name: str = "flats"):
        if PersistentClient is None:
            raise RuntimeError("Chromadb nie jest zainstalowane.")
        self.client = PersistentClient(path=path)
        try:
            self.coll = self.client.get_or_create_collection(name=collection_name)
        except Exception as e:
            raise RuntimeError(f"Nie można otworzyć kolekcji '{collection_name}': {e}")

    def query(self, where: Dict[str, Any], k: int) -> List[Dict[str, Any]]:
        res = self.coll.get(where=where or {}, limit=k, include=["metadatas"])
        ids = res.get("ids") or []
        metas = res.get("metadatas") or []
        out: List[Dict[str, Any]] = []
        for i, m in enumerate(metas):
            row = dict(m or {})
            row["id"] = ids[i] if i < len(ids) else row.get("id")
            out.append(row)
        return out


class SearchPipeline:
    def __init__(self, query_fn: QueryFn, config: PipelineConfig | None = None):
        self.query_fn = query_fn
        self.cfg = config or PipelineConfig()

    def _dbg(self, msg: str) -> None:
        if self.cfg.debug:
            print(msg)

    def _build_where_clause(self, req: SearchRequest, radius_m: float, relax_numeric: bool = False) -> Dict[str, Any]:
        conds: List[Dict[str, Any]] = []
        for c in req.criteria:
            if c.startswith("distance_"):
                conds.append({c: {"$lte": float(radius_m)}})
        for k, v in req.filters.items():
            if k.endswith("_name"):
                continue
            if relax_numeric and k in {"rooms", "price"}:
                continue
            if isinstance(v, dict) and sum(1 for op in v.keys() if str(op).startswith("$")) > 1:
                for op, val in v.items():
                    if str(op).startswith("$"):
                        conds.append({k: {op: val}})
            else:
                conds.append({k: v})
        if not conds:
            return {}
        if len(conds) == 1:
            return conds[0]
        return {"$and": conds}

    def _post_filter_by_names(self, records: List[Dict[str, Any]], name_filters: Dict[str, str]) -> List[Dict[str, Any]]:
        if not name_filters:
            return records
        out: List[Dict[str, Any]] = []
        for rec in records:
            ok = True
            for k, needle in name_filters.items():
                cand_name = rec.get(k)
                if not _contains_token(str(cand_name or ""), str(needle or "")):
                    ok = False
                    break
            if ok:
                out.append(rec)
        return out

    def _print_candidates_preview(self, rows: List[Dict[str, Any]], req: SearchRequest, label: str, limit: int = 10) -> None:
        self._dbg(f"Liczba kandydatów po {label}: {len(rows)}")
        for rec in rows[:limit]:
            rid = rec.get("id")
            price = rec.get("price")
            rooms = rec.get("rooms")
            extras = []
            for c in req.criteria:
                val = rec.get(c)
                if isinstance(val, (int, float)):
                    extras.append(f"{c}: {val:.3f}")
            extras_s = " | " + " | ".join(extras) if extras else ""
            self._dbg(f"ID: {rid} | Cena: {price} | Pokoje: {rooms}{extras_s}")

    def retrieve_with_fallbacks(self, req: SearchRequest) -> SearchResult:
        name_filters = {k: v for k, v in req.filters.items() if k.endswith("_name")}
        radius_steps = (self.cfg.base_radius_m,) + tuple(self.cfg.extra_radius_steps)

        removed_name_filters = False
        relaxed_numeric_filters = False
        for idx_radius, radius in enumerate(radius_steps):
            where = self._build_where_clause(req, radius_m=radius, relax_numeric=False)
            self._dbg(f"where_clause = {where}")
            raw = self.query_fn(where, self.cfg.k_candidates) or []
            n_raw = len(raw)
            self._print_candidates_preview(raw, req, label="ChromaDB")

            after_names = self._post_filter_by_names(raw, name_filters)
            n_after = len(after_names)

            if n_after > 0:
                return SearchResult(
                    rows_for_mcda=after_names,
                    used_radius_m=radius,
                    removed_name_filters=False,
                    relaxed_numeric_filters=False,
                    n_candidates_raw=n_raw,
                    n_candidates_after_filters=n_after,
                )

            if idx_radius == 0 and n_after == 0 and name_filters:
                self._dbg("0 wyników po filtrach nazw — próba bez _name (zachowuję price/rooms).")
                where2 = self._build_where_clause(req, radius_m=radius, relax_numeric=False)
                raw2 = self.query_fn(where2, self.cfg.k_candidates) or []
                n_raw2 = len(raw2)
                self._print_candidates_preview(raw2, req, label="ChromaDB (bez _name)")
                if n_raw2 > 0:
                    removed_name_filters = True
                    return SearchResult(
                        rows_for_mcda=raw2,
                        used_radius_m=radius,
                        removed_name_filters=True,
                        relaxed_numeric_filters=False,
                        n_candidates_raw=n_raw2,
                        n_candidates_after_filters=n_raw2,
                    )
                else:
                    self._dbg("Dalej 0 — zwiększam promień.")
        largest = radius_steps[-1]
        self._dbg("Relaks filtrów liczbowych (rooms/price).")
        where_relaxed = self._build_where_clause(req, radius_m=largest, relax_numeric=True)
        raw_relaxed = self.query_fn(where_relaxed, self.cfg.k_candidates) or []
        self._print_candidates_preview(raw_relaxed, req, label="ChromaDB (relaxed)")
        if raw_relaxed:
            relaxed_numeric_filters = True
            return SearchResult(
                rows_for_mcda=raw_relaxed,
                used_radius_m=largest,
                removed_name_filters=True,
                relaxed_numeric_filters=True,
                n_candidates_raw=len(raw_relaxed),
                n_candidates_after_filters=len(raw_relaxed),
            )
        return SearchResult(
            rows_for_mcda=[],
            used_radius_m=largest,
            removed_name_filters=True,
            relaxed_numeric_filters=True,
            n_candidates_raw=0,
            n_candidates_after_filters=0,
        )
    def _score(self, rec: Dict[str, Any], req: SearchRequest) -> float:
        s = 0.0
        for c in req.criteria:
            w = float(req.weights.get(c, 1.0))
            v = float(rec.get(c, math.inf))
            s += w * v
        return s

    def select_top_n(self, rows: List[Dict[str, Any]], req: SearchRequest) -> List[Dict[str, Any]]:
        scored = [(self._score(r, req), r) for r in rows]
        scored.sort(key=lambda x: x[0])
        return [r for _, r in scored[: self.cfg.top_n]]


def _safe_div(a: float, b: float, eps: float = 1e-12) -> float:
    return a / b if abs(b) > eps else 0.0


def _normalize_weights(weights: Dict[str, float], criteria: List[str]) -> Dict[str, float]:
    w = {c: float(weights.get(c, 1.0)) for c in criteria}
    s = sum(max(0.0, v) for v in w.values()) or 1.0
    return {k: max(0.0, v) / s for k, v in w.items()}


def _extract_matrix(rows: List[Dict[str, Any]], criteria: List[str]) -> Tuple[List[str], List[List[float]]]:
    ids = [str(r.get("id")) for r in rows]
    X = []
    for r in rows:
        X.append([float(r.get(c, math.inf)) for c in criteria])
    return ids, X


def _topsis(rows: List[Dict[str, Any]], criteria: List[str], weights: Dict[str, float]) -> List[Tuple[str, float]]:
    if not rows:
        return []
    W = _normalize_weights(weights, criteria)
    ids, X = _extract_matrix(rows, criteria)
    n = len(X)
    m = len(criteria)

    denom = [math.sqrt(sum((X[i][j] if math.isfinite(X[i][j]) else 0.0) ** 2 for i in range(n))) or 1.0 for j in range(m)]
    V = [[_safe_div((X[i][j] if math.isfinite(X[i][j]) else 1e12), denom[j]) * W[criteria[j]] for j in range(m)] for i in range(n)]

    ideal_best  = [min(V[i][j] for i in range(n)) for j in range(m)]
    ideal_worst = [max(V[i][j] for i in range(n)) for j in range(m)]

    scores = []
    for i in range(n):
        s_plus  = math.sqrt(sum((V[i][j] - ideal_best[j]) ** 2 for j in range(m)))
        s_minus = math.sqrt(sum((V[i][j] - ideal_worst[j]) ** 2 for j in range(m)))
        closeness = _safe_div(s_minus, (s_plus + s_minus))
        scores.append((ids[i], float(closeness)))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores


def _vikor(rows: List[Dict[str, Any]], criteria: List[str], weights: Dict[str, float], v: float = 0.5) -> List[Tuple[str, float]]:
    if not rows:
        return []
    W = _normalize_weights(weights, criteria)
    ids, X = _extract_matrix(rows, criteria)
    n = len(X)
    m = len(criteria)

    f_star = [min(X[i][j] for i in range(n)) for j in range(m)]
    f_worst = [max(X[i][j] for i in range(n)) for j in range(m)]
    ranges = [max(1e-12, f_worst[j] - f_star[j]) for j in range(m)]

    S: List[float] = []
    R: List[float] = []
    for i in range(n):
        terms = [W[criteria[j]] * _safe_div((X[i][j] - f_star[j]), ranges[j]) for j in range(m)]
        S.append(sum(terms))
        R.append(max(terms))

    S_star, S_worst = min(S), max(S)
    R_star, R_worst = min(R), max(R)

    Q: List[float] = []
    for i in range(n):
        q = v * _safe_div((S[i] - S_star), (S_worst - S_star)) + (1 - v) * _safe_div((R[i] - R_star), (R_worst - R_star))
        Q.append(q)

    out = [(ids[i], -float(Q[i])) for i in range(n)]
    out.sort(key=lambda x: x[1], reverse=True)
    return out


_PARSER_SYS_PROMPT = (
    "Jesteś parserem zapytań o mieszkania. Odpowiadaj TYLKO w formacie JSON:\n"
    "{\n"
    '  "criteria": ["distance_Stop", "distance_Shop"],\n'
    '  "distances": {"distance_Stop": 0, "distance_Shop": 0},\n'
    '  "filters": {"price": "<= 3000", "rooms": "== 2", "distance_Stop_name": "Czarnowiejska"},\n'
    '  "weights": {"distance_Stop": 0.6, "distance_Shop": 0.4}\n'
    "}\n"
    "Dostępne kryteria distance_*: distance_AGH, distance_AWF, distance_UR, distance_Shop, distance_Stop, distance_Cinema, distance_Park, distance_Fitness, distance_Restaurant.\n"
    "Jeśli waga nie podana, rozdziel równo. Jeśli brak rooms/price, nie dodawaj.\n"
)


def _json_from_text(txt: str) -> Dict[str, Any]:
    try:
        start = txt.find("{")
        end = txt.rfind("}")
        if start >= 0 and end > start:
            return json.loads(txt[start:end+1])
    except Exception:
        pass
    return {"criteria": [], "distances": {}, "filters": {}, "weights": {}}


def _parse_user_query_with_llm(question: str, model: str = "gpt-4o-mini", temperature: float | None = 0.2) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    t0 = time.perf_counter()
    resp = call_llm(
        model=model,
        messages=[{"role":"system","content":_PARSER_SYS_PROMPT},
                  {"role":"user","content":question}],
        temperature=temperature
    )
    t1 = time.perf_counter()
    parsed = _json_from_text(resp["text"] or "")
    llm_stats = {
        "prompt_tokens": resp.get("prompt_tokens", 0),
        "completion_tokens": resp.get("completion_tokens", 0),
        "latency_s": resp.get("latency_s", 0.0),
        "cost_usd": resp.get("cost_usd", 0.0),
        "cost_prompt_usd": resp.get("cost_usd", 0.0),
        "cost_completion_usd": 0.0,
    }
    parse_ms = (t1 - t0) * 1000.0
    return parsed, llm_stats, parse_ms


def _filters_to_where_ops(filters: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}

    def _to_float(s: str) -> float:
        return float(s.replace(",", ".").strip())

    for k, v in (filters or {}).items():
        if k.endswith("_name"):
            out[k] = v
            continue
        if isinstance(v, dict):
            out[k] = v
            continue
        s = str(v or "").strip().lower()
        m = re.match(r"^>=\s*([\d.,]+)\s*&&\s*<=\s*([\d.,]+)$", s)
        if m:
            lo, hi = _to_float(m.group(1)), _to_float(m.group(2))
            out[k] = {"$gte": lo, "$lte": hi}; continue
        m = re.match(r"^\s*([\d.,]+)\s*[-–—]\s*([\d.,]+)\s*$", s)
        if m:
            a, b = _to_float(m.group(1)), _to_float(m.group(2))
            lo, hi = (a, b) if a <= b else (b, a)
            out[k] = {"$gte": lo, "$lte": hi}; continue
        if any(word in s for word in ["between", "zakres", "zakresie", "pomiędzy", "pomiedzy", "od", "do"]):
            nums = re.findall(r"[\d.,]+", s)
            if len(nums) >= 2:
                a, b = _to_float(nums[0]), _to_float(nums[1])
                lo, hi = (a, b) if a <= b else (b, a)
                out[k] = {"$gte": lo, "$lte": hi}; continue
            m1 = re.match(r"^(?:do|<=)\s*([\d.,]+)$", s)
            if m1: out[k] = {"$lte": _to_float(m1.group(1))}; continue
            m2 = re.match(r"^(?:od|>=)\s*([\d.,]+)$", s)
            if m2: out[k] = {"$gte": _to_float(m2.group(1))}; continue
        m = re.match(r"^(<=|>=|==|<|>)\s*([\d.,]+)$", s)
        if m:
            op, num = m.group(1), _to_float(m.group(2))
            if op == "<=": out[k] = {"$lte": num}
            elif op == ">=": out[k] = {"$gte": num}
            elif op == "<":  out[k] = {"$lt":  num}
            elif op == ">":  out[k] = {"$gt":  num}
            elif op == "==": out[k] = {"$in": [num]}
            continue
        if (" or " in s) or (" albo " in s):
            nums = re.findall(r"[\d.,]+", s)
            if nums:
                out[k] = {"$in": [_to_float(x) for x in nums]}
                continue
        if re.fullmatch(r"[\d.,]+", s):
            out[k] = {"$in": [_to_float(s)]}
            continue
        out[k] = v
    return out


def _normalize_weights_from_parsed(criteria: List[str], weights: Dict[str, float]) -> Dict[str, float]:
    if not criteria:
        return {}
    if not weights:
        return {c: 1.0/len(criteria) for c in criteria}
    w = {c: float(weights.get(c, 0.0)) for c in criteria}
    s = sum(max(0.0, v) for v in w.values()) or 1.0
    return {k: max(0.0, v)/s for k, v in w.items()}


def _build_request_from_parsed(parsed: Dict[str, Any]) -> SearchRequest:
    criteria = list(dict.fromkeys(parsed.get("criteria", []) or []))
    weights = _normalize_weights_from_parsed(criteria, parsed.get("weights") or {})
    filters = _filters_to_where_ops(parsed.get("filters") or {})
    return SearchRequest(criteria=criteria, weights=weights, filters=filters)


def _overlap_topk(ids_a: List[str], ids_b: List[str]) -> int:
    return len(set(ids_a) & set(ids_b))


def _spearman_on_intersection(ids_a: List[str], ids_b: List[str]) -> float:
    A = {id_: i for i, id_ in enumerate(ids_a, start=1)}
    B = {id_: i for i, id_ in enumerate(ids_b, start=1)}
    common = list(set(A) & set(B))
    if len(common) < 2:
        return 0.0
    xa = [A[c] for c in common]
    xb = [B[c] for c in common]
    ma, mb = statistics.mean(xa), statistics.mean(xb)
    num = sum((xa[i]-ma)*(xb[i]-mb) for i in range(len(common)))
    den = math.sqrt(sum((xa[i]-ma)**2 for i in range(len(common)))) * math.sqrt(sum((xb[i]-mb)**2 for i in range(len(common))))
    return float(_safe_div(num, den))


def run_mcda_both(question: str, *, topk: int = 5, parse_model: str | None = None, parse_temperature: float | None = 0.2) -> Dict[str, Any]:
    t0 = time.perf_counter()
    parsed, llm_stats_parse, parse_ms = _parse_user_query_with_llm(
        question,
        model=(parse_model or "gpt-4o-mini"),
        temperature=parse_temperature
    )

    req = _build_request_from_parsed(parsed)
    chroma = _ChromaAdapter()
    pipe = SearchPipeline(chroma.query, PipelineConfig())
    tR0 = time.perf_counter()
    res = pipe.retrieve_with_fallbacks(req)
    tR1 = time.perf_counter()
    rows = res.rows_for_mcda[:]
    tM0 = time.perf_counter()
    topsis_scored = _topsis(rows, req.criteria, req.weights)[:topk]
    vikor_scored  = _vikor(rows, req.criteria, req.weights)[:topk]
    tM1 = time.perf_counter()

    topsis = [{"id": rid, "score": sc} for rid, sc in topsis_scored]
    vikor  = [{"id": rid, "score": sc} for rid, sc in vikor_scored]

    ids_t = [x["id"] for x in topsis]
    ids_v = [x["id"] for x in vikor]
    overlap = _overlap_topk(ids_t, ids_v)
    spearman = _spearman_on_intersection(ids_t, ids_v)
    t1 = time.perf_counter()
    return {
        "topsis": topsis,
        "vikor": vikor,
        "overlap": overlap,
        "spearman": spearman,
        "retrieved": int(res.n_candidates_after_filters),
        "timings": {
            "parse_ms": parse_ms,
            "retrieve_ms": (tR1 - tR0) * 1000.0,
            "mcda_ms": (tM1 - tM0) * 1000.0,
            "generate_ms": 0.0,
            "e2e_ms": (t1 - t0) * 1000.0,
        },
        "llm_stats_parse": llm_stats_parse,
    }


def run_rag_llm(
    question: str,
    *,
    model: str = "gpt-4o-mini",
    k: int = 20,
    max_summary_chars: int = 1200,
    temperature: float | None = 0.2,
    metrics_k: int | None = None,
    gt_radius_m: float | None = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    parsed, llm_stats_parse, parse_ms = _parse_user_query_with_llm(question, model=model, temperature=temperature)
    req = _build_request_from_parsed(parsed)
    chroma = _ChromaAdapter()
    pipe = SearchPipeline(chroma.query, PipelineConfig(top_n=k))
    tR0 = time.perf_counter()
    res = pipe.retrieve_with_fallbacks(req)
    selected = pipe.select_top_n(res.rows_for_mcda, req)[:k]
    tR1 = time.perf_counter()
    k_eval = int(metrics_k or k)
    gt_rad = float(gt_radius_m or 1000.0)
    name_filters = {kk: vv for kk, vv in req.filters.items() if kk.endswith("_name")}
    where_gt = pipe._build_where_clause(req, radius_m=gt_rad, relax_numeric=False)
    raw_gt = chroma.query(where_gt, 100000)  # duży limit, by zebrać wszystko
    gt_rows = pipe._post_filter_by_names(raw_gt, name_filters)
    gt_ids = [str(r.get("id")) for r in gt_rows if r.get("id") is not None]

    def _pack(rec: Dict[str, Any]) -> Dict[str, Any]:
        out = {
            "id": rec.get("id"),
            "price": rec.get("price"),
            "rooms": rec.get("rooms"),
        }
        for c in req.criteria:
            out[c] = rec.get(c)
        for key in list(rec.keys()):
            if key.endswith("_name"):
                out[key] = rec.get(key)
        return out

    selected_ids = [str(r.get("id")) for r in selected if r.get("id") is not None]
    hits = len(set(selected_ids[:k_eval]) & set(gt_ids))
    precision_at_k = (hits / max(1, k_eval))
    recall_at_k = (hits / max(1, len(gt_ids))) if gt_ids else 0.0
    payload = json.dumps([_pack(r) for r in selected], ensure_ascii=False)
    if len(payload) > max_summary_chars:
        payload = payload[:max(100, max_summary_chars)] + "…"

    gen_sys = "Jesteś asystentem do krótkiego raportu o mieszkaniach. Bądź zwięzły, wypunktuj 3–6 najważniejszych obserwacji i zaproponuj 3 najlepsze ID."
    gen_usr = f"Zapytanie: {question}\nKryteria: {req.criteria}\nWagi: {req.weights}\nTop {len(selected)} kandydatów (wycinek danych):\n{payload}"
    tG0 = time.perf_counter()
    resp = call_llm(
        model=model,
        messages=[{"role":"system","content":gen_sys},
                  {"role":"user","content":gen_usr}],
        temperature=temperature
    )
    tG1 = time.perf_counter()
    answer = resp["text"] or ""
    llm_stats_gen = {
        "prompt_tokens": resp.get("prompt_tokens", 0),
        "completion_tokens": resp.get("completion_tokens", 0),
        "latency_s": resp.get("latency_s", 0.0),
        "cost_usd": resp.get("cost_usd", 0.0),
        "cost_prompt_usd": resp.get("cost_usd", 0.0),
        "cost_completion_usd": 0.0,
    }
    t1 = time.perf_counter()
    return {
        "answer": answer,
        "retrieved": int(res.n_candidates_after_filters),
        "selected_ids": selected_ids,
        "ground_truth_ids": gt_ids,
        "precision_at_k": float(precision_at_k),
        "recall_at_k": float(recall_at_k),
        "hits_at_k": int(hits),
        "gt_count": int(len(gt_ids)),
        "k_eval": int(k_eval),
        "timings": {
            "parse_ms": parse_ms,
            "retrieve_ms": (tR1 - tR0) * 1000.0,
            "mcda_ms": 0.0,
            "generate_ms": (tG1 - tG0) * 1000.0,
            "e2e_ms": (t1 - t0) * 1000.0,
        },
        "llm_stats": llm_stats_gen,
        "llm_stats_parse": llm_stats_parse,
        "cost_usd_total": float(llm_stats_parse.get("cost_usd", 0.0) + llm_stats_gen.get("cost_usd", 0.0)),
    }
