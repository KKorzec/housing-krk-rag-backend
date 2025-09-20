import pandas as pd
import numpy as np
from typing import Any, Dict, List, Tuple, Union


def check_metadata_count(metadatas):
    print(f"\nLiczba rekordów w kolekcji ChromaDB: {len(metadatas)}")


def _str_to_float_safe(x: str):
    try:
        return float(str(x).strip())
    except Exception:
        return None


def _parse_condition(cond: str) -> Tuple[str, Union[float, str]]:
    s = str(cond).strip()
    for op in (">=", "<=", "=="):
        if s.startswith(op):
            rest = s[len(op):].strip()
            val = _str_to_float_safe(rest)
            return op, (val if val is not None else rest)
    val = _str_to_float_safe(s)
    return "==", (val if val is not None else s)


def _passes_numeric(value: Any, op: str, rhs: Union[float, str]) -> bool:
    if value is None:
        return False
    try:
        v = float(value)
    except Exception:
        return False
    if isinstance(rhs, str):
        return False
    if op == ">=": return v >= rhs
    if op == "<=": return v <= rhs
    if op == "==": return v == rhs
    return False


def apply_filters(metadatas: List[Dict[str, Any]], filters: Dict[str, Any]) -> List[Dict[str, Any]]:
    range_keys = {
        "price", "distance_AGH", "distance_AKF", "distance_UR",
        "distance_Shop", "distance_Stop", "distance_Cinema",
        "distance_Park", "distance_Fitness", "distance_Restaurant", "rooms"
    }
    out = []
    for meta in metadatas:
        ok = True
        for key, conds in (filters or {}).items():
            cond_list = conds if isinstance(conds, list) else [conds]
            if key not in range_keys:
                continue
            if key == "rooms":
                accepted = []
                for c in cond_list:
                    op, rhs = _parse_condition(str(c))
                    if op == "==" and isinstance(rhs, (int, float)):
                        accepted.append(int(rhs))
                if accepted and int(meta.get("rooms", -1)) not in accepted:
                    ok = False; break
                continue
            for c in cond_list:
                op, rhs = _parse_condition(str(c))
                if not _passes_numeric(meta.get(key), op, rhs):
                    ok = False; break
            if not ok: break
        if ok:
            out.append(meta)
    return out


def run_topsis(metadatas, criteria, weights, filters=None):
    if filters:
        metadatas = apply_filters(metadatas, filters)
        print(f"Po filtracji: {len(metadatas)} mieszkań")
    df = pd.DataFrame(metadatas)

    for c in criteria:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    data = df[criteria].to_numpy(dtype=np.float64)
    norm = np.linalg.norm(data, axis=0)
    norm_data = data / (norm + 1e-12)
    weighted = norm_data * np.array([weights[c] for c in criteria])

    ideal = np.min(weighted, axis=0)
    anti_ideal = np.max(weighted, axis=0)
    dist_ideal = np.linalg.norm(weighted - ideal, axis=1)
    dist_anti = np.linalg.norm(weighted - anti_ideal, axis=1)
    scores = dist_anti / (dist_ideal + dist_anti + 1e-12)

    df["TOPSIS_score"] = scores
    return df.sort_values(by="TOPSIS_score", ascending=False).to_dict(orient="records")


def run_vikor(metadatas, criteria, weights, filters=None, v=0.5):
    if filters:
        metadatas = apply_filters(metadatas, filters)
        print(f"Po filtracji: {len(metadatas)} mieszkań")
    df = pd.DataFrame(metadatas)

    for c in criteria:
        df[c] = pd.to_numeric(df[c], errors='coerce')

    data = df[criteria].to_numpy(dtype=np.float64)
    f_star = np.min(data, axis=0)
    f_minus = np.max(data, axis=0)

    denom = (f_minus - f_star + 1e-12)
    contrib = (data - f_star) / denom
    w = np.array([weights[c] for c in criteria], dtype=np.float64)
    S = np.dot(contrib, w)
    R = np.max(contrib * w, axis=1)

    Q = v * (S - np.min(S)) / (np.max(S) - np.min(S) + 1e-12) + \
        (1 - v) * (R - np.min(R)) / (np.max(R) - np.min(R) + 1e-12)

    df["VIKOR_score"] = Q
    return df.sort_values(by="VIKOR_score", ascending=True).to_dict(orient="records")
