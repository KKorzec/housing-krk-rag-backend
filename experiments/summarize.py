from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, Any, List, Tuple, Optional
import pandas as pd
import numpy as np


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
    return rows


def _read_cost_csv(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    try:
        df = pd.read_csv(path)
        return df.to_dict(orient="records")
    except Exception:
        return []


def _p(series: List[float], q: float) -> float:
    if not series:
        return 0.0
    return float(np.percentile(series, q * 100.0))


def _extract_llm_stats(j: Dict[str, Any]) -> Tuple[Dict[str, float], Dict[str, float]]:
    def _norm(d: Optional[Dict[str, Any]]) -> Dict[str, float]:
        d = d or {}
        return {
            "prompt_tokens": float(d.get("prompt_tokens", 0.0) or 0.0),
            "completion_tokens": float(d.get("completion_tokens", 0.0) or 0.0),
            "cost_prompt_usd": float(d.get("cost_prompt_usd", 0.0) or 0.0),
            "cost_completion_usd": float(d.get("cost_completion_usd", 0.0) or 0.0),
            "latency_s": float(d.get("latency_s", 0.0) or 0.0),
        }
    return _norm(j.get("llm_stats_parse")), _norm(j.get("llm_stats"))


def _empty_bucket() -> Dict[str, Any]:
    return {
        "retrieved": [],
        "parse_ms": [],
        "retrieve_ms": [],
        "mcda_ms": [],
        "generate_ms": [],
        "e2e_ms": [],
        "overlap_topk": [],
        "spearman_topk": [],
        "prompt_tokens": 0.0,
        "completion_tokens": 0.0,
        "cost_prompt_usd": 0.0,
        "cost_completion_usd": 0.0,
        "latency_s_list_generate": [],
        "effective_count": 0,
        "mcda_rows": [],
        "precision_at_k": [],
        "recall_at_k": [],
    }


def _collect_from_jsonl(logs: List[Dict[str, Any]]) -> Dict[str, Any]:
    per: Dict[Tuple[str, str], Dict[str, Any]] = {}
    models_seen = set()
    for j in logs:
        arch = (j.get("arch") or "unknown")
        model = (j.get("model") or "—")
        key = (arch, model)
        b = per.setdefault(key, _empty_bucket())
        if model and model != "—":
            models_seen.add(model)
        rcount = j.get("retrieved")
        if isinstance(rcount, (int, float)):
            b["retrieved"].append(float(rcount))
        t = j.get("timings") or {}
        if "parse_ms" in t: b["parse_ms"].append(float(t.get("parse_ms", 0.0)))
        if "retrieve_ms" in t: b["retrieve_ms"].append(float(t.get("retrieve_ms", 0.0)))
        if "mcda_ms" in t: b["mcda_ms"].append(float(t.get("mcda_ms", 0.0)))
        if "generate_ms" in t: b["generate_ms"].append(float(t.get("generate_ms", 0.0)))
        if "e2e_ms" in t: b["e2e_ms"].append(float(t.get("e2e_ms", 0.0)))
        s_parse, s_gen = _extract_llm_stats(j)
        if any(v > 0 for v in s_parse.values()) or any(v > 0 for v in s_gen.values()):
            b["effective_count"] += 1
        b["prompt_tokens"] += s_parse["prompt_tokens"] + s_gen["prompt_tokens"]
        b["completion_tokens"] += s_parse["completion_tokens"] + s_gen["completion_tokens"]
        b["cost_prompt_usd"] += s_parse["cost_prompt_usd"] + s_gen["cost_prompt_usd"]
        b["cost_completion_usd"] += s_parse["cost_completion_usd"] + s_gen["cost_completion_usd"]
        if s_gen["latency_s"] > 0:
            b["latency_s_list_generate"].append(s_gen["latency_s"])
        p = j.get("precision_at_k")
        r = j.get("recall_at_k")
        if isinstance(p, (int, float)):
            b["precision_at_k"].append(float(p))
        if isinstance(r, (int, float)):
            b["recall_at_k"].append(float(r))
        if arch == "mcda_compare":
            if isinstance(j.get("overlap_topk"), (int, float)):
                b["overlap_topk"].append(float(j["overlap_topk"]))
                b["mcda_rows"].append((float(j["overlap_topk"]), float(j.get("spearman_topk", 0.0))))
            if isinstance(j.get("spearman_topk"), (int, float)):
                b["spearman_topk"].append(float(j["spearman_topk"]))
    return {"per": per, "models_seen": models_seen}


def _write_csv(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def _stats_triplet(vals: List[float]) -> Tuple[float, float, float]:
    if not vals:
        return (0.0, 0.0, 0.0)
    return (float(np.mean(vals)), _p(vals, 0.90), _p(vals, 0.99))


def _build_summary(per: Dict[Tuple[str, str], Any]) -> pd.DataFrame:
    rows = []
    for (arch, model), b in per.items():
        parse_avg, parse_p90, parse_p99 = _stats_triplet(b["parse_ms"])
        retrieve_avg, retrieve_p90, retrieve_p99 = _stats_triplet(b["retrieve_ms"])
        mcda_avg, mcda_p90, mcda_p99 = _stats_triplet(b["mcda_ms"])
        generate_avg, generate_p90, generate_p99 = _stats_triplet(b["generate_ms"])
        e2e_avg, e2e_p90, e2e_p99 = _stats_triplet(b["e2e_ms"])
        retrieved_avg, retrieved_p90, retrieved_p99 = _stats_triplet(b["retrieved"])
        cost_prompt = b["cost_prompt_usd"]
        cost_completion = b["cost_completion_usd"]
        cost_total = cost_prompt + cost_completion
        eff = int(b["effective_count"]) or max(
            len(b["parse_ms"]), len(b["retrieve_ms"]), len(b["generate_ms"]), len(b["e2e_ms"]), len(b["retrieved"]), 1
        )
        cost_avg = (cost_total / eff) if eff else 0.0
        llm_latency_avg = float(np.mean(b["latency_s_list_generate"])) if b["latency_s_list_generate"] else 0.0
        overlap_avg  = float(np.mean(b["overlap_topk"])) if b["overlap_topk"] else 0.0
        overlap_p90  = _p(b["overlap_topk"], 0.90) if b["overlap_topk"] else 0.0
        spearman_avg = float(np.mean(b["spearman_topk"])) if b["spearman_topk"] else 0.0
        spearman_p90 = _p(b["spearman_topk"], 0.90) if b["spearman_topk"] else 0.0
        prec_avg = float(np.mean(b["precision_at_k"])) if b["precision_at_k"] else 0.0
        prec_p90 = _p(b["precision_at_k"], 0.90) if b["precision_at_k"] else 0.0
        rec_avg = float(np.mean(b["recall_at_k"])) if b["recall_at_k"] else 0.0
        rec_p90 = _p(b["recall_at_k"], 0.90) if b["recall_at_k"] else 0.0
        rows.append({
            "arch": arch,
            "model": model,
            "n": eff,
            "retrieved_avg": retrieved_avg,
            "retrieved_p90": retrieved_p90,
            "retrieved_p99": retrieved_p99,
            "timings.parse_avg_ms": parse_avg,
            "timings.parse_p90_ms": parse_p90,
            "timings.parse_p99_ms": parse_p99,
            "timings.retrieve_avg_ms": retrieve_avg,
            "timings.retrieve_p90_ms": retrieve_p90,
            "timings.retrieve_p99_ms": retrieve_p99,
            "timings.mcda_avg_ms": mcda_avg,
            "timings.mcda_p90_ms": mcda_p90,
            "timings.mcda_p99_ms": mcda_p99,
            "timings.generate_avg_ms": generate_avg,
            "timings.generate_p90_ms": generate_p90,
            "timings.generate_p99_ms": generate_p99,
            "timings.e2e_avg_ms": e2e_avg,
            "timings.e2e_p90_ms": e2e_p90,
            "timings.e2e_p99_ms": e2e_p99,
            "llm_prompt_tokens": int(b["prompt_tokens"]),
            "llm_completion_tokens": int(b["completion_tokens"]),
            "llm_latency_avg_s": llm_latency_avg,
            "cost_usd_total": round(cost_total, 8),
            "cost_usd_avg": round(cost_avg, 8),
            "cost_usd_effective_count": eff,
            "overlap_topk_avg": overlap_avg,
            "overlap_topk_p90": overlap_p90,
            "spearman_topk_avg": spearman_avg,
            "spearman_topk_p90": spearman_p90,
            "precision_k_avg": prec_avg,
            "precision_k_p90": prec_p90,
            "recall_k_avg": rec_avg,
            "recall_k_p90": rec_p90,
        })
    return pd.DataFrame(rows)


def _build_semcov_table(per: Dict[Tuple[str, str], Any]) -> pd.DataFrame:
    rows = []
    for (arch, model), b in per.items():
        if not b["precision_at_k"] and not b["recall_at_k"]:
            continue
        rows.append({
            "arch": arch,
            "model": model,
            "precision_k_avg": float(np.mean(b["precision_at_k"])) if b["precision_at_k"] else 0.0,
            "recall_k_avg": float(np.mean(b["recall_at_k"])) if b["recall_at_k"] else 0.0,
            "precision_k_p90": _p(b["precision_at_k"], 0.90) if b["precision_at_k"] else 0.0,
            "recall_k_p90": _p(b["recall_at_k"], 0.90) if b["recall_at_k"] else 0.0,
            "n_eval": int(len(b["precision_at_k"]) or len(b["recall_at_k"]) or 0),
        })
    return pd.DataFrame(rows)


def _build_cost_totals(per: Dict[Tuple[str, str], Any]) -> pd.DataFrame:
    rows = []
    for (arch, model), b in per.items():
        rows.append({
            "arch": arch,
            "model": model,
            "cost_prompt_usd": round(b["cost_prompt_usd"], 8),
            "cost_completion_usd": round(b["cost_completion_usd"], 8),
            "cost_total_usd": round(b["cost_prompt_usd"] + b["cost_completion_usd"], 8),
            "total_prompt_tokens": int(b["prompt_tokens"]),
            "total_completion_tokens": int(b["completion_tokens"]),
            "effective_count": int(b["effective_count"]),
        })
    return pd.DataFrame(rows)


def _build_mcda_tables(per: Dict[Tuple[str, str], Any]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    method_a, method_b = "TOPSIS", "VIKOR"
    rows = []
    for (arch, _model), b in per.items():
        if arch == "mcda_compare":
            rows.extend(b.get("mcda_rows", []) or [])
    metrics_rows = []
    for i, (overlap, spearman_k) in enumerate(rows):
        metrics_rows.append({
            "id": i,
            "topk_overlap": float(overlap),
            "spearman_k": float(spearman_k),
            "method_a": method_a,
            "method_b": method_b,
        })
    df_metrics = pd.DataFrame(metrics_rows)
    if not df_metrics.empty:
        df_overall = pd.DataFrame([{
            "method_a": method_a,
            "method_b": method_b,
            "avg_topk_overlap": float(df_metrics["topk_overlap"].mean()),
            "avg_spearman_k": float(df_metrics["spearman_k"].mean()),
        }])
    else:
        df_overall = pd.DataFrame([{
            "method_a": method_a,
            "method_b": method_b,
            "avg_topk_overlap": 0.0,
            "avg_spearman_k": 0.0,
        }])
    return df_metrics, df_overall


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--log-jsonl", default=None)
    ap.add_argument("--log-csv", default=None)
    args = ap.parse_args(argv)

    outdir = args.outdir
    log_jsonl = args.log_jsonl or os.path.join(outdir, "cost_log.jsonl")
    log_csv = args.log_csv or os.path.join(outdir, "cost_log.csv")

    logs = _read_jsonl(log_jsonl)
    if not logs:
        logs = _read_cost_csv(log_csv)
    if not logs:
        if os.path.exists("cost_log.jsonl"):
            logs = _read_jsonl("cost_log.jsonl")
        elif os.path.exists("cost_log.csv"):
            logs = _read_cost_csv("cost_log.csv")

    if not logs:
        print("Nic nie wygenerowano.", file=sys.stderr)
        return 2

    coll = _collect_from_jsonl(logs)
    per = coll["per"]
    df_summary = _build_summary(per)
    path_summary = os.path.join(outdir, "summary.csv")
    _write_csv(df_summary, path_summary)
    print(f"summary → {path_summary}")

    df_costs = _build_cost_totals(per)
    path_costs = os.path.join(outdir, "cost_totals.csv")
    _write_csv(df_costs, path_costs)
    print(f"totals → {path_costs}")

    df_mcda_metrics, df_mcda_overall = _build_mcda_tables(per)
    _write_csv(df_mcda_metrics, os.path.join(outdir, "mcda_compare_metrics.csv"))
    _write_csv(df_mcda_overall, os.path.join(outdir, "mcda_compare_overall.csv"))

    df_semcov = _build_semcov_table(per)
    path_semcov = os.path.join(outdir, "semcov_by_model.csv")
    _write_csv(df_semcov, path_semcov)
    print(f"semcov → {path_semcov}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
