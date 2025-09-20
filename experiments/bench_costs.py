import os
import json
import yaml
from pathlib import Path
from __future__ import annotations
from .pipelines import run_mcda_both, run_rag_llm
from .logging_utils import ensure_csv_header, append_csv_row, append_jsonl, now_iso


os.environ.setdefault("CHROMADB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("POSTHOG_DISABLED", "1")


def _fmt(v, width=10):
    if v is None or v == "":
        return " " * width
    if isinstance(v, float):
        try:
            return f"{v:>{width}.4f}"
        except Exception:
            return f"{str(v):>{width}}"
    return f"{str(v):>{width}}"


def _print_side_by_side(topsis, vikor):
    k = max(len(topsis), len(vikor))
    print("┌─ Porównanie TOPSIS vs VIKOR ──────────────────────────────────────")
    print("│  rank |        TOPSIS (id, score)        |         VIKOR (id, score)")
    print("├──────┼───────────────────────────────────┼────────────────────────────")
    for i in range(k):
        t = topsis[i] if i < len(topsis) else {"id": "", "score": ""}
        v = vikor[i]  if i < len(vikor)  else {"id": "", "score": ""}
        diff = " ≠" if str(t.get("id")) != str(v.get("id")) else "  "
        line = f"│  {i+1:>4} | {_fmt(t.get('id'))}  {_fmt(t.get('score'))} | {_fmt(v.get('id'))}  {_fmt(v.get('score'))}{diff}"
        print(line)
    print("└────────────────────────────────────────────────────────────────────")


def _normalize_models(cfg):
    out = []
    global_ts = cfg.get("temperatures", [0.2])
    for m in cfg.get("models", []):
        if isinstance(m, dict):
            name = m.get("name")
            temps = m.get("temperatures", global_ts)
        else:
            name = str(m); temps = global_ts
        norm_temps = []
        for T in temps:
            if isinstance(T, str) and T.strip().lower() in ("default", "auto"):
                norm_temps.append(None)
            else:
                norm_temps.append(float(T))
        out.append((name, norm_temps))
    return out


def run():
    cfg = yaml.safe_load(Path("experiments/experiments.yaml").read_text(encoding="utf-8"))
    queries = json.loads(Path(cfg["queries_path"]).read_text(encoding="utf-8"))
    csv_path = Path(cfg["log_csv"])
    jsonl_path = Path(cfg["log_jsonl"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    TOPK = int(cfg.get("metrics", {}).get("k", cfg.get("rag", {}).get("k", 10)))
    fieldnames = [
        "ts","arch","model","query_id","temperature",
        "prompt_tokens","completion_tokens","latency_s","cost_usd",
        "retrieved","answer_len",
        "parse_ms","retrieve_ms","mcda_ms","generate_ms","e2e_ms",
        "precision_at_k","recall_at_k","hits_at_k","gt_count","k_eval",
    ] + [f"sel_id_{i}" for i in range(1, TOPK+1)]
    ensure_csv_header(str(csv_path), fieldnames)
    parser_model = (cfg.get("parser") or {}).get("model", "gpt-4o-mini")
    parser_temp = (cfg.get("parser") or {}).get("temperature", 0.2)
    models_norm = _normalize_models(cfg)
    for arch in cfg["architectures"]:
        arch_name = arch["name"]
        if arch_name == "rag_llm":
            for model_name, temps in models_norm:
                for qid, q in enumerate(queries):
                    for T in temps:
                        ts = now_iso()
                        try:
                            out = run_rag_llm(
                                q, model=model_name,
                                k=cfg["rag"]["k"],
                                max_summary_chars=cfg["rag"]["max_summary_chars"],
                                temperature=(None if T is None else T),
                                metrics_k=TOPK,
                                gt_radius_m=cfg.get("metrics", {}).get("gt_radius_m", 1000),
                            )
                            if out is None:
                                raise RuntimeError("run_rag_llm() returned None")
                            s = out.get("llm_stats", {}) or {}
                            t = out.get("timings", {})
                            total_cost = out.get("cost_usd_total", s.get("cost_usd",""))
                            txt = out.get("answer","")
                            row = {
                                "ts": ts, "arch": arch_name, "model": model_name,
                                "query_id": qid, "temperature": ("" if T is None else T),
                                "prompt_tokens": s.get("prompt_tokens",""),
                                "completion_tokens": s.get("completion_tokens",""),
                                "latency_s": s.get("latency_s",""),
                                "cost_usd": total_cost,
                                "retrieved": out.get("retrieved",""),
                                "answer_len": len(str(txt)),
                                "parse_ms": t.get("parse_ms",""),
                                "retrieve_ms": t.get("retrieve_ms",""),
                                "mcda_ms": 0.0,
                                "generate_ms": t.get("generate_ms",""),
                                "e2e_ms": t.get("e2e_ms",""),
                                "precision_at_k": out.get("precision_at_k",""),
                                "recall_at_k": out.get("recall_at_k",""),
                                "hits_at_k": out.get("hits_at_k",""),
                                "gt_count": out.get("gt_count",""),
                                "k_eval": out.get("k_eval",""),
                            }
                            sel = list(out.get("selected_ids") or [])[:TOPK]
                            for i in range(1, TOPK+1):
                                row[f"sel_id_{i}"] = sel[i-1] if i-1 < len(sel) else ""
                            append_jsonl(str(jsonl_path), {
                                "ts": ts, "arch": arch_name, "model": model_name,
                                "query_id": qid, "question": q,
                                "retrieved": out.get("retrieved"),
                                "timings": t,
                                "llm_stats": s,
                                "llm_stats_parse": out.get("llm_stats_parse", {}),
                                "answer_preview": str(txt)[:400],
                                "cost_usd_total": total_cost,
                                "precision_at_k": out.get("precision_at_k"),
                                "recall_at_k": out.get("recall_at_k"),
                                "hits_at_k": out.get("hits_at_k"),
                                "gt_count": out.get("gt_count"),
                                "k_eval": out.get("k_eval"),
                                "selected_ids": out.get("selected_ids"),
                                "ground_truth_ids": out.get("ground_truth_ids"),
                            })
                            append_csv_row(str(csv_path), fieldnames, row)
                        except Exception as e:
                            print(f"[ERROR] arch={arch_name} model={model_name} qid={qid}: {e}")
            continue
        if arch_name == "mcda_compare":
            for qid, q in enumerate(queries):
                ts = now_iso()
                try:
                    out = run_mcda_both(q, topk=5, parse_model=parser_model, parse_temperature=parser_temp)
                    print("arch=mcda_compare biegnięty mimo konfiguracji — wyniki nie zawierają semcov.")
                except Exception as e:
                    print(f"arch={arch_name} qid={qid}: {e}")
            continue
        print(f"Nieznana architektura: {arch_name}")


if __name__ == "__main__":
    run()
