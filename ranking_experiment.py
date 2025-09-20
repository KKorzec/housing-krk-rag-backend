import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import json
import time

from chroma import get_flats_collection, search_with_llm
from mcda import run_topsis, run_vikor


TARGET_SAMPLES = 100
MAX_TOTAL_ATTEMPTS = 5000
TOP_K_START = 50
TOP_K_MAX = 120
ADAPT_WINDOW = 100
MIN_PER_METHOD = 10
MIN_COMMON = 10
P_FILTER_PRICE = 0.30
P_FILTER_ROOMS = 0.15
P_FILTER_NAMED = 0.20
PRICE_THRESHOLDS = [3000, 3500, 4000, 4500]
ROOMS_CHOICES = [1, 2, 3]


with open("known_place_names.json", "r", encoding="utf-8") as f:
    known_names = json.load(f)


def weighted_spearman(r1, r2, w=None):
    n = len(r1)
    if n == 0:
        return np.nan
    if w is None:
        w = np.linspace(1, 0.1, n)
    r1 = np.array(r1, dtype=float)
    r2 = np.array(r2, dtype=float)
    rank_diff = r1 - r2
    denom = (np.sum(w) * (n**2 - 1))
    if denom == 0:
        return np.nan
    return 1 - (6 * np.sum(w * rank_diff**2)) / denom


def weighted_similarity(r1, r2):
    n = len(r1)
    if n == 0:
        return np.nan
    sim = 0.0
    norm = sum(1.0 / (i + 1) for i in range(n))
    for i, (a, b) in enumerate(zip(r1, r2)):
        if a == b:
            sim += 1.0 / (i + 1)
    return sim / norm if norm > 0 else np.nan


def run_single_trial(collection, top_k, p_filters):
    all_data = collection.get(include=["metadatas"])["metadatas"]

    all_criteria = [
        "distance_AGH", "distance_AKF", "distance_UR",
        "distance_Shop", "distance_Stop", "distance_Cinema",
        "distance_Park", "distance_Fitness", "distance_Restaurant"
    ]
    criteria = random.sample(all_criteria, k=random.randint(2, 4))
    weights = {c: random.random() for c in criteria}
    s = sum(weights.values())
    weights = {k: v / s for k, v in weights.items()}

    P_PRICE, P_ROOMS, P_NAMED = p_filters
    filters = {}
    if random.random() < P_PRICE:
        filters["price"] = f"<= {random.choice(PRICE_THRESHOLDS)}"
    if random.random() < P_ROOMS:
        filters["rooms"] = f"== {random.choice(ROOMS_CHOICES)}"
    if random.random() < P_NAMED and known_names:
        place = random.choice(known_names)
        category = random.choice(["Stop", "Shop", "Park", "Cinema", "Fitness", "Restaurant"])
        filters[f"distance_{category}_name"] = place

    llm_rank = search_with_llm(criteria, {}, filters, weights, top_k=top_k)
    topsis_rank_full = run_topsis(all_data, criteria, weights, filters)
    vikor_rank_full = run_vikor(all_data, criteria, weights, filters)

    topsis_rank = topsis_rank_full[:top_k]
    vikor_rank = vikor_rank_full[:top_k]

    ids_llm = [f.get("id") for f in llm_rank if isinstance(f, dict) and "id" in f]
    ids_topsis = [f.get("id") for f in topsis_rank if isinstance(f, dict) and "id" in f]
    ids_vikor = [f.get("id") for f in vikor_rank if isinstance(f, dict) and "id" in f]

    if len(ids_llm) < MIN_PER_METHOD or len(ids_topsis) < MIN_PER_METHOD or len(ids_vikor) < MIN_PER_METHOD:
        return None

    common_ids = list(set(ids_llm) & set(ids_topsis) & set(ids_vikor))
    if len(common_ids) < MIN_COMMON:
        return None

    def to_ranks(order, common):
        pos = {x: i + 1 for i, x in enumerate(order)}
        return [pos[x] for x in common]

    common_ids.sort(key=lambda x: ids_llm.index(x))
    r_llm = to_ranks(ids_llm, common_ids)
    r_topsis = to_ranks(ids_topsis, common_ids)
    r_vikor = to_ranks(ids_vikor, common_ids)

    rho_llm_topsis, _ = spearmanr(r_llm, r_topsis)
    rho_llm_vikor, _ = spearmanr(r_llm, r_vikor)
    rho_topsis_vikor, _ = spearmanr(r_topsis, r_vikor)

    ws_llm_topsis = weighted_spearman(r_llm, r_topsis)
    ws_llm_vikor = weighted_spearman(r_llm, r_vikor)
    ws_topsis_vikor = weighted_spearman(r_topsis, r_vikor)

    sim_llm_topsis = weighted_similarity(r_llm, r_topsis)
    sim_llm_vikor = weighted_similarity(r_llm, r_vikor)
    sim_topsis_vikor = weighted_similarity(r_topsis, r_vikor)

    return {
        "rho_llm_topsis": rho_llm_topsis,
        "rho_llm_vikor": rho_llm_vikor,
        "rho_topsis_vikor": rho_topsis_vikor,
        "ws_llm_topsis": ws_llm_topsis,
        "ws_llm_vikor": ws_llm_vikor,
        "ws_topsis_vikor": ws_topsis_vikor,
        "sim_llm_topsis": sim_llm_topsis,
        "sim_llm_vikor": sim_llm_vikor,
        "sim_topsis_vikor": sim_topsis_vikor
    }


def run_ranking_experiment_until(target=TARGET_SAMPLES):
    collection = get_flats_collection()

    results = []
    attempts = 0
    accepted = 0
    top_k = TOP_K_START
    p_price, p_rooms, p_named = P_FILTER_PRICE, P_FILTER_ROOMS, P_FILTER_NAMED

    while accepted < target and attempts < MAX_TOTAL_ATTEMPTS:
        attempts += 1
        out = run_single_trial(collection, top_k, (p_price, p_rooms, p_named))
        if out is not None:
            results.append(out)
            accepted += 1

        if attempts % ADAPT_WINDOW == 0 and accepted < (attempts * 0.5):
            if top_k < TOP_K_MAX:
                top_k = min(TOP_K_MAX, top_k + 10)
            p_price = max(0.10, p_price - 0.05)
            p_rooms = max(0.05, p_rooms - 0.05)
            p_named = max(0.10, p_named - 0.05)
        if attempts % 250 == 0:
            time.sleep(0.05)
        if accepted % 10 == 0 and accepted > 0 and attempts % 10 == 0:
            print(f"Zebrano {accepted}/{target} | Próby: {attempts} | top_k={top_k} | p=(price={p_price:.2f}, rooms={p_rooms:.2f}, named={p_named:.2f})")

    print(f"Zaakceptowane={accepted}, próby={attempts}, final top_k={top_k}, p=(price={p_price:.2f}, rooms={p_rooms:.2f}, named={p_named:.2f})")
    return pd.DataFrame(results)


def visualize_results(df):
    if df.empty:
        print("Brak danych do wizualizacji.")
        return
    for metric in df.columns:
        plt.figure(figsize=(6, 4))
        plt.boxplot(df[metric].dropna(), vert=True)
        plt.title(f"Boxplot – {metric}")
        plt.ylabel("Wartość")
        plt.savefig(f"boxplot_{metric}.png", bbox_inches="tight")
        plt.close()

        plt.figure(figsize=(6, 4))
        plt.hist(df[metric].dropna(), bins=20, alpha=0.7)
        plt.title(f"Histogram – {metric}")
        plt.xlabel("Wartość")
        plt.ylabel("Częstość")
        plt.savefig(f"hist_{metric}.png", bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    df = run_ranking_experiment_until(TARGET_SAMPLES)
    df.to_csv("ranking_experiment_results.csv", index=False)
    print("Wyniki zapisane do ranking_experiment_results.csv")
    if not df.empty:
        print("Średnie:")
        print(df.mean())
    visualize_results(df)
