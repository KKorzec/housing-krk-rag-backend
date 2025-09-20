from chroma import process_user_query, search_with_llm, get_flats_collection
from display import show_results
from mcda import run_topsis, run_vikor, check_metadata_count
import asyncio


def parse_user_intent(user_query: str) -> bool:
    return "topsis i vikor" in user_query.lower()


def extract_llm_components(llm_response: dict):
    return (
        llm_response.get("criteria", []),
        llm_response.get("distances", {}),
        llm_response.get("filters", {}),
        llm_response.get("weights", None)
    )


def display_llm_results(criteria, distances, filters, weights):
    print("\nKryteria wyszukiwania:", criteria)
    print("Odległości do uwzględnienia:", distances)
    print("Filtry:", filters)
    print("Wagi:", weights)


async def handle_llm_search(criteria, distances, filters, weights):
    print("\nWyniki wyszukiwania mieszkań:")
    results = await asyncio.to_thread(search_with_llm, criteria, distances, filters, weights)
    show_results(results)
    return results


def handle_mcda_comparison(criteria, weights, filters, return_results=False):
    print("\nPorównuję z metodami TOPSIS i VIKOR")
    collection = get_flats_collection()
    all_data = collection.get(include=["metadatas"])
    metadatas = all_data["metadatas"]

    check_metadata_count(metadatas)

    topsis_results = run_topsis(metadatas, criteria, weights, filters)
    vikor_results = run_vikor(metadatas, criteria, weights, filters)

    if return_results:
        return topsis_results, vikor_results
