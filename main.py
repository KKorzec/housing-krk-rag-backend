from fastapi import FastAPI
from pydantic import BaseModel
from run_query_logic import *
from chroma import process_user_query
from fastapi.middleware.cors import CORSMiddleware
from explain import explain_ranking_with_llm
from chroma import generate_recommendation_with_llm

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    messages: list[dict]


class QueryResponse(BaseModel):
    llm_results: list
    topsis_results: list = []
    vikor_results: list = []
    criteria: list = []
    weights: dict = {}
    message: str = ""


class ExplanationRequest(BaseModel):
    criteria: list
    weights: dict
    flats: list


def is_llm_response_valid(llm_response):
    if not isinstance(llm_response, dict):
        return False
    if not llm_response.get("criteria") or not llm_response.get("weights"):
        return False
    return True


@app.post("/explain")
async def explain_ranking(request: ExplanationRequest):
    try:
        top_flats = request.flats[:3]
        explanation = await generate_recommendation_with_llm("LLM", top_flats, request.criteria, request.weights)
        return {"explanation": explanation}
    except Exception as e:
        return {"explanation": f"Błąd podczas generowania wyjaśnienia: {e}"}


@app.post("/analyze", response_model=QueryResponse)
async def analyze_query(request: QueryRequest):
    try:
        if not request.messages:
            return QueryResponse(
                llm_results=[],
                topsis_results=[],
                vikor_results=[],
                criteria=[],
                weights={},
                message="Brak zapytania do przetworzenia."
            )

        user_query = request.messages[-1]["content"]
        compare_methods = parse_user_intent(user_query)

        llm_response = await process_user_query(request.messages)
        print(llm_response)

        if not llm_response:
            return QueryResponse(
                llm_results=[],
                topsis_results=[],
                vikor_results=[],
                criteria=[],
                weights={},
                message="Nie udało się wygenerować odpowiedzi."
            )

        if not is_llm_response_valid(llm_response):
            print("Odpowiedź LLM nie zawiera wymaganych pól:", llm_response)
            return QueryResponse(
                llm_results=[],
                topsis_results=[],
                vikor_results=[],
                criteria=[],
                weights={},
                message="Nie udało się poprawnie zinterpretować zapytania. Spróbuj je sformułować inaczej."
                        "Koniecznie podaj punkt odniesienia odległości mieszkania"
            )

        criteria, distances, filters, weights = extract_llm_components(llm_response)
        llm_results = await handle_llm_search(criteria, distances, filters, weights)

        topsis_results = []
        vikor_results = []

        if compare_methods:
            topsis_results, vikor_results = handle_mcda_comparison(criteria, weights, filters, return_results=True)

        return QueryResponse(
            llm_results=llm_results[:3],
            topsis_results=topsis_results[:3],
            vikor_results=vikor_results[:3],
            criteria=criteria,
            weights=weights,
            message="Zapytanie przetworzone pomyślnie."
        )

    except Exception as e:
        return QueryResponse(
            llm_results=[],
            topsis_results=[],
            vikor_results=[],
            criteria=[],
            weights={},
            message=f"Błąd podczas przetwarzania zapytania: {e}"
        )
