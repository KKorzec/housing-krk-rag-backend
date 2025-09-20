import openai
import os
from openai import OpenAIError, APIError, OpenAI
from dotenv import load_dotenv

client = OpenAI()
load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")


async def explain_ranking_with_llm(method, flat, criteria, weights):
    criteria_str = ", ".join([f"{c} (waga: {weights[c]:.2f}, wartość: {flat[c]})" for c in criteria])
    prompt = (
        f"Metoda rankingowa: {method}\n"
        f"Mieszkanie o ID {flat.get('id')} uzyskało wysoki wynik w rankingu.\n"
        f"Oto jego cechy:\n"
        f"- Cena: {flat.get('price')} zł\n"
        f"- Liczba pokoi: {flat.get('rooms')}\n"
        f"- Kryteria: {criteria_str}\n\n"
        f"- Wagi: {weights}\n\n"
        f"Wygeneruj krótkie uzasadnienie, dlaczego to mieszkanie znalazło się wysoko w rankingu. "
        f"Uwzględnij znaczenie wag i wartości kryteriów."
    )

    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system",
             "content": "Jesteś asystentem tłumaczącym ranking mieszkań użytkownikowi w prosty sposób."},
            {"role": "user", "content": prompt},
        ]
    )
    return response.choices[0].message.content.strip()
