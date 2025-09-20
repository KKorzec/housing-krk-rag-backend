import mysql.connector
import chromadb
from chromadb import PersistentClient
from openai import OpenAI
import os
import json
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()

chroma_client = PersistentClient(path="chroma_storage")

try:
    chroma_client.delete_collection("flats")
except Exception as e:
    print("Błąd:", e)

collection = chroma_client.create_collection(name="flats")
mysql_config = {
    'user': 'krzc',
    'password': 'krzc',
    'host': 'localhost',
    'database': 'praca'
}
conn = mysql.connector.connect(**mysql_config)
cursor = conn.cursor(dictionary=True)

query = "SELECT * FROM flats"
cursor.execute(query)
records = cursor.fetchall()

all_place_names = set()


def human_distance(m):
    if m < 300:
        return "bardzo blisko"
    elif m < 1000:
        return "blisko"
    elif m < 3000:
        return "umiarkowanie daleko"
    elif m < 6000:
        return "daleko"
    else:
        return "bardzo daleko"


def generate_embedding(record):
    desc = (
        f"To mieszkanie ma {record['rooms']} pokoje i kosztuje {record['price']} zł. "
        f"Jest położone {record['cat1_dist']} metrów od AGH ({human_distance(record['cat1_dist'])}), "
        f"{record['cat2_dist']} m od AKF ({human_distance(record['cat2_dist'])}), "
        f"oraz {record['cat3_dist']} m od UR. "
        f"Najbliższy sklep to {record['cat4_name']} ({record['cat4_dist']} m), "
        f"przystanek: {record['cat5_name']} ({record['cat5_dist']} m), kino: {record['cat6_name']} ({record['cat6_dist']} m), "
        f"park: {record['cat7_name']} ({record['cat7_dist']} m), siłownia: {record['cat8_name']} ({record['cat8_dist']} m), "
        f"restauracja: {record['cat9_name']} ({record['cat9_dist']} m)."
    )
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=desc
    )
    return desc, response.data[0].embedding


for i, record in enumerate(records):
    document_id = str(record['id'])
    document, embedding = generate_embedding(record)
    for k in range(4, 10):
        name = record.get(f'cat{k}_name')
        if name:
            all_place_names.add(name.strip().lower())
    metadata = {
        "id": record['otodom_id'],
        "price": record['price'],
        "rooms": record['rooms'],
        "latitude": record['latitude'],
        "longitude": record['longitude'],
        "distance_AGH": record['cat1_dist'],
        "distance_AKF": record['cat2_dist'],
        "distance_UR": record['cat3_dist'],
        "distance_Shop": record['cat4_dist'],
        "name_Shop": record['cat4_name'],
        "distance_Stop": record['cat5_dist'],
        "name_Stop": record['cat5_name'],
        "distance_Cinema": record['cat6_dist'],
        "name_Cinema": record['cat6_name'],
        "distance_Park": record['cat7_dist'],
        "name_Park": record['cat7_name'],
        "distance_Fitness": record['cat8_dist'],
        "name_Fitness": record['cat8_name'],
        "distance_Restaurant": record['cat9_dist'],
        "name_Restaurant": record['cat9_name']
    }

    collection.add(
        ids=[document_id],
        documents=[document],
        metadatas=[metadata],
        embeddings=[embedding]
    )

    if (i + 1) % 50 == 0:
        print(f"Dodano {i + 1} mieszkań do bazy")
with open("known_place_names.json", "w", encoding="utf-8") as f:
    json.dump(sorted(list(all_place_names)), f, ensure_ascii=False, indent=2)
    print(f"Zapisano {len(all_place_names)} unikalnych nazw do known_place_names.json")

cursor.close()
conn.close()
print("Import zakończony")
