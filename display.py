import pandas as pd


def show_results(results):
    if not results:
        print("Brak wyników spełniających podane kryteria.")
        return

    df = pd.DataFrame(results)
    distance_cols = [col for col in df.columns if col.startswith("distance_")]
    df[distance_cols] = df[distance_cols].round(2)

    rename_map = {
        "id": "ID",
        "price": "Cena (zł)",
        "rooms": "Pokoje",
        "distance_AGH": "Odl. od AGH (m)",
        "distance_AKF": "Odl. od AKF (m)",
        "distance_UR": "Odl. od UR (m)",
        "latitude": "Szer. geograficzna",
        "longitude": "Dł. geograficzna",
        "name_Cinema": "Kino",
        "name_Fitness": "Fitness",
        "name_Park": "Park",
        "name_Restaurant": "Restauracja",
        "name_Shop": "Sklep",
        "name_Stop": "Przystanek",
        "distance_Cinema": "Odl. od Kina (m)",
        "distance_Fitness": "Odl. od Fitness (m)",
        "distance_Park": "Odl. od Parku (m)",
        "distance_Restaurant": "Odl. od Restauracji (m)",
        "distance_Shop": "Odl. od Sklepu (m)",
        "distance_Stop": "Odl. od Przystanku (m)"
    }
    df.rename(columns=rename_map, inplace=True)
    columns_order = [
        'ID', 'Cena (zł)', 'Pokoje',
        'Odl. od AGH (m)',
        'Odl. od AKF (m)',
        'Odl. od UR (m)',
        'Kino', 'Odl. od Kina (m)',
        'Fitness', 'Odl. od Fitness (m)',
        'Park', 'Odl. od Parku (m)',
        'Restauracja', 'Odl. od Restauracji (m)',
        'Sklep', 'Odl. od Sklepu (m)',
        'Przystanek', 'Odl. od Przystanku (m)',
        'Szer. geograficzna', 'Dł. geograficzna'
    ]
    available_columns = [col for col in columns_order if col in df.columns]
    df_display = df[available_columns]
    pd.set_option('display.colheader_justify', 'left')
    print("\nWyniki wyszukiwania mieszkań:\n")
    print(df_display.to_string(index=False))
