"""Koordinaten der Bahnhöfe aus den Stationsabfragen in den Rohdaten."""
import json

import pandas as pd

REPO = "piebro/deutsche-bahn-data"


def parse(text):
    """Liefert {EVA-Nummer: (Breite, Länge)} aus einer Antwort der Stationsdaten."""
    found = {}
    try:
        stations = json.loads(text).get("result", [])
    except (ValueError, AttributeError):
        return found
    for station in stations:
        for eva in station.get("evaNumbers", []):
            point = (eva.get("geographicCoordinates") or {}).get("coordinates")
            if eva.get("number") and point:
                found[int(eva["number"])] = (point[1], point[0])
    return found


def read(month):
    """Liest die Stationsabfragen der ersten Tage des Monats."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    year, mon = (int(x) for x in month.split("-"))
    files = list_repo_files(REPO, repo_type="dataset")
    found = {}
    for day in range(1, 8):
        prefix = f"raw_data/year={year}/month={mon}/day={day}/"
        for name in (f for f in files if f.startswith(prefix)):
            path = hf_hub_download(REPO, name, repo_type="dataset", local_dir="data")
            for batch in pq.ParquetFile(path).iter_batches(
                    batch_size=200, columns=["api_name", "response_data"]):
                batch = batch.filter(pc.equal(batch.column(0), "station-data/v2/stations"))
                for text in batch.column(1).to_pylist():
                    found.update(parse(text or ""))
        if found:
            break
    return found


def station_table(raw, found):
    """Ordnet jedem Bahnhofsnamen über seine EVA-Nummern Koordinaten zu."""
    pairs = raw[["station_name", "eva"]].drop_duplicates().copy()
    point = pd.to_numeric(pairs["eva"], errors="coerce").map(
        lambda e: found.get(int(e)) if pd.notna(e) else None)
    pairs["lat"] = point.map(lambda p: p[0] if p else None)
    pairs["lon"] = point.map(lambda p: p[1] if p else None)
    table = pairs.groupby("station_name")[["lat", "lon"]].first().reset_index()
    return table.rename(columns={"station_name": "station"})
