"""Lädt einen Monat Bahndaten und schreibt kleine Ergebnisdateien nach results/.

Aufruf:  python scripts/prepare_data.py 2026-09
"""
import sys
from pathlib import Path

import pandas as pd

COLUMNS = ["id", "station_name", "train_type", "train_line_station_num",
           "delay_in_min", "arrival_is_canceled", "departure_is_canceled"]


def load(month):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id="piebro/deutsche-bahn-data", repo_type="dataset",
        filename=f"monthly_processed_data/data-{month}.parquet", local_dir="data")
    return pd.read_parquet(path, columns=COLUMNS,
                           filters=[("train_type", "in", ["ICE", "IC"])])


def segments(df):
    """Paare direkt aufeinanderfolgender Halte derselben Fahrt."""
    # Halte mit ausgefallener Ankunft oder Abfahrt werden ausgeschlossen
    canceled = df[["arrival_is_canceled", "departure_is_canceled"]].eq(True).any(axis=1)
    df = df[~canceled].dropna(subset=["delay_in_min"]).copy()
    # id = <Fahrt>-<Startzeit>-<Haltnummer>; ohne Haltnummer = eine konkrete Fahrt
    df["ride"] = df["id"].str.rsplit("-", n=1).str[0]
    df = df.drop_duplicates(["ride", "train_line_station_num"])
    df = df.sort_values(["ride", "train_line_station_num"])
    g = df.groupby("ride")
    df["source"] = g["station_name"].shift()
    df["gain"] = df["delay_in_min"] - g["delay_in_min"].shift()
    direct = g["train_line_station_num"].diff() == 1
    return df.loc[direct, ["source", "station_name", "gain"]].rename(
        columns={"station_name": "target"})


def aggregate(seg):
    edges = seg.groupby(["source", "target"])["gain"].agg(
        trips="count", mean_gain="mean").reset_index()
    stations = seg.groupby("source")["gain"].agg(
        departures="count", mean_gain_after="mean").reset_index()
    return edges, stations.rename(columns={"source": "station"})


if __name__ == "__main__":
    month = sys.argv[1]
    seg = segments(load(month))
    if seg.empty:
        sys.exit("Keine aufeinanderfolgenden Halte gefunden: Datenformat prüfen.")
    print(f"{len(seg)} Abschnittsfahrten ausgewertet.")
    edges, stations = aggregate(seg)
    Path("results").mkdir(exist_ok=True)
    edges.to_csv("results/edges.csv", index=False)
    stations.to_csv("results/stations.csv", index=False)
    Path("results/month.txt").write_text(month, encoding="utf-8")
    print(f"{len(stations)} Bahnhöfe, {len(edges)} Verbindungen gespeichert.")
