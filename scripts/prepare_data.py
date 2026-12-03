"""Lädt einen Monat Bahndaten und schreibt kleine Ergebnisdateien nach results/.

Aufruf:  python scripts/prepare_data.py 2026-09
"""
import json
import sys
from pathlib import Path

import pandas as pd

import coordinates
from knock_on import analyse

COLUMNS = ["id", "station_name", "eva", "train_type", "train_line_station_num",
           "delay_in_min", "arrival_is_canceled", "departure_is_canceled",
           "arrival_planned_time", "arrival_change_time",
           "departure_planned_time", "departure_change_time"]
LATE = 6  # ab 6 Minuten gilt ein Halt bei der DB als unpünktlich


def load(month, types=("ICE", "IC")):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id="piebro/deutsche-bahn-data", repo_type="dataset",
        filename=f"monthly_processed_data/data-{month}.parquet", local_dir="data")
    return pd.read_parquet(path, columns=COLUMNS,
                           filters=[("train_type", "in", list(types))])


def minutes(df, kind):
    """Ist-Zeit minus Planzeit in Minuten (leer, wenn eine Zeit fehlt)."""
    diff = df[f"{kind}_change_time"] - df[f"{kind}_planned_time"]
    return diff.dt.total_seconds() / 60


def stops(df):
    """Ein Eintrag je Fahrt und Halt, ohne ausgefallene Halte."""
    # Halte mit ausgefallener Ankunft oder Abfahrt werden ausgeschlossen
    canceled = df[["arrival_is_canceled", "departure_is_canceled"]].eq(True).any(axis=1)
    df = df[~canceled].dropna(subset=["delay_in_min"]).copy()
    # id = <Fahrt>-<Startzeit>-<Haltnummer>; ohne Haltnummer = eine konkrete Fahrt
    df["ride"] = df["id"].str.rsplit("-", n=1).str[0]
    df = df.drop_duplicates(["ride", "train_line_station_num"])
    df = df.sort_values(["ride", "train_line_station_num"])
    df["arr"] = minutes(df, "arrival")
    df["dep"] = minutes(df, "departure")
    df["dwell"] = df["dep"] - df["arr"]
    return df


def segments(df):
    """Paare direkt aufeinanderfolgender Halte derselben Fahrt."""
    df = stops(df)
    g = df.groupby("ride")
    df["source"] = g["station_name"].shift()
    df["delay_source"] = g["delay_in_min"].shift()
    df["gain"] = df["delay_in_min"] - df["delay_source"]
    df["travel"] = df["arr"] - g["dep"].shift()
    direct = g["train_line_station_num"].diff() == 1
    cols = ["source", "station_name", "gain", "travel", "delay_source", "delay_in_min"]
    return df.loc[direct, cols].rename(
        columns={"station_name": "target", "delay_in_min": "delay_target"})


def aggregate(seg):
    edges = seg.groupby(["source", "target"]).agg(
        trips=("gain", "count"), mean_gain=("gain", "mean"),
        mean_travel=("travel", "mean")).reset_index()
    stations = seg.groupby("source").agg(
        departures=("gain", "count"), mean_gain_after=("gain", "mean"),
        sd_gain=("gain", "std"), mean_travel_after=("travel", "mean"),
        mean_delay_here=("delay_source", "mean")).reset_index()
    return edges, stations.rename(columns={"source": "station"})


def summarize(seg):
    """Wie oft bleibt, entsteht oder verschwindet eine Verspätung?"""
    late = seg["delay_source"] >= LATE
    still = seg["delay_target"] >= LATE
    return {
        "segments": int(len(seg)),
        "share_late": float(late.mean()),
        "stays_late": float(still[late].mean()),
        "becomes_late": float(still[~late].mean()),
        "correlation": float(seg["delay_source"].corr(seg["delay_target"])),
        "share_up": float((seg["gain"] > 0).mean()),
        "share_same": float((seg["gain"] == 0).mean()),
        "share_down": float((seg["gain"] < 0).mean()),
        "mean_gain": float(seg["gain"].mean()),
        "mean_travel": float(seg["travel"].mean()),
    }


if __name__ == "__main__":
    month = sys.argv[1]
    raw = load(month)
    st = stops(raw)
    seg = segments(raw)
    if seg.empty:
        sys.exit("Keine aufeinanderfolgenden Halte gefunden: Datenformat prüfen.")
    edges, stations = aggregate(seg)
    dwell = st.groupby("station_name")["dwell"].agg(
        dwell_n="count", mean_dwell="mean").reset_index()
    stations = stations.merge(
        dwell.rename(columns={"station_name": "station"}), on="station", how="left")
    summary = summarize(seg)
    summary["mean_dwell"] = float(st["dwell"].mean())
    summary["missing_travel"] = float(seg["travel"].isna().mean())
    both = st["arr"].notna() | st["dep"].notna()
    match = (st["delay_in_min"] == st["arr"]) | (st["delay_in_min"] == st["dep"])
    summary["delay_column_matches"] = float(match[both].mean())
    Path("results").mkdir(exist_ok=True)
    edges.to_csv("results/edges.csv", index=False)
    stations.to_csv("results/stations.csv", index=False)
    Path("results/summary.json").write_text(json.dumps(summary), encoding="utf-8")
    Path("results/month.txt").write_text(month, encoding="utf-8")
    coords = coordinates.station_table(raw, coordinates.read(month))
    coords.to_csv("results/coords.csv", index=False)
    missing = coords.loc[coords["lat"].isna(), "station"].tolist()
    print(f"KARTE {len(coords) - len(missing)} von {len(coords)} mit Koordinaten")
    print("OHNE_KOORDINATEN", missing)
    print("SUMMARY", json.dumps(summary))
    # Zugfolge einmal nur Fernverkehr, einmal zusammen mit dem Regionalverkehr
    knock = {"long_distance": analyse(st),
             "with_regional": analyse(stops(load(month, ("ICE", "IC", "IRE", "RE", "RB"))))}
    Path("results/knock_on.json").write_text(json.dumps(knock), encoding="utf-8")
    print("ZUGFOLGE", json.dumps(knock))
    dep_known = st["dep"].notna()
    print(f"{len(stations)} Bahnhöfe, {len(edges)} Verbindungen gespeichert.")
