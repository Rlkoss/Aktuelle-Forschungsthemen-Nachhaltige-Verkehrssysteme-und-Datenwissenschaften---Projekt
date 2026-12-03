"""Lädt einen Monat Bahndaten und schreibt kleine Ergebnisdateien nach results/.

Aufruf:  python scripts/prepare_data.py 2026-09
"""
import json
import sys
from pathlib import Path

import networkx as nx
import pandas as pd

COLUMNS = ["id", "station_name", "train_type", "train_line_station_num",
           "delay_in_min", "arrival_is_canceled", "departure_is_canceled",
           "arrival_planned_time", "arrival_change_time",
           "departure_planned_time", "departure_change_time"]
LATE = 6  # ab 6 Minuten gilt ein Halt bei der DB als unpünktlich


def load(month):
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(
        repo_id="piebro/deutsche-bahn-data", repo_type="dataset",
        filename=f"monthly_processed_data/data-{month}.parquet", local_dir="data")
    return pd.read_parquet(path, columns=COLUMNS,
                           filters=[("train_type", "in", ["ICE", "IC"])])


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
        sd_gain=("gain", "std"), mean_travel_after=("travel", "mean")).reset_index()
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
    print("SUMMARY", json.dumps(summary))
    dep_known = st["dep"].notna()
    print("DELAY_IS_DEPARTURE", (st["delay_in_min"] == st["dep"])[dep_known].mean())
    # Kontrollausgabe im Build-Protokoll
    check = stations[stations["departures"] >= 100].copy()
    G = nx.from_pandas_edgelist(edges, "source", "target", create_using=nx.DiGraph)
    check["bc"] = check["station"].map(nx.betweenness_centrality(G))
    half = 1.96 * check["sd_gain"] / check["departures"] ** 0.5
    up = check[check["mean_gain_after"] - half > 0]
    down = check[check["mean_gain_after"] + half < 0]
    print("KLASSEN", len(check), len(up), len(down))
    for col in ["mean_gain_after", "mean_dwell"]:
        print("RHO", col, check["bc"].rank().corr(check[col].rank()))
    show = ["station", "departures", "mean_gain_after", "mean_travel_after", "mean_dwell", "bc"]
    for name, part in [("ZUWACHS", up.nlargest(12, "mean_gain_after")),
                       ("ABBAU", down.nsmallest(12, "mean_gain_after")),
                       ("AUFENTHALT", check.nlargest(12, "mean_dwell")),
                       ("ZENTRAL", check.nlargest(12, "bc"))]:
        print(name)
        print(part[show].round(3).to_string(index=False))
    print(f"{len(stations)} Bahnhöfe, {len(edges)} Verbindungen gespeichert.")
