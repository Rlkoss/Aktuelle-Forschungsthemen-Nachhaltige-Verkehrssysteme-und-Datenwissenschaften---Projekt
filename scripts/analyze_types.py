"""Vergleicht Verstärker und Puffer nach Merkmalen der Bahnhöfe.

Aufruf (nach prepare_data.py):  python scripts/analyze_types.py 2026-10
"""
import sys

import networkx as nx
import numpy as np
import pandas as pd

from prepare_data import load, stops


def features(raw):
    st = stops(raw)
    st["plan_dwell"] = (st["departure_planned_time"]
                        - st["arrival_planned_time"]).dt.total_seconds() / 60
    g = st.groupby("ride")
    for col in ["station_name", "delay_in_min", "departure_planned_time"]:
        st[f"prev_{col}"] = g[col].shift()
    seg = st[g["train_line_station_num"].diff() == 1].copy()
    seg["gain"] = seg["delay_in_min"] - seg["prev_delay_in_min"]
    seg["plan_run"] = (seg["arrival_planned_time"]
                       - seg["prev_departure_planned_time"]).dt.total_seconds() / 60
    f = seg.groupby("prev_station_name").agg(
        departures=("gain", "count"), gain=("gain", "mean"), sd=("gain", "std"),
        delay_here=("prev_delay_in_min", "mean"), plan_run=("plan_run", "median"))
    G = nx.Graph()
    G.add_edges_from(zip(seg["prev_station_name"], seg["station_name"]))
    f["neighbors"] = pd.Series(dict(G.degree()))
    f["betweenness"] = pd.Series(nx.betweenness_centrality(G))
    f["plan_dwell"] = st.groupby("station_name")["plan_dwell"].median()
    # Anteil der Fahrten, die hier beginnen
    f["start_share"] = st.assign(start=st["train_line_station_num"] == 1).groupby(
        "station_name")["start"].mean()
    f = f[f["departures"] >= 100].copy()
    half = 1.96 * f["sd"] / np.sqrt(f["departures"])
    f["klasse"] = np.select([f["gain"] - half > 0, f["gain"] + half < 0],
                            ["Verstaerker", "Puffer"], "unklar")
    return f


def report(f):
    cols = ["departures", "neighbors", "betweenness", "delay_here",
            "plan_run", "plan_dwell", "start_share"]
    print("ANZAHL", len(f), f["klasse"].value_counts().to_dict())
    print("MEDIAN JE KLASSE")
    print(f.groupby("klasse")[cols + ["gain"]].median().T.round(3).to_string())
    print("RANGKORRELATION MIT ZUWACHS")
    for c in cols:
        print(c, round(f[c].rank().corr(f["gain"].rank()), 3))
    groups = {
        "ANBINDUNG": pd.cut(f["neighbors"], [0, 2, 4, 7, 999],
                            labels=["1-2", "3-4", "5-7", "8+"]),
        "ZUGZAHL": pd.qcut(f["departures"], 3, labels=["wenig", "mittel", "viel"]),
        "ANKUNFTSVERSPAETUNG": pd.qcut(f["delay_here"], 4,
                                       labels=["Q1", "Q2", "Q3", "Q4"]),
        "PLANFAHRZEIT": pd.qcut(f["plan_run"], 4, labels=["Q1", "Q2", "Q3", "Q4"]),
        "PLANHALTEZEIT": pd.cut(f["plan_dwell"], [-1, 2, 3, 5, 999],
                                labels=["bis 2", "3", "4-5", "ueber 5"]),
    }
    for name, group in groups.items():
        t = f.groupby(group, observed=True).agg(
            n=("gain", "size"), median_gain=("gain", "median"),
            verstaerker=("klasse", lambda k: (k == "Verstaerker").mean()),
            puffer=("klasse", lambda k: (k == "Puffer").mean()),
            von=("delay_here" if name == "ANKUNFTSVERSPAETUNG" else
                 "plan_run" if name == "PLANFAHRZEIT" else "departures", "min"),
            bis=("delay_here" if name == "ANKUNFTSVERSPAETUNG" else
                 "plan_run" if name == "PLANFAHRZEIT" else "departures", "max"))
        print(name)
        print(t.round(3).to_string())


if __name__ == "__main__":
    report(features(load(sys.argv[1])))
