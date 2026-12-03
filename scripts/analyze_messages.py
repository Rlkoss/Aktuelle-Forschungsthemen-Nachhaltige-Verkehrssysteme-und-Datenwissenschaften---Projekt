"""Vergleicht Verspätungsmeldungen (Codes 43, 44, 45) mit den Fahrzeiten.

Aufruf:  python scripts/analyze_messages.py 2026-10
"""
import json
import sys
import xml.etree.ElementTree as ET
from datetime import date, timedelta

import pandas as pd

from knock_on import LATE, MAX_GAP, MIN_GAP, compare
from prepare_data import load, stops

REPO = "piebro/deutsche-bahn-data"
TRAIN_CODES = {"43", "44", "45"}   # Meldungen, die auf einen anderen Zug verweisen


def read_codes(month, wanted):
    """Verspätungscodes je Halt aus den Rohdaten, inklusive der Randtage."""
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download, list_repo_files

    year, mon = (int(x) for x in month.split("-"))
    day, end = date(year, mon, 1) - timedelta(1), date(year + mon // 12, mon % 12 + 1, 1)
    all_files = list_repo_files(REPO, repo_type="dataset")
    codes, used = {}, 0
    while day <= end:
        prefix = f"raw_data/year={day.year}/month={day.month}/day={day.day}/"
        for name in (f for f in all_files if f.startswith(prefix)):
            path = hf_hub_download(REPO, name, repo_type="dataset", local_dir="data")
            for batch in pq.ParquetFile(path).iter_batches(
                    batch_size=500, columns=["api_name", "response_data"]):
                batch = batch.filter(pc.equal(batch.column(0), "timetables/v1/fchg"))
                for text in batch.column(1).to_pylist():
                    if text and text.lstrip().startswith("<"):
                        add_codes(codes, text, wanted)
            used += 1
        day += timedelta(1)
    print("ROHDATEIEN", used)
    return codes


def add_codes(codes, text, wanted):
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return
    for stop in root.iter("s"):
        sid = stop.get("id")
        if sid in wanted:
            for m in stop.iter("m"):
                if m.get("t") == "d" and m.get("c"):
                    codes.setdefault(sid, set()).add(m.get("c"))


def segment_table(st):
    """Eine Zeile je Abschnittsfahrt (alle Zugarten) mit beiden Halt-Kennungen."""
    g = st.groupby("ride")
    df = pd.DataFrame({
        "source": g["station_name"].shift(), "target": st["station_name"],
        "source_id": g["id"].shift(), "target_id": st["id"], "type": st["train_type"],
        "planned": g["departure_planned_time"].shift(), "dep": g["dep"].shift(),
        "delay_source": g["delay_in_min"].shift(), "delay_target": st["delay_in_min"]})
    df = df[g["train_line_station_num"].diff() == 1]
    df = df.dropna(subset=["source", "planned", "dep"])
    df = df.drop_duplicates(["source", "target", "planned"])
    df = df.sort_values(["source", "target", "planned"]).reset_index(drop=True)
    by_edge = df.groupby(["source", "target"])
    for name, shift in [("before", 1), ("after", -1)]:
        gap = (df["planned"] - by_edge["planned"].shift(shift)).dt.total_seconds().abs() / 60
        other = by_edge["dep"].shift(shift)
        near = gap.between(MIN_GAP, MAX_GAP) & other.notna()
        df[f"{name}_late"] = (other >= LATE).where(near)   # leer: kein Zug in der Nähe
    return df


def stratified(p, flag, value):
    """Unterschied value mit/ohne flag bei gleichem Abschnitt, Stunde, eigenem Status."""
    p = p.dropna(subset=[value]).copy()
    p["other_late"] = p[flag].astype(bool)
    p["value"] = p[value].astype(float)
    diff, low, high = compare(p)
    return {"difference": diff, "low": low, "high": high}


def analyse_codes(st, codes, long_distance=("ICE", "IC")):
    df = segment_table(st)
    df = df[df["type"].isin(long_distance)].copy()
    at_source = df["source_id"].map(lambda i: codes.get(i, set()))
    at_target = df["target_id"].map(lambda i: codes.get(i, set()))
    df["gain"] = df["delay_target"] - df["delay_source"]
    df["own_late"] = df["delay_source"] >= LATE
    df["hour"], df["day"] = df["planned"].dt.hour, df["planned"].dt.date
    df["reason"] = at_target.map(bool)
    result = {"segments": int(len(df)), "with_reason": int(df["reason"].sum())}

    # 1. Häufigkeit am Zielhalt eines Abschnitts
    base = df[df["reason"]]
    result["frequency"] = {
        c: float(at_target[base.index].map(lambda s: c in s).mean()) for c in sorted(TRAIN_CODES)}
    result["frequency"]["any"] = float(at_target[base.index].map(
        lambda s: bool(s & TRAIN_CODES)).mean())

    # "neu": Code steht am Zielhalt, aber noch nicht am Halt davor
    new = pd.Series([t - s for s, t in zip(at_source, at_target)], index=df.index)
    for variant, found in [("all", at_target), ("new", new)]:
        part = df[found.map(bool)].copy()
        part["train"] = found[part.index].map(lambda s: bool(s & TRAIN_CODES))
        part["c43"] = found[part.index].map(lambda s: "43" in s)
        out = {}
        # 2. Zuwachs: Zugmeldung gegen andere Gründe
        out["gain"] = {"n_train": int(part["train"].sum()), "n_other": int((~part["train"]).sum()),
                       "mean_train": float(part.loc[part["train"], "gain"].mean()),
                       "mean_other": float(part.loc[~part["train"], "gain"].mean()),
                       **stratified(part, "train", "gain")}
        # 3. Fuhr bei Code 43 ein verspäteter Zug davor? Gegenprobe: danach
        for name in ["before", "after"]:
            known = part[f"{name}_late"].notna()
            a, b = part[known & part["c43"]], part[known & ~part["c43"]]
            out[name] = {"n_43": int(len(a)), "n_other": int(len(b)),
                         "share_found": float(known[part["c43"]].mean()),
                         "late_if_43": float(a[f"{name}_late"].astype(float).mean()),
                         "late_if_other": float(b[f"{name}_late"].astype(float).mean()),
                         **stratified(part, "c43", f"{name}_late")}
        result[variant] = out
    return result


if __name__ == "__main__":
    month = sys.argv[1]
    st = stops(load(month, ("ICE", "IC", "IRE", "RE", "RB")))
    wanted = set(st.loc[st["train_type"].isin(["ICE", "IC"]), "id"])
    codes = read_codes(month, wanted)
    print("HALTE", len(wanted), "MIT_CODE", len(codes))
    print("MELDUNGEN", json.dumps(analyse_codes(st, codes)))
