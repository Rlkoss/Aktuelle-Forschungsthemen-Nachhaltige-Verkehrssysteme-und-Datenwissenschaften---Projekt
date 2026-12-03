"""Hängt die Verspätung eines Zuges mit dem Vorgänger auf demselben Abschnitt zusammen?"""
import numpy as np
import pandas as pd

LATE = 6            # Minuten, ab denen ein Zug als unpünktlich gilt
MIN_GAP, MAX_GAP = 2, 15   # geplanter Abstand zum anderen Zug in Minuten


def runs(st):
    """Eine Zeile je Abschnittsfahrt mit Planabfahrt, Verspätungen und Zuwächsen."""
    g = st.groupby("ride")
    arr_source = g["arr"].shift()
    df = pd.DataFrame({
        "source": g["station_name"].shift(), "target": st["station_name"],
        "planned": g["departure_planned_time"].shift(), "dep": g["dep"].shift(),
        "arr_source": arr_source,
        "travel": st["arr"] - g["dep"].shift(),    # Zuwachs während der Fahrt
        "wait": g["dep"].shift() - arr_source})    # Zuwachs vor der Abfahrt
    df = df[g["train_line_station_num"].diff() == 1]
    df = df.dropna(subset=["source", "planned", "dep", "travel"])
    # Gleiche Planzeit auf gleichem Abschnitt: meist gekuppelte Zugteile
    df = df.drop_duplicates(["source", "target", "planned"])
    return df.sort_values(["source", "target", "planned"]).reset_index(drop=True)


def pairs(df, shift, outcome):
    """shift=1: Vorgänger (mögliche Wirkung), shift=-1: Nachfolger (Gegenprobe)."""
    g = df.groupby(["source", "target"])
    gap = (df["planned"] - g["planned"].shift(shift)).dt.total_seconds().abs() / 60
    other = g["dep"].shift(shift)
    ok = gap.between(MIN_GAP, MAX_GAP) & other.notna() & df[outcome].notna()
    out = df[ok].copy()
    out["value"] = out[outcome]
    out["other_late"] = other[ok] >= LATE
    # Eigener Status vor dem gemessenen Zeitraum
    own = "dep" if outcome == "travel" else "arr_source"
    out["own_late"] = out[own] >= LATE
    out["hour"] = out["planned"].dt.hour
    out["day"] = out["planned"].dt.date
    return out


def compare(p, n=500, seed=1):
    """Gewichteter Unterschied bei gleichem Abschnitt, gleicher Stunde und gleichem
    eigenem Status, mit 95-%-Intervall durch zufälliges Neuziehen ganzer Tage."""
    stratum = p.groupby(["source", "target", "hour", "own_late"]).ngroup().to_numpy()
    cell = 2 * stratum + p["other_late"].to_numpy().astype(int)
    day = pd.factorize(p["day"])[0]
    cells = pd.DataFrame({"day": day, "cell": cell, "value": p["value"].to_numpy()}
                         ).groupby(["day", "cell"])["value"].agg(["sum", "count"]).reset_index()
    size, days = 2 * (stratum.max() + 1), day.max() + 1

    def difference(weight):
        w = weight[cells["day"].to_numpy()]
        total = np.bincount(cells["cell"], w * cells["sum"], size).reshape(-1, 2)
        count = np.bincount(cells["cell"], w * cells["count"], size).reshape(-1, 2)
        both = (count > 0).all(axis=1)
        if not both.any():
            return np.nan
        mean = total[both] / count[both]
        return np.average(mean[:, 1] - mean[:, 0], weights=count[both].min(axis=1))

    rng = np.random.default_rng(seed)
    values = [difference(np.bincount(rng.integers(0, days, days), minlength=days))
              for _ in range(n)]
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(difference(np.ones(days))), float(low), float(high)


def analyse(st, outcomes=("travel", "wait")):
    df = runs(st)
    result = {"runs": int(len(df))}
    for outcome in outcomes:
        result[outcome] = {}
        for name, shift in [("predecessor", 1), ("successor", -1)]:
            p = pairs(df, shift, outcome)
            diff, low, high = compare(p)
            result[outcome][name] = {
                "pairs": int(len(p)), "pairs_late": int(p["other_late"].sum()),
                "difference": diff, "low": low, "high": high}
    return result
