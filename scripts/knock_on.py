"""Hängt die Verspätung eines Zuges mit dem Vorgänger auf demselben Abschnitt zusammen?"""
import numpy as np
import pandas as pd

LATE = 6            # Minuten, ab denen ein Zug als unpünktlich gilt
MIN_GAP, MAX_GAP = 2, 15   # geplanter Abstand zum anderen Zug in Minuten


def runs(st):
    """Eine Zeile je Abschnittsfahrt mit Planabfahrt, Verspätung und Zuwachs."""
    g = st.groupby("ride")
    df = pd.DataFrame({
        "source": g["station_name"].shift(), "target": st["station_name"],
        "planned": g["departure_planned_time"].shift(), "dep": g["dep"].shift(),
        "travel": st["arr"] - g["dep"].shift()})
    df = df[g["train_line_station_num"].diff() == 1].dropna()
    # Gleiche Planzeit auf gleichem Abschnitt: meist gekuppelte Zugteile
    df = df.drop_duplicates(["source", "target", "planned"])
    return df.sort_values(["source", "target", "planned"]).reset_index(drop=True)


def pairs(df, shift):
    """shift=1: Vorgänger (mögliche Wirkung), shift=-1: Nachfolger (Gegenprobe)."""
    g = df.groupby(["source", "target"])
    gap = (df["planned"] - g["planned"].shift(shift)).dt.total_seconds().abs() / 60
    other = g["dep"].shift(shift)
    ok = gap.between(MIN_GAP, MAX_GAP) & other.notna()
    out = df[ok].copy()
    out["other_late"] = other[ok] >= LATE
    out["own_late"] = out["dep"] >= LATE
    out["hour"] = out["planned"].dt.hour
    out["day"] = out["planned"].dt.date
    return out


def stratified(p):
    """Unterschied bei gleichem Abschnitt, gleicher Stunde und gleichem eigenem Status."""
    t = p.groupby(["source", "target", "hour", "own_late", "other_late"])["travel"].agg(
        ["mean", "count"]).unstack("other_late").dropna()
    if t.empty:
        return float("nan")
    weight = np.minimum(t[("count", True)], t[("count", False)])
    return float(np.average(t[("mean", True)] - t[("mean", False)], weights=weight))


def interval(p, n=300, seed=1):
    """95-%-Intervall: ganze Tage werden zufällig neu gezogen."""
    rng = np.random.default_rng(seed)
    days = [part for _, part in p.groupby("day")]
    values = [stratified(pd.concat([days[i] for i in rng.integers(0, len(days), len(days))]))
              for _ in range(n)]
    return [float(v) for v in np.nanpercentile(values, [2.5, 97.5])]


def analyse(st):
    df = runs(st)
    result = {"runs": int(len(df))}
    for name, shift in [("predecessor", 1), ("successor", -1)]:
        p = pairs(df, shift)
        late, ok = p[p["other_late"]], p[~p["other_late"]]
        low, high = interval(p)
        result[name] = {
            "pairs": int(len(p)), "pairs_late": int(len(late)),
            "mean_if_late": float(late["travel"].mean()),
            "mean_if_ok": float(ok["travel"].mean()),
            "difference": stratified(p), "low": low, "high": high}
    return result
