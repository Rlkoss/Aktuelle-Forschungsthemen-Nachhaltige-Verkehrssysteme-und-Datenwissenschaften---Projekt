"""Sucht in den Rohdaten eines Tages nach Meldungscodes zu Verspätungsgründen."""
import sys
import xml.etree.ElementTree as ET
from collections import Counter

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files

REPO = "piebro/deutsche-bahn-data"


def main(day):
    year, month, dom = (int(x) for x in day.split("-"))
    prefix = f"raw_data/year={year}/month={month}/day={dom}/"
    files = sorted(f for f in list_repo_files(REPO, repo_type="dataset") if f.startswith(prefix))
    print("DATEIEN", len(files))
    apis, types, attrs = Counter(), Counter(), Counter()
    codes, seen, broken, sample = Counter(), set(), 0, None
    for name in files:
        path = hf_hub_download(REPO, name, repo_type="dataset", local_dir="data")
        for batch in pq.ParquetFile(path).iter_batches(
                batch_size=500, columns=["api_name", "response_data"]):
            for api, text in zip(*(c.to_pylist() for c in batch.columns)):
                apis[api] += 1
                if not text or not text.lstrip().startswith("<"):
                    continue
                try:
                    root = ET.fromstring(text)
                except ET.ParseError:
                    broken += 1
                    continue
                for stop in root.iter("s"):
                    for m in stop.iter("m"):
                        kind, code = m.get("t"), m.get("c")
                        attrs.update(m.attrib.keys())
                        # Jede Kombination aus Halt, Art und Code nur einmal zählen
                        key = (stop.get("id"), kind, code)
                        if key in seen:
                            continue
                        seen.add(key)
                        types[kind] += 1
                        if code:
                            codes[(kind, code)] += 1
                        if sample is None and kind == "d":
                            sample = ET.tostring(m, encoding="unicode").strip()
    stops_total = len({k[0] for k in seen})
    delayed = len({k[0] for k in seen if k[1] == "d"})
    print("ABFRAGEN", dict(apis), "FEHLERHAFT", broken)
    print("ATTRIBUTE", dict(attrs))
    print("ARTEN", dict(types))
    print("HALTE_MIT_MELDUNG", stops_total, "MIT_VERSPAETUNGSGRUND", delayed)
    print("CODES", [(k, c, n) for (k, c), n in codes.most_common() if k == "d"])
    print("BEISPIEL", sample)


if __name__ == "__main__":
    main(sys.argv[1])
