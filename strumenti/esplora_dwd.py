"""Quali modelli DWD ci sono su Open-Meteo (data_spatial) e a che corsa sono fermi."""
import json, requests
L = requests.get("https://openmeteo.s3.amazonaws.com/?list-type=2&prefix=data_spatial/&delimiter=/", timeout=60).text
import re
ds = re.findall(r"<Prefix>data_spatial/([^<]+)/</Prefix>", L)
print("dataset:", " ".join(ds))
for d in ds:
    if "dwd" in d or "icon" in d:
        for f in ("latest.json", "in-progress.json"):
            r = requests.get(f"https://openmeteo.s3.amazonaws.com/data_spatial/{d}/{f}", timeout=60)
            if r.ok:
                j = r.json(); print(d, f, j.get("reference_time"), "vars:", len(j.get("variables", [])), "ore:", len(j.get("valid_times", [])))
            else:
                print(d, f, r.status_code)
