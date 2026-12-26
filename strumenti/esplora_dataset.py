"""Elenca i dataset dell'archivio Open-Meteo (data_spatial) e, per quelli interessanti, l'ultima corsa e le variabili."""
import re, json, requests
r = requests.get("https://openmeteo.s3.amazonaws.com/", params={"list-type": "2", "prefix": "data_spatial/", "delimiter": "/"}, timeout=60)
ds = [p.split("/")[1] for p in re.findall(r"<Prefix>([^<]+)</Prefix>", r.text) if p.count("/") == 2]
print("DATASET:", " ".join(ds))
for d in ds:
    if not any(k in d for k in ("aifs", "arpege", "icon_global", "dwd_icon", "gem", "ecmwf", "meteofrance", "knmi", "dmi", "jma", "graphcast", "ukmo", "cma", "bom", "kma", "metno")):
        continue
    try:
        j = requests.get(f"https://openmeteo.s3.amazonaws.com/data_spatial/{d}/latest.json", timeout=30).json()
        v = j.get("variables") or []
        print(f"== {d}: corsa {j.get('reference_time')} · istanti {len(j.get('valid_times') or [])} · fino a {(j.get('valid_times') or ['?'])[-1]}")
        print("   var:", ",".join(sorted(v))[:1500])
    except Exception as e:
        print(f"== {d}: {e}")
