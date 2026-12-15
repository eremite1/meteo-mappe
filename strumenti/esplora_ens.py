"""Quali dati ensemble ci sono su Open-Meteo (variabili e ore di previsione)."""
import json, re, requests
for d in ["ecmwf_ifs_europe_ensemble", "ecmwf_ifs025_ensemble", "ecmwf_ifs025_ensemble_mean", "ecmwf_ifs_ensemble_mean",
          "ncep_hgefs025_ensemble_mean", "ncep_gefs025_ensemble_mean", "dwd_icon_eu_eps", "dwd_icon_eps", "ukmo_global_ensemble_20km",
          "ncep_gefs05", "ncep_gefs025"]:
    try:
        r = requests.get(f"https://openmeteo.s3.amazonaws.com/data_spatial/{d}/latest.json", timeout=30)
        if r.status_code != 200:
            print(d, "NON C'E'", r.status_code); continue
        j = r.json()
        v = j.get("variables", [])
        vt = j.get("valid_times", [])
        base = sorted({re.sub(r"_member\d+$", "", x) for x in v})
        print(f"== {d}: corsa {j.get('reference_time')} istanti {len(vt)} da {vt[:1]} a {vt[-1:]} variabili {len(v)}")
        print("   ", [x for x in base if any(k in x for k in ("500", "850", "pressure_msl", "temperature_2m", "precip", "gust"))])
    except Exception as e:
        print(d, "errore", e)
