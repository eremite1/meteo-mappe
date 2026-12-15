import time, requests, json
p = "20261214/12z/ifs/0p25/enfo/20261214120000-240h-enfo-ef"
for b in ["https://data.ecmwf.int/forecasts/", "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/",
          "https://storage.googleapis.com/ecmwf-open-data/", "https://ai4edataeuwest.blob.core.windows.net/ecmwf/"]:
    try:
        t0 = time.time(); r = requests.get(b + p + ".index", timeout=60); ti = time.time() - t0
        if r.status_code != 200:
            print(b, "indice", r.status_code); continue
        righe = [json.loads(l) for l in r.text.splitlines()]
        sel = [j for j in righe if j["param"] == "gh" and j.get("levelist") == "500"]
        o = min(j["_offset"] for j in sel); n = max(j["_offset"] + j["_length"] for j in sel) - o
        t0 = time.time(); rr = requests.get(b + p + ".grib2", headers={"Range": f"bytes={o}-{o+n-1}"}, timeout=300)
        dt = time.time() - t0
        print(b, rr.status_code, f"{len(rr.content)/1e6:.1f} MB in {dt:.1f} s = {len(rr.content)/1e6/dt:.1f} MB/s, indice {ti:.1f}s, contiguo={n<30e6}")
    except Exception as e:
        print(b, "errore", e)
