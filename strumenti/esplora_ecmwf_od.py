"""ECMWF open data: campi dei membri (pf/cf) dell'ensemble, dimensioni e ore."""
import json, requests, re, collections
u = "https://data.ecmwf.int/forecasts/20261214/12z/ifs/0p25/enfo/"
for st in ("24h", "240h", "360h"):
    t = requests.get(u + f"20261214120000-{st}-enfo-ef.index", timeout=30).text.splitlines()
    c = collections.Counter(); L = collections.defaultdict(int)
    for l in t:
        j = json.loads(l)
        k = f"{j['type']}:{j['param']}@{j.get('levelist','sfc')}"
        c[k] += 1; L[k] += j["_length"]
    sel = {k: (c[k], round(L[k] / 1e6, 1)) for k in c if any(p in k for p in ("gh@500", "t@850", "msl@", "2t@"))}
    print(st, "totale campi", len(t), sel)
r = requests.get("https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/20261214/12z/ifs/0p25/enfo/20261214120000-24h-enfo-ef.index", timeout=30)
print("S3", r.status_code)
