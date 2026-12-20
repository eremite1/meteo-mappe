import requests, datetime as D
H = {"User-Agent": "MeteoNerola-controllo"}
r = requests.get("https://www.meteonerola.it/vue/ultime48h.csv", timeout=60, headers=H); print("ultime48h", r.status_code, r.text[:200].replace("\n"," | "))
r = requests.get("https://www.meteonerola.it/?mn_registra=1", timeout=60, headers=H); print("registra:", r.text[:200])
r = requests.get("https://www.meteonerola.it/wp-content/uploads/meteonerola/registro/2026-12.csv", timeout=60, headers=H)
z = D.timezone(D.timedelta(hours=1))
ts = sorted({int(l.split(";")[0]) for l in r.text.splitlines() if l.strip()})
for a, b in zip(ts, ts[1:]):
    if b - a > 900 and b > 1797000000:
        print("buco", D.datetime.fromtimestamp(a, z), "->", D.datetime.fromtimestamp(b, z))
print("righe stanotte 1:45-6:40:", sum(1 for t in ts if D.datetime(2026,12,20,1,45,tzinfo=z).timestamp() < t < D.datetime(2026,12,20,6,40,tzinfo=z).timestamp()))
