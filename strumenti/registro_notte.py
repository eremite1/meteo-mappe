import requests, datetime as D, collections
H = {"User-Agent": "MeteoNerola-controllo"}
z = D.timezone(D.timedelta(hours=1))
r = requests.get("https://www.meteonerola.it/vue/ultime48h.csv", timeout=60, headers=H)
L = r.text.splitlines(); print("ultime48h righe", len(L), "da", D.datetime.fromtimestamp(int(L[0].split(';')[0]), z), "ultima modifica", r.headers.get("Last-Modified"))
r = requests.get("https://www.meteonerola.it/wp-content/uploads/meteonerola/registro/2026-12.csv", timeout=60, headers=H)
ts = [int(l.split(";")[0]) for l in r.text.splitlines() if l.strip()]
c = collections.Counter(ts); print("righe registro", len(ts), "doppioni", sum(v - 1 for v in c.values() if v > 1))
r = requests.get("https://www.meteonerola.it/wp-content/uploads/meteonerola/registro/recupero.txt", timeout=60, headers=H); print("recupero.txt", r.status_code, r.text[:30])
r = requests.get("https://www.meteonerola.it/wp-content/themes/meteonerola/style.css", timeout=60, headers=H); print([l for l in r.text.splitlines() if "Version" in l][:1])
src = [int(l.split(';')[0]) for l in L]
for a, b in [(D.datetime(2026,12,11,22,0,tzinfo=z), D.datetime(2026,12,11,23,0,tzinfo=z)), (D.datetime(2026,12,14,16,45,tzinfo=z), D.datetime(2026,12,14,17,20,tzinfo=z))]:
    print("stazione", a, [D.datetime.fromtimestamp(t, z).strftime("%H:%M") for t in src if a.timestamp() <= t <= b.timestamp()])
