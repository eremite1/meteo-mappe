import requests, datetime as D
r = requests.get("https://www.meteonerola.it/wp-content/uploads/meteonerola/registro/2026-12.csv", timeout=60, headers={"User-Agent": "MeteoNerola-controllo"})
print("codice", r.status_code)
righe = [l.split(";") for l in r.text.splitlines() if l.strip()]
z = D.timezone(D.timedelta(hours=1))
prec = None
for p in righe:
    t = D.datetime.fromtimestamp(int(p[0]), z)
    if D.datetime(2026, 12, 19, 22, tzinfo=z) <= t <= D.datetime(2026, 12, 20, 9, 30, tzinfo=z):
        buco = f"  <-- buco di {int((t - prec).total_seconds() // 60)} min" if prec and (t - prec).total_seconds() > 900 else ""
        print(t.strftime("%d %H:%M"), p[1:4], buco)
        prec = t
x = requests.get("https://www.meteonerola.it/vue/raspberry.xml", timeout=60).text
print("raspberry.xml:", x[:400])
