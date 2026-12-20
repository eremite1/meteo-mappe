import requests
H = {"User-Agent": "MeteoNerola-controllo"}
for u in ["https://www.meteonerola.it/grafici/", "https://www.meteonerola.it/grafici/estrazione.php",
          "https://www.meteonerola.it/vue/", "https://www.meteonerola.it/grafici/dati.txt", "https://www.meteonerola.it/template/"]:
    try:
        r = requests.get(u, timeout=60, headers=H)
        print("==", u, r.status_code, len(r.text)); print(r.text[:1500].replace("\n", " | "))
    except Exception as e:
        print("==", u, e)
