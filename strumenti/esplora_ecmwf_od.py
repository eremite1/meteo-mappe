"""ECMWF open data: quali medie/spread (em/es) dell'ensemble ci sono e fino a quante ore."""
import json, requests, datetime as D
b = "https://data.ecmwf.int/forecasts"
oggi = D.datetime.utcnow()
for g in range(0, 2):
    d = (oggi - D.timedelta(days=g)).strftime("%Y%m%d")
    for hh in ("12", "00"):
        u = f"{b}/{d}/{hh}z/ifs/0p25/enfo/"
        r = requests.get(u, timeout=30)
        print(u, r.status_code)
        if r.status_code != 200:
            continue
        import re
        nomi = sorted(set(re.findall(r'href="[^"]*?([^"/]+\.index)"', r.text)))
        print(len(nomi), nomi[:3], nomi[-3:])
        for n in [x for x in nomi if "-ef." in x][:1] + [x for x in nomi if "-ef." in x][-1:]:
            t = requests.get(u + n, timeout=30).text.splitlines()
            tipi = {}
            for l in t:
                j = json.loads(l)
                if j.get("type") in ("em", "es"):
                    tipi.setdefault(j["type"], set()).add(f"{j['param']}@{j.get('levelist','sfc')}")
                else:
                    tipi.setdefault(j.get("type"), set())
            print(n, {k: sorted(v) for k, v in tipi.items()})
        raise SystemExit
