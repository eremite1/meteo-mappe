"""
CLASSIFICA DEI MODELLI SULLA CIRCOLAZIONE (geopotenziale a 500 hPa), 29/12/2026.

Ogni giorno, per ogni modello:
  1. ARCHIVIO: dalla corsa delle 00 UTC si salvano le previsioni a +2, +5 e +10 giorni del geopotenziale a 500 hPa,
     riportate su una griglia di 2,5 gradi sull'Europa (file piccolissimi, nel ramo "verifica-z500").
  2. VERIFICA: per le previsioni che "scadono" oggi alle 00 UTC si calcola la correlazione delle anomalie (ACC)
     con l'analisi ECMWF di oggi, rispetto al clima 1990-2019 di ERA5 (catalogo pubblico WeatherBench 2).
  3. RIEPILOGO: media dell'ACC per modello e scadenza, sia su tutte le date sia solo sulle date in cui TUTTI i
     modelli hanno una previsione (confronto alla pari).

Area di verifica: Europa come nelle statistiche ECMWF (35-75 N, 12,5 W - 42,5 E).
ACC = somma(w f' a') / radice(somma(w f'^2) somma(w a'^2)), con f' e a' anomalie dal clima e w = cos(latitudine).

Uso:  python -m motore.verifica_z500 --cartella /percorso/ramo [--giorno 2026-12-29]
"""
import argparse
import csv
import json
import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np

from . import fonti

VAR = "geopotential_height_500hPa"
LAT = np.arange(35.0, 75.01, 2.5)
LON = np.arange(-12.5, 42.51, 2.5)
RIQ = [-14.0, 44.0, 33.5, 76.5]                       # lon0, lon1, lat0, lat1 (con margine)
SCADENZE = [2, 5, 10]                                 # giorni

# nome sul sito -> (dataset Open-Meteo, ore massime della corsa delle 00)
MODELLI = {
    "ECMWF IFS": ("ecmwf_ifs025", 360),
    "ECMWF AIFS": ("ecmwf_aifs025_single", 360),
    "ECMWF ENS (media)": ("ecmwf_ifs_europe_ensemble", 360),
    "GFS": ("ncep_gfs025", 384),
    "GEFS (media)": ("ncep_hgefs025_ensemble_mean", 384),
    "GEM": ("cmc_gem_gdps_15km_upper_level", 240),
    "UKMO": ("ukmo_global_deterministic_10km", 168),
    "ICON": ("dwd_icon_global_native", 180),
    "ARPEGE": ("meteofrance_arpege_europe", 102),
}
ANALISI = "ecmwf_ifs025"


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%MZ")


def su_griglia(lat, lon, val):
    """Media dei punti del modello in ogni cella da 2,5 gradi (va bene per ogni tipo di griglia)."""
    lat, lon, val = np.asarray(lat), np.asarray(lon), np.asarray(val, dtype=float)
    if val.ndim == 2 and lat.ndim == 1:
        lon, lat = np.meshgrid(lon, lat)
    lat, lon, val = lat.ravel(), lon.ravel(), val.ravel()
    lon = np.where(lon > 180, lon - 360, lon)
    ok = np.isfinite(val)
    iy = np.round((lat[ok] - LAT[0]) / 2.5).astype(int)
    ix = np.round((lon[ok] - LON[0]) / 2.5).astype(int)
    dentro = (iy >= 0) & (iy < LAT.size) & (ix >= 0) & (ix < LON.size)
    s = np.zeros((LAT.size, LON.size))
    n = np.zeros_like(s)
    np.add.at(s, (iy[dentro], ix[dentro]), val[ok][dentro])
    np.add.at(n, (iy[dentro], ix[dentro]), 1)
    with np.errstate(invalid="ignore"):
        g = s / n
    return np.where(n > 0, g, np.nan)


def leggi(dataset, corsa, valido):
    """Geopotenziale a 500 hPa di una corsa per un istante, sulla griglia di verifica (o None)."""
    info = fonti.info_corsa(dataset, iso(corsa))
    if not info or iso(valido) not in set(info.get("valid_times") or []):
        return None
    f = None
    try:
        f = fonti.FileOM(dataset, info, iso(valido))
        if not f.ha(VAR):
            return None
        lat, lon, v = f.leggi(VAR, RIQ)
        g = su_griglia(lat, lon, v)
        return g if np.isfinite(g).mean() > 0.9 else None
    except Exception as e:  # noqa: BLE001
        print(f"  {dataset} {iso(corsa)} -> {iso(valido)}: {type(e).__name__}: {e}", file=sys.stderr)
        return None
    finally:
        if f:
            f.chiudi()


def clima(cartella, giorno):
    """Clima 1991-2020 del geopotenziale a 500 hPa per quel giorno dell'anno, sulla griglia di verifica."""
    z = np.load(os.path.join(cartella, "clima_z500.npz"))
    doy = min(int(giorno.strftime("%j")), 365) - 1
    return z["z"][doy]


def acc(f, a, c):
    w = np.cos(np.radians(LAT))[:, None] * np.ones_like(f)
    ok = np.isfinite(f) & np.isfinite(a) & np.isfinite(c)
    fa, aa, w = (f - c)[ok], (a - c)[ok], w[ok]
    den = np.sqrt((w * fa * fa).sum() * (w * aa * aa).sum())
    return float((w * fa * aa).sum() / den) if den > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cartella", required=True)
    ap.add_argument("--giorno", default="")
    a = ap.parse_args()
    cart = a.cartella
    arch = os.path.join(cart, "previsioni")
    os.makedirs(arch, exist_ok=True)
    oggi = (datetime.strptime(a.giorno, "%Y-%m-%d") if a.giorno else datetime.now(timezone.utc)).replace(
        hour=0, minute=0, second=0, microsecond=0, tzinfo=timezone.utc)

    # 1. archivio: previsioni della corsa di oggi (e di ieri, se oggi non c'e' ancora) che scadranno tra 2, 5, 10 giorni
    for nome, (ds, ore_max) in MODELLI.items():
        for corsa in (oggi, oggi - timedelta(days=1)):
            for g in SCADENZE:
                if g * 24 > ore_max:
                    continue
                f = os.path.join(arch, f"{ds}_{corsa:%Y%m%d}_{g:02d}.npy")
                if os.path.exists(f):
                    continue
                v = leggi(ds, corsa, corsa + timedelta(days=g))
                if v is not None:
                    np.save(f, v.astype(np.float32))
                    print(f"archiviata {nome} corsa {corsa:%d/%m} +{g} giorni")

    # 2. verifica delle previsioni che scadono oggi (e nei 3 giorni prima, se allora l'analisi mancava)
    p_csv = os.path.join(cart, "storico.csv")
    fatte = set()
    righe = []
    if os.path.exists(p_csv):
        with open(p_csv) as fh:
            righe = list(csv.DictReader(fh))
            fatte = {(r["valido"], r["modello"], r["giorni"]) for r in righe}
    for indietro in range(0, 4):
        val = oggi - timedelta(days=indietro)
        an = leggi(ANALISI, val, val)
        if an is None:
            print(f"analisi del {val:%d/%m} non ancora disponibile")
            continue
        c = clima(cart, val)
        for nome, (ds, _) in MODELLI.items():
            for g in SCADENZE:
                chiave = (f"{val:%Y-%m-%d}", nome, str(g))
                if chiave in fatte:
                    continue
                corsa = val - timedelta(days=g)
                f = os.path.join(arch, f"{ds}_{corsa:%Y%m%d}_{g:02d}.npy")
                prev = np.load(f) if os.path.exists(f) else leggi(ds, corsa, val)
                if prev is None:
                    continue
                v = acc(prev.astype(float), an, c)
                if v is not None:
                    righe.append({"valido": chiave[0], "modello": nome, "giorni": str(g), "acc": f"{v:.4f}"})
                    fatte.add(chiave)
                    print(f"ACC {nome} +{g} giorni, valida il {val:%d/%m}: {v:.3f}")
    with open(p_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["valido", "modello", "giorni", "acc"])
        w.writeheader()
        w.writerows(sorted(righe, key=lambda r: (r["valido"], r["modello"], int(r["giorni"]))))

    # 3. riepilogo per il sito: ultimi 90 giorni
    da = f"{oggi - timedelta(days=90):%Y-%m-%d}"
    rec = [r for r in righe if r["valido"] >= da]
    out = {"aggiornato": iso(datetime.now(timezone.utc)), "area": "Europa (35-75 N, 12,5 W - 42,5 E)",
           "clima": "ERA5 1990-2019", "analisi": "ECMWF IFS", "scadenze": {}}
    for g in SCADENZE:
        sub = [r for r in rec if r["giorni"] == str(g)]
        mod = sorted({r["modello"] for r in sub})
        per_data = {}
        for r in sub:
            per_data.setdefault(r["valido"], {})[r["modello"]] = float(r["acc"])
        # confronto alla pari: solo le date in cui hanno tutti i modelli che arrivano a questa scadenza
        tutti = [m for m in mod if sum(1 for d in per_data.values() if m in d) >= 0.5 * len(per_data)]
        comuni = [d for d, x in per_data.items() if all(m in x for m in tutti)]
        classifica = []
        for m in mod:
            vals = [x[m] for x in per_data.values() if m in x]
            pari = [per_data[d][m] for d in comuni if m in per_data[d]]
            classifica.append({"modello": m, "acc": round(float(np.mean(vals)), 3), "n": len(vals),
                               "acc_pari": round(float(np.mean(pari)), 3) if pari and m in tutti else None})
        classifica.sort(key=lambda x: -(x["acc_pari"] if x["acc_pari"] is not None else x["acc"] - 1))
        out["scadenze"][str(g)] = {"classifica": classifica, "date_comuni": len(comuni),
                                   "dal": min(per_data) if per_data else None, "al": max(per_data) if per_data else None}
    with open(os.path.join(cart, "classifica.json"), "w") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False)[:1500])


if __name__ == "__main__":
    main()
