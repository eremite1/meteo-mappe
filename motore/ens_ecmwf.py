"""Spread di ECMWF ENS fino all'ultima ora (360 h) dai dati aperti di ECMWF (data.ecmwf.int).

Open-Meteo pubblica l'ensemble ECMWF solo fino a 144 ore e senza le quote (500 e 850 hPa). Qui si scaricano
direttamente da ECMWF i 50 membri dell'ensemble (solo i 4 campi che servono, con richieste "a pezzi") e si calcola
lo spread (deviazione standard tra i membri) e la media:

    spread_z500         geopotenziale a 500 hPa (dam) · isoipse della media
    spread_t850         temperatura a 850 hPa (°C)    · isoterme della media
    spread_pressione    pressione al suolo (hPa)      · isobare della media
    spread_temperatura  temperatura a 2 m (°C)

Corse delle 00 e delle 12 UTC (arrivano a 360 h): ogni 6 ore fino a 144 h, poi ogni 12 ore.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

from . import genera as G
from .catalogo import PARAMETRI

BASE = "https://storage.googleapis.com/ecmwf-open-data"   # copia su Google Cloud: molto piu' veloce di data.ecmwf.int
CAMPI = {  # parametro ECMWF@livello -> (id della mappa, conversione del valore, passo isolinee italia/europa, colore isolinee)
    "gh@500": ("spread_z500", lambda x: x / 10.0, (2, 4), "#1a1a1a"),
    "t@850": ("spread_t850", lambda x: x - 273.15, (2, 4), "#17375e"),
    "msl@sfc": ("spread_pressione", lambda x: x / 100.0, (2, 4), "#1a1a1a"),
    "2t@sfc": ("spread_temperatura", lambda x: x - 273.15, (None, None), None),
}
PARAM = {p["id"]: p for p in PARAMETRI}
MARGINE = 3.0


def passi():
    return list(range(0, 145, 6)) + list(range(156, 361, 12))


def _get(url, **kw):
    for prova in range(4):
        try:
            r = requests.get(url, timeout=120, **kw)
            if r.status_code in (200, 206):
                return r
        except requests.RequestException:
            pass
    return None


def trova_corsa():
    """Ultima corsa 00/12 UTC che ha gia' l'ultima ora (360 h)."""
    ora = datetime.now(timezone.utc)
    for k in range(0, 6):
        c = (ora - timedelta(hours=12 * k)).replace(minute=0, second=0, microsecond=0)
        c = c.replace(hour=0 if c.hour < 12 else 12)
        url = f"{BASE}/{c:%Y%m%d}/{c:%H}z/ifs/0p25/enfo/{c:%Y%m%d%H}0000-360h-enfo-ef.index"
        try:
            if requests.head(url, timeout=30).status_code == 200:
                return c
        except requests.RequestException:
            pass
    return None


def _scarica_passo(corsa, h, riquadro):
    """Membri dei 4 campi per l'ora h, ritagliati sul riquadro. -> {campo: (lat, lon, pila[membri, y, x])}"""
    import pygrib
    pref = f"{BASE}/{corsa:%Y%m%d}/{corsa:%H}z/ifs/0p25/enfo/{corsa:%Y%m%d%H}0000-{h}h-enfo-ef"
    r = _get(pref + ".index")
    if r is None:
        return None
    pezzi = []
    for riga in r.text.splitlines():
        j = json.loads(riga)
        k = f"{j['param']}@{j.get('levelist', 'sfc')}"
        if k in CAMPI and j.get("type") in ("pf", "cf"):
            pezzi.append((j["_offset"], j["_length"], k))
    pezzi.sort()
    # pezzi attaccati uno all'altro -> una sola richiesta
    gruppi = []
    for o, n, k in pezzi:
        if gruppi and gruppi[-1][0] + gruppi[-1][1] == o and gruppi[-1][1] < 60e6:
            gruppi[-1][1] += n
        else:
            gruppi.append([o, n])
    lo0, lo1, la0, la1 = riquadro
    out = {}
    for o, n in gruppi:
        rr = _get(pref + ".grib2", headers={"Range": f"bytes={o}-{o + n - 1}"})
        if rr is None:
            return None
        tmp = f"/tmp/ens_{os.getpid()}_{h}_{o}.grib2"
        with open(tmp, "wb") as fh:
            fh.write(rr.content)
        with pygrib.open(tmp) as gr:
            for m in gr:
                k = f"{m.shortName}@{m.level if m.typeOfLevel == 'isobaricInhPa' else 'sfc'}"
                if k not in CAMPI:
                    continue
                v = m.values
                la, lo = m.latlons()
                lat1, lon1 = la[:, 0], lo[0, :]
                lon1 = np.where(lon1 > 180, lon1 - 360, lon1)
                ordine = np.argsort(lon1)
                lon1, v = lon1[ordine], v[:, ordine]
                if lat1[0] > lat1[-1]:
                    lat1, v = lat1[::-1], v[::-1]
                iy = (lat1 >= la0 - MARGINE) & (lat1 <= la1 + MARGINE)
                ix = (lon1 >= lo0 - MARGINE) & (lon1 <= lo1 + MARGINE)
                out.setdefault(k, [lat1[iy], lon1[ix], []])[2].append(np.asarray(v[np.ix_(iy, ix)], np.float32))
        os.remove(tmp)
    return {k: (a, b, np.stack(c)) for k, (a, b, c) in out.items() if len(c) >= 10}


def _su_area(lat, lon, campo, la_a, lo_a):
    from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((lat, lon), campo, bounds_error=False, fill_value=np.nan)
    LA, LO = np.meshgrid(la_a, lo_a, indexing="ij")
    return f(np.stack([LA, LO], axis=-1))


def esegui(aree, uscita):
    """Disegna gli spread di ECMWF ENS per le aree (italia, europa). -> (risultati, errori, corsa)"""
    from scipy.ndimage import gaussian_filter
    from .disegno import Disegnatore
    aree = [a for a in aree if a in ("italia", "europa")]
    if not aree:
        return [], [], None
    corsa = trova_corsa()
    if corsa is None:
        return [], ["ECMWF open data: nessuna corsa completa trovata"], None
    G.log(f"ECMWF ENS (dati aperti ECMWF): corsa {corsa:%Y-%m-%d %H} UTC, spread fino a 360 h")
    griglie = {a: G.griglia_area(a) for a in aree}
    riq = [min(griglie[a][1].min() for a in aree), max(griglie[a][1].max() for a in aree),
           min(griglie[a][0].min() for a in aree), max(griglie[a][0].max() for a in aree)]
    dis = {a: Disegnatore(a, griglie[a][0], griglie[a][1], None) for a in aree}
    risultati, errori = [], []

    def scarica(h):
        try:
            return h, _scarica_passo(corsa, h, riq), None
        except Exception as e:  # noqa: BLE001
            return h, None, f"ecmwf-od +{h}h: {type(e).__name__}: {e}"

    def fai(h, d):
        # (il disegno resta nel processo principale: matplotlib non va usato da piu' thread insieme)
        ris, err = [], []
        if not d:
            return ris, [f"ecmwf-od +{h}h: dati mancanti"]
        t = corsa + timedelta(hours=h)
        data, ora_utc = G.testo_ora(t)
        for k, (pid, conv, passo, colore) in CAMPI.items():
            if k not in d:
                continue
            lat, lon, pila = d[k]
            pila = conv(pila)
            s = np.nanstd(pila, axis=0)
            mu = np.nanmean(pila, axis=0)
            p = PARAM[pid]
            for a in aree:
                try:
                    la_a, lo_a = griglie[a]
                    sa = gaussian_filter(np.nan_to_num(_su_area(lat, lon, s, la_a, lo_a)), 1.0)
                    contorni = extra = None
                    pa = passo[0 if a == "italia" else 1]
                    if pa:
                        ma = gaussian_filter(np.nan_to_num(_su_area(lat, lon, mu, la_a, lo_a)), 1.5)
                        contorni = (ma, None, pa)
                        extra = dict(colore_contorni=colore, spessore_contorni=1.0, testo_contorni=8)
                    nome = f"{pid}_h{h:03d}.png"
                    info = (f"Modello ECMWF ENS (0,25° · 50 membri, dati aperti ECMWF) · corsa {corsa:%d/%m %H} UTC · "
                            f"ora italiana ({ora_utc})")
                    os.makedirs(os.path.join(uscita, a), exist_ok=True)
                    dis[a].disegna(os.path.join(uscita, a, nome), sa, p, "ECMWF ENS", data, f"+{h}h", info,
                                   contorni=contorni, extra=extra)
                    ris.append((a, pid, nome, h, t.strftime("%Y-%m-%dT%H:%MZ")))
                except Exception as e:  # noqa: BLE001
                    err.append(f"ecmwf-od {a}/{pid}/+{h}h: {type(e).__name__}: {e}")
        return ris, err

    tutti = passi()
    with ThreadPoolExecutor(max_workers=4) as ex:
        for i in range(0, len(tutti), 4):                 # 4 ore alla volta: scarico in parallelo, poi disegno
            for h, d, e in ex.map(scarica, tutti[i:i + 4]):
                if e:
                    errori.append(e)
                    continue
                ris, err = fai(h, d)
                risultati += ris
                errori += err
    G.log(f"ECMWF ENS (dati aperti): {len(risultati)} mappe di spread, {len(errori)} errori")
    return risultati, errori, corsa
