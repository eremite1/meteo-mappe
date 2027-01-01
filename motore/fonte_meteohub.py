"""
Modelli dell'Agenzia ItaliaMeteo su MeteoHub (dati aperti, scaricamento diretto senza registrazione):
  https://meteohub.agenziaitaliameteo.it/nwp/<CARTELLA>/<YYYYMMDDHH>/<VARIABILE>/<CARTELLA>_<YYYYMMDDHH>_<livello>.grib
Ogni file GRIB2 contiene una variabile a un livello, con tutte le scadenze (un messaggio per ora).

- MOLOCH_AIM: MOLOCH (CNR-ISAC) a ~1 km, griglia ruotata, 72 ore, corse delle 00 e delle 12 (uscita irregolare).
- ICON_2I_RUC: ICON-2I "Rapid Update Cycle", griglia regolare 0,025 x 0,02 gradi, una corsa ogni 3 ore, 24 ore.

I nomi vengono tradotti in quelli di Open-Meteo usati dal resto del programma, con le stesse unità
(temperature in °C, vento in m/s, pressione in hPa, pioggia in mm nell'intervallo, nuvole in %).
"""
import os
import re
import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import requests

BASE = "https://meteohub.agenziaitaliameteo.it/nwp/"
CACHE = os.environ.get("METEOHUB_CACHE", "/tmp/meteohub")

K = lambda a: a - 273.15
HPA = lambda a: a / 100.0
GPM = lambda a: a / 9.80665
PERC = lambda a: np.clip(a * (100.0 if np.nanmax(a) <= 1.01 else 1.0), 0, 100)

# nome Open-Meteo -> lista di (cartella variabile, livello nel nome del file, conversione, modo)
# modo: "ist" = valore istantaneo; "acc" = cumulato dall'inizio (si fa la differenza con l'ora prima);
# più elementi nella lista = somma.
def _livelli(var, conv, om):
    return {f"{om}_{l}hPa": [(var, f"isobaricInhPa-{l}", conv, "ist")] for l in (925, 850, 700, 500, 300, 250)}


VAR_MOLOCH = {
    "temperature_2m": [("T_2M", "heightAboveGround-2", K, "ist")],
    "dew_point_2m": [("TD_2M", "heightAboveGround-2", K, "ist")],
    "relative_humidity_2m": [("RELHUM_2M", "heightAboveGround-2", None, "ist")],
    "pressure_msl": [("PMSL", "meanSea-0", HPA, "ist")],
    "wind_u_component_10m": [("U_10M", "heightAboveGround-10", None, "ist")],
    "wind_v_component_10m": [("V_10M", "heightAboveGround-10", None, "ist")],
    "wind_gusts_10m": [("gust", "surface-0", None, "ist")],
    "cloud_cover": [("CLCT", "surface-0", PERC, "ist")],
    "cloud_cover_low": [("lcc", "surface-0", PERC, "ist")],
    "cloud_cover_mid": [("mcc", "surface-0", PERC, "ist")],
    "cloud_cover_high": [("hcc", "surface-0", PERC, "ist")],
    "precipitation": [("unknown", "surface-0", None, "acc")],
    "cape": [("CAPE_CON", "surface-0", None, "ist")],
    "convective_inhibition": [("CIN", "surface-0", None, "ist")],
    "freezing_level_height": [("h", "isothermZero-0", None, "ist")],
}
for _v, _c, _om in (("T", K, "temperature"), ("GH", None, "geopotential_height"),
                    ("U", None, "wind_u_component"), ("V", None, "wind_v_component")):
    VAR_MOLOCH.update(_livelli(_v, _c, _om))

VAR_RUC = {
    "temperature_2m": [("T_2M", "heightAboveGround-2", K, "ist")],
    "dew_point_2m": [("TD_2M", "heightAboveGround-2", K, "ist")],
    "pressure_msl": [("PMSL", "meanSea-0", HPA, "ist")],
    "wind_u_component_10m": [("U_10M", "heightAboveGround-10", None, "ist")],
    "wind_v_component_10m": [("V_10M", "heightAboveGround-10", None, "ist")],
    "wind_gusts_10m": [("VMAX_10M", "heightAboveGround-10", None, "ist")],
    "cloud_cover": [("CLCT", "surface-0", PERC, "ist")],
    "cloud_cover_low": [("CLCL", "surface-0", PERC, "ist")],
    "cloud_cover_mid": [("CLCM", "surface-0", PERC, "ist")],
    "cloud_cover_high": [("CLCH", "surface-0", PERC, "ist")],
    "precipitation": [("TOT_PREC", "surface-0", None, "acc")],
    "showers": [("RAIN_CON", "surface-0", None, "acc"), ("SNOW_CON", "surface-0", None, "acc")],
    "snowfall_water_equivalent": [("SNOW_GSP", "surface-0", None, "acc"), ("SNOW_CON", "surface-0", None, "acc")],
    "cape": [("CAPE_ML", "surface-0", None, "ist")],
    "convective_inhibition": [("CIN_ML", "surface-0", None, "ist")],
    "lightning_potential": [("LPI", "surface-0", None, "ist")],
    "freezing_level_height": [("HZEROCL", "isothermZero-0", None, "ist")],
    "snowfall_height": [("SNOWLMT", "isothermZero-0", None, "ist")],
    "total_column_integrated_water_vapour": [("TQV", "surface-0", None, "ist")],
}
for _v, _c, _om in (("T", K, "temperature"), ("FI", GPM, "geopotential_height"), ("RELHUM", None, "relative_humidity"),
                    ("U", None, "wind_u_component"), ("V", None, "wind_v_component")):
    VAR_RUC.update(_livelli(_v, _c, _om))

MODELLI = {
    "meteohub_moloch": dict(cartella="MOLOCH_AIM", ore=72, ogni=12, var=VAR_MOLOCH, bbox=[34.0, 3.0, 49.0, 22.0]),
    "meteohub_ruc": dict(cartella="ICON_2I_RUC", ore=24, ogni=3, var=VAR_RUC, bbox=[33.7, 3.0, 48.9, 22.0]),
}

_sess = requests.Session()
_sess.headers["User-Agent"] = "MeteoNerola/1.0 (+https://www.meteonerola.it)"
_lock = threading.Lock()
_lock_file = {}
_elenchi = {}
_indici = {}
_griglie = {}
_alberi = {}


def _get(url, **k):
    for t in range(4):
        try:
            r = _sess.get(url, timeout=k.pop("timeout", 60), **k)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception:
            if t == 3:
                raise
            time.sleep(5 * (t + 1))


def _elenco(url):
    """Voci (nome, data) di un indice di cartella; in memoria per tutta l'esecuzione."""
    with _lock:
        if url in _elenchi:
            return _elenchi[url]
    r = _get(url)
    voci = []
    if r is not None:
        for nome, data in re.findall(r'<a href="([^"?/][^"?]*)">[^<]*</a>\s+(\d{2}-\w{3}-\d{4} \d{2}:\d{2})', r.text):
            try:
                voci.append((nome, datetime.strptime(data, "%d-%b-%Y %H:%M")))
            except ValueError:
                voci.append((nome, None))
    with _lock:
        _elenchi[url] = voci
    return voci


def _info(m, corsa_dt):
    return {
        "reference_time": corsa_dt.strftime("%Y-%m-%dT%H:00:00Z"),
        "valid_times": [(corsa_dt + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%MZ") for h in range(1, m["ore"] + 1)],
        "completed": True,
        "bbox": m["bbox"],
        "nativa": False, "ridotta": False, "ordine": 0,
        "crs_wkt": "MeteoHub " + m["cartella"],
    }


def _url_file(m, corsa, var, liv):
    return f"{BASE}{m['cartella']}/{corsa}/{var}/{m['cartella']}_{corsa}_{liv}.grib"


def _completo(url, messaggi):
    """Il file c'è ed è lungo quanto (messaggi) x (lunghezza del primo messaggio GRIB2)?"""
    try:
        r = _sess.get(url, headers={"Range": "bytes=0-15"}, timeout=30)
        if r.status_code not in (200, 206) or r.content[:4] != b"GRIB":
            return False
        lung = int.from_bytes(r.content[8:16], "big")
        h = _sess.head(url, timeout=30)
        tot = int(h.headers.get("Content-Length", 0))
        return lung > 0 and tot >= lung * messaggi * 0.97
    except Exception:
        return False


_pronte = {}


def _pronta(m, corsa):
    """Una corsa è pronta quando temperatura, pressione e pioggia hanno tutte le scadenze."""
    if (m["cartella"], corsa) not in _pronte:
        v = m["var"]
        ok = all(_completo(_url_file(m, corsa, v[n][0][0], v[n][0][1]), m["ore"] + 1)
                 for n in ("temperature_2m", "pressure_msl", "precipitation"))
        _pronte[(m["cartella"], corsa)] = ok
    return _pronte[(m["cartella"], corsa)]


def ultimo(dataset):
    m = MODELLI[dataset]
    try:
        corse = sorted(n.rstrip("/") for n, _ in _elenco(f"{BASE}{m['cartella']}/") if re.match(r"\d{10}/?$", n))
        for c in reversed(corse):
            if _pronta(m, c):
                return _info(m, datetime.strptime(c, "%Y%m%d%H").replace(tzinfo=timezone.utc))
    except Exception as e:
        print(f"MeteoHub {m['cartella']}: elenco non disponibile: {e}", flush=True)
    return None


def info_corsa(dataset, corsa, base=None):
    if base and base["reference_time"][:13] == corsa[:13]:
        return base
    m = MODELLI[dataset]
    c = corsa[:4] + corsa[5:7] + corsa[8:10] + corsa[11:13]
    nomi = [n.rstrip("/") for n, _ in _elenco(f"{BASE}{m['cartella']}/")]
    if c not in nomi or not _pronta(m, c):
        return None
    return _info(m, datetime.strptime(c, "%Y%m%d%H").replace(tzinfo=timezone.utc))


def _scarica(url):
    """Scarica un file GRIB intero su disco (una sola volta per esecuzione) e ne indicizza i messaggi per scadenza."""
    with _lock:
        lk = _lock_file.setdefault(url, threading.Lock())
    with lk:
        if url in _indici:
            return _indici[url]
        import eccodes
        dest = os.path.join(CACHE, url.split("/nwp/")[1].replace("/", "_"))
        os.makedirs(CACHE, exist_ok=True)
        if not os.path.exists(dest):
            for t in range(4):
                try:
                    with _sess.get(url, stream=True, timeout=(20, 300)) as r:
                        if r.status_code == 404:
                            _indici[url] = None
                            return None
                        r.raise_for_status()
                        with open(dest + ".tmp", "wb") as f:
                            for pezzo in r.iter_content(8 << 20):
                                f.write(pezzo)
                    os.replace(dest + ".tmp", dest)
                    break
                except Exception:
                    if t == 3:
                        raise
                    time.sleep(10 * (t + 1))
        idx = {}
        with open(dest, "rb") as f:
            while True:
                pos = f.tell()
                g = eccodes.codes_grib_new_from_file(f)
                if g is None:
                    break
                try:
                    s = str(eccodes.codes_get_string(g, "endStep")).strip()
                    if s.endswith("m"):
                        ore = int(s[:-1] or 0) // 60
                    else:
                        ore = int(s.rstrip("h") or 0)
                    idx[ore] = pos
                    if "griglia" not in idx:
                        idx["griglia"] = _griglia(g)
                finally:
                    eccodes.codes_release(g)
        idx["file"] = dest
        _indici[url] = idx
        return idx


def _griglia(g):
    import eccodes
    tipo = eccodes.codes_get(g, "gridType")
    ni, nj = eccodes.codes_get(g, "Ni"), eccodes.codes_get(g, "Nj")
    if tipo == "regular_ll":
        la1 = eccodes.codes_get(g, "latitudeOfFirstGridPointInDegrees")
        la2 = eccodes.codes_get(g, "latitudeOfLastGridPointInDegrees")
        lo1 = eccodes.codes_get(g, "longitudeOfFirstGridPointInDegrees")
        lo2 = eccodes.codes_get(g, "longitudeOfLastGridPointInDegrees")
        lo1 = lo1 - 360 if lo1 > 180 else lo1
        lo2 = lo2 - 360 if lo2 > 180 else lo2
        return ("regolare", ni, nj, np.linspace(la1, la2, nj), np.linspace(lo1, lo2, ni))
    chiave = (tipo, ni, nj)
    if chiave not in _griglie:
        lat = eccodes.codes_get_array(g, "latitudes").astype(np.float32)
        lon = eccodes.codes_get_array(g, "longitudes").astype(np.float32)
        lon = np.where(lon > 180, lon - 360, lon)
        _griglie[chiave] = (lat, lon)
    return ("sparsa", ni, nj, chiave)


_estratti = {}


def _estratto(url, riquadro):
    """Ritaglia (e per le griglie ruotate riporta su griglia regolare) tutte le scadenze di un file per un riquadro,
    le salva su disco e cancella il GRIB originale: MOLOCH pesa ~435 MB per variabile."""
    chiave = (url, tuple(riquadro))
    with _lock:
        lk = _lock_file.setdefault(chiave, threading.Lock())
    with lk:
        if chiave in _estratti:
            return _estratti[chiave]
        import eccodes
        idx = _scarica(url)
        if idx is None:
            _estratti[chiave] = None
            return None
        lo0, lo1, la0, la1 = riquadro
        griglia = idx["griglia"]
        if griglia[0] == "regolare":
            _, ni, nj, lat, lon = griglia
            giu = lat[0] > lat[-1]
            lat_o = lat[::-1] if giu else lat
            iy = np.where((lat_o >= la0) & (lat_o <= la1))[0]
            ix = np.where((lon >= lo0) & (lon <= lo1))[0]
            if iy.size == 0 or ix.size == 0:
                raise KeyError("riquadro fuori dal dominio del modello")
            lat_r, lon_r = lat_o[iy], lon[ix]

            def taglia(v):
                a = v.reshape(nj, ni)
                if giu:
                    a = a[::-1]
                return a[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
        else:
            from scipy.spatial import cKDTree
            glat, glon = _griglie[griglia[3]]
            sel = np.where((glat >= la0 - 0.1) & (glat <= la1 + 0.1) & (glon >= lo0 - 0.1) & (glon <= lo1 + 0.1))[0]
            if sel.size == 0:
                raise KeyError("riquadro fuori dal dominio del modello")
            passo = max(0.01, max(la1 - la0, lo1 - lo0) / 600)
            lat_r = np.arange(la0, la1 + passo / 2, passo)
            lon_r = np.arange(lo0, lo1 + passo / 2, passo)
            LA, LO = np.meshgrid(lat_r, lon_r, indexing="ij")
            c = np.cos(np.radians(42))
            d, i = cKDTree(np.column_stack([glat[sel], glon[sel] * c])).query(
                np.column_stack([LA.ravel(), LO.ravel() * c]), workers=-1)
            pos, fuori, forma = sel[i], d > 0.03, LA.shape

            def taglia(v):
                a = v[pos]
                a[fuori] = np.nan
                return a.reshape(forma)
        passi = sorted(k for k in idx if isinstance(k, int))
        dest = idx["file"] + f".{abs(hash(tuple(riquadro))) % 10**8}.npy"
        dati = np.lib.format.open_memmap(dest, mode="w+", dtype=np.float32,
                                         shape=(max(passi) + 1, lat_r.size, lon_r.size))
        dati[:] = np.nan
        with open(idx["file"], "rb") as f:
            for s in passi:
                f.seek(idx[s])
                g = eccodes.codes_grib_new_from_file(f)
                try:
                    v = eccodes.codes_get_values(g).astype(np.float32)
                    v[v == eccodes.codes_get(g, "missingValue")] = np.nan
                finally:
                    eccodes.codes_release(g)
                dati[s] = taglia(v)
        dati.flush()
        try:
            os.remove(idx["file"])
        except OSError:
            pass
        _estratti[chiave] = (lat_r, lon_r, dati)
        return _estratti[chiave]


class FileMH:
    """Stessa interfaccia di fonti.FileOM per un istante di una corsa MeteoHub."""

    def __init__(self, dataset, info, valido, tentativi=4, cartella=None):
        self.m = MODELLI[dataset]
        self.info = info
        t0 = datetime.fromisoformat(info["reference_time"][:16]).replace(tzinfo=timezone.utc)
        t = datetime.fromisoformat(valido.replace("Z", "")[:16]).replace(tzinfo=timezone.utc)
        self.h = int(round((t - t0).total_seconds() / 3600))
        if not 1 <= self.h <= self.m["ore"]:
            raise IOError(f"MeteoHub: scadenza {self.h} h non disponibile")
        self.corsa = t0.strftime("%Y%m%d%H")
        self.nomi = {n for n, parti in self.m["var"].items() if all(self._esiste(v, l) for v, l, _, _ in parti)}
        self._campi = {}

    def _esiste(self, var, liv):
        voci = _elenco(f"{BASE}{self.m['cartella']}/{self.corsa}/{var}/")
        return any(n == f"{self.m['cartella']}_{self.corsa}_{liv}.grib" for n, _ in voci)

    def ha(self, nome):
        return nome in self.nomi

    def leggi(self, nome, riquadro):
        chiave = (nome, tuple(riquadro))
        if chiave in self._campi:
            return self._campi[chiave]
        tot = lat = lon = None
        for var, liv, conv, modo in self.m["var"][nome]:
            e = _estratto(_url_file(self.m, self.corsa, var, liv), riquadro)
            if e is None:
                raise KeyError(nome)
            lat, lon, dati = e
            if self.h >= dati.shape[0]:
                raise KeyError(f"{nome}: manca la scadenza {self.h}")
            v = np.array(dati[self.h])
            if modo == "acc":
                v = np.maximum(v - np.array(dati[self.h - 1]), 0) if self.h > 1 else np.maximum(v, 0)
            if conv:
                v = conv(v)
            tot = v if tot is None else tot + v
        if np.all(np.isnan(tot)):
            raise KeyError(f"{nome}: scadenza {self.h} vuota")
        self._campi[chiave] = (lat, lon, tot.astype(np.float32))
        return self._campi[chiave]

    def chiudi(self):
        self._campi.clear()
