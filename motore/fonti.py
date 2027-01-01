"""
Lettura dei dati dall'archivio pubblico di Open-Meteo su Amazon S3 (data_spatial).

Ogni file .om contiene TUTTI i parametri di un istante di previsione di un modello.
Si leggono solo i parametri e il riquadro geografico che servono.
"""
import os
import re
import json
import time
import numpy as np
import requests

URL_BASE = "https://openmeteo.s3.amazonaws.com/data_spatial/"
S3_BASE = "openmeteo/data_spatial/"

_fs = None


def fs():
    global _fs
    if _fs is None:
        import fsspec
        _fs = fsspec.filesystem("s3", anon=True)
    return _fs


def _wn3(dataset):
    return dataset.startswith("weathernext3")


def _mh(dataset):
    return dataset.startswith("meteohub_")


def ultimo(dataset):
    """Contenuto di latest.json (ultima corsa completa) del dataset, o None."""
    if _wn3(dataset):
        from . import fonte_wn3
        return fonte_wn3.ultimo(dataset)
    if _mh(dataset):
        from . import fonte_meteohub
        return fonte_meteohub.ultimo(dataset)
    try:
        r = requests.get(f"{URL_BASE}{dataset}/latest.json", timeout=30)
        if r.status_code != 200:
            return None
        j = r.json()
        j["bbox"] = _bbox(j.get("crs_wkt", ""))
        j["nativa"] = "ICON Native Grid" in j.get("crs_wkt", "")     # triangoli di ICON: punti sparsi come la O1280
        j["ridotta"] = "Reduced Gaussian" in j.get("crs_wkt", "") or j["nativa"]
        m = re.search(r"Grid O(\d+)", j.get("crs_wkt", ""))
        j["ordine"] = int(m.group(1)) if m else 1280
        return j
    except Exception:
        return None


def tempi_corsa(dataset, corsa):
    """Elenca gli istanti disponibili di una corsa leggendo l'elenco dei file nell'archivio.
    corsa: 'YYYY-MM-DDTHH:MM...'. Restituisce una lista di stringhe 'YYYY-MM-DDTHH:MMZ' (o None)."""
    import re
    prefisso = f"data_spatial/{dataset}/{corsa[:4]}/{corsa[5:7]}/{corsa[8:10]}/{corsa[11:13]}{corsa[14:16]}Z/"
    chiavi, token = [], None
    try:
        for _ in range(10):
            params = {"list-type": "2", "prefix": prefisso}
            if token:
                params["continuation-token"] = token
            r = requests.get("https://openmeteo.s3.amazonaws.com/", params=params, timeout=30)
            if r.status_code != 200:
                return None
            chiavi += re.findall(r"<Key>([^<]+)</Key>", r.text)
            m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", r.text)
            if not m:
                break
            token = m.group(1)
    except Exception:
        return None
    tempi = []
    for k in chiavi:
        nome = k.rsplit("/", 1)[-1]
        if nome.endswith(".om") and len(nome) >= 18:
            t = nome[:-3]                                   # YYYY-MM-DDTHHMM
            tempi.append(f"{t[:13]}:{t[13:15]}Z")
    return sorted(set(tempi)) or None


def info_corsa(dataset, corsa, base=None):
    """Come ultimo(), ma per una corsa specifica (anche non la più recente)."""
    if _wn3(dataset):
        from . import fonte_wn3
        return fonte_wn3.info_corsa(dataset, corsa, base)
    if _mh(dataset):
        from . import fonte_meteohub
        return fonte_meteohub.info_corsa(dataset, corsa, base)
    base = base or ultimo(dataset)
    if base is None:
        return None
    if base["reference_time"][:16] == corsa[:16]:
        return base
    tempi = tempi_corsa(dataset, corsa)
    if not tempi:
        return None
    j = dict(base)
    j["reference_time"] = corsa[:16] + ":00Z"
    j["valid_times"] = tempi
    j["completed"] = True
    return j


def _bbox(wkt):
    try:
        b = wkt.split("BBOX[")[1].split("]")[0]
        return [float(x) for x in b.split(",")]      # lat0, lon0, lat1, lon1
    except Exception:
        return None


def percorso(dataset, corsa, valido):
    """corsa e valido in formato ISO (es. 2026-10-30T12:00:00Z / 2026-10-30T15:00Z)."""
    d = corsa[:10].replace("-", "/")
    hh = corsa[11:13] + corsa[14:16]
    t = valido.replace(":", "").replace("Z", "")[:15]
    return f"{S3_BASE}{dataset}/{d}/{hh}Z/{t}.om"


# ---------------------------------------------------------------------------
# Griglia ridotta gaussiana O1280 (ECMWF IFS 9 km)
# ---------------------------------------------------------------------------
_GRIGLIE_O = {}


def griglia_o(n=1280):
    """Coordinate dei punti della griglia ridotta gaussiana On (O1280 = 9 km, O320 = 36 km), righe da nord a sud."""
    if n not in _GRIGLIE_O:
        x, _ = np.polynomial.legendre.leggauss(2 * n)
        lat_righe = np.degrees(np.arcsin(x))[::-1]
        lat, lon, inizio = [], [], [0]
        for i in range(2 * n):
            k = i + 1 if i < n else 2 * n - i
            npt = 4 * k + 16
            lat.append(np.full(npt, lat_righe[i], np.float32))
            lo = np.arange(npt, dtype=np.float64) * 360.0 / npt
            lon.append(np.where(lo >= 180, lo - 360, lo).astype(np.float32))
            inizio.append(inizio[-1] + npt)
        _GRIGLIE_O[n] = (np.concatenate(lat), np.concatenate(lon), np.array(inizio), lat_righe)
    return _GRIGLIE_O[n]


_GRIGLIE_ICON = {}


def griglia_icon(n):
    """Coordinate (lat, lon) delle celle della griglia nativa di ICON con n celle (ICON-EU: 768.608),
    prese dal file dati/griglia_icon_eu.npz (scaricato dal DWD, workflow griglia-icon-eu)."""
    if n not in _GRIGLIE_ICON:
        cart = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dati")
        # ICON-EU (768.608 celle) oppure ICON globale (2.949.120 celle, dal 26/12/2026)
        f = os.path.join(cart, "griglia_icon_global.npz" if n == 2949120 else "griglia_icon_eu.npz")
        z = np.load(f)
        lat, lon = z["lat"].astype(np.float64), z["lon"].astype(np.float64)
        if lat.size != n:
            raise KeyError(f"griglia ICON con {n} celle non disponibile (ho {lat.size})")
        _GRIGLIE_ICON[n] = (lat, lon)
    return _GRIGLIE_ICON[n]


def griglia_o1280():
    return griglia_o(1280)


_SOTTO = {}


def sottogriglia_o1280(bb):
    """Punti della O1280 dentro il riquadro bb = (lat0, lon0, lat1, lon1)."""
    if bb not in _SOTTO:
        lat, lon, _, _ = griglia_o1280()
        idx = np.where((lat >= bb[0]) & (lat <= bb[2]) & (lon >= bb[1]) & (lon <= bb[3]))[0]
        # in ogni riga (da nord a sud) i punti vanno da ovest a est in longitudine -180..180 (es. da -11 a 37):
        # nella griglia completa invece partono da 0°, e l'ordine sbagliato faceva una "cucitura" a Greenwich
        ordine = np.lexsort((lon[idx], -lat[idx]))
        idx = idx[ordine]
        _SOTTO[bb] = (lat[idx], lon[idx])
    return _SOTTO[bb]


# ---------------------------------------------------------------------------
# Lettura di un file
# ---------------------------------------------------------------------------
class FileOM:
    """Scarica il file .om intero (molto più veloce che leggerlo a pezzi) e lo legge in locale."""

    def __new__(cls, dataset, *a, **k):
        if _wn3(dataset):
            from . import fonte_wn3
            return fonte_wn3.FileWN3(dataset, *a, **k)
        if _mh(dataset):
            from . import fonte_meteohub
            return fonte_meteohub.FileMH(dataset, *a, **k)
        return super().__new__(cls)

    def __init__(self, dataset, info, valido, tentativi=4, cartella="/tmp/om"):
        import omfiles
        os.makedirs(cartella, exist_ok=True)
        self.dataset = dataset
        self.info = info
        self.valido = valido
        p = percorso(dataset, info["reference_time"], valido)
        url = URL_BASE + p[len(S3_BASE):]
        self.locale = os.path.join(cartella, f"{dataset}_{os.getpid()}_{abs(hash(valido))}.om")
        ultimo_err = None
        for k in range(tentativi):
            try:
                with requests.get(url, stream=True, timeout=300) as r:
                    r.raise_for_status()
                    with open(self.locale, "wb") as f:
                        for pezzo in r.iter_content(8 << 20):
                            f.write(pezzo)
                self.rd = omfiles.OmFileReader(self.locale)
                break
            except Exception as e:
                ultimo_err = e
                time.sleep(5 * (k + 1))
        else:
            self.chiudi()
            raise IOError(f"impossibile scaricare {url}: {ultimo_err}")
        self.nomi = set()
        for i in range(self.rd.num_children):
            c = self.rd.get_child_by_index(i)
            if c.is_array:
                self.nomi.add(c.name)

    def chiudi(self):
        try:
            self.rd.close()
        except Exception:
            pass
        try:
            os.remove(self.locale)
        except Exception:
            pass

    def ha(self, nome):
        return nome in self.nomi

    def leggi(self, nome, riquadro):
        """Legge il parametro nel riquadro [lon0, lon1, lat0, lat1] (con margine).
        Restituisce (lat, lon, valori): per le griglie regolari lat/lon sono 1D e valori 2D;
        per la griglia ridotta ECMWF sono tre array 1D di punti sparsi."""
        c = self.rd.get_child_by_name(nome)
        lo0, lo1, la0, la1 = riquadro
        bb = self.info.get("bbox")
        if self.info.get("nativa"):
            # griglia a triangoli di ICON: si legge solo il tratto di file che contiene le celle del riquadro
            lat_p, lon_p = griglia_icon(c.shape[-1])
            dentro = np.where((lon_p >= lo0) & (lon_p <= lo1) & (lat_p >= la0) & (lat_p <= la1))[0]
            if dentro.size == 0:
                raise KeyError("riquadro fuori dal dominio del modello")
            a, b = int(dentro[0]), int(dentro[-1]) + 1
            sl = (slice(0, 1), slice(a, b)) if len(c.shape) == 2 else slice(a, b)
            dati = self._leggi(c, sl).reshape(-1)[dentro - a]
            return lat_p[dentro], lon_p[dentro], dati
        if self.info["ridotta"] and bb and (bb[0] > -89 or bb[2] < 89):
            # ritaglio regionale della O1280 (es. ECMWF ENS Europa): i punti sono quelli della griglia completa
            # che cadono nel suo riquadro, nello stesso ordine (verificato: 157.257 punti per l'Europa)
            lat_s, lon_s = sottogriglia_o1280(tuple(bb))
            sl = (slice(0, 1), slice(0, lat_s.size)) if len(c.shape) == 2 else slice(0, lat_s.size)
            dati = self._leggi(c, sl).reshape(-1)
            sel = (lon_s >= lo0) & (lon_s <= lo1) & (lat_s >= la0) & (lat_s <= la1)
            return lat_s[sel], lon_s[sel], dati[sel]
        if self.info["ridotta"]:
            lat_p, lon_p, inizio, lat_righe = griglia_o(self.info.get("ordine", 1280))
            righe = np.where((lat_righe >= la0) & (lat_righe <= la1))[0]
            a, b = inizio[righe[0]], inizio[righe[-1] + 1]
            dati = self._leggi(c, (slice(0, 1), slice(int(a), int(b)))).reshape(-1)
            la, lo = lat_p[a:b], lon_p[a:b]
            sel = (lo >= lo0) & (lo <= lo1)
            return la[sel], lo[sel], dati[sel]
        lat0, lon0, lat1, lon1 = self.info["bbox"]
        ny, nx = c.shape[-2], c.shape[-1]
        lat = np.linspace(lat0, lat1, ny)
        lon = np.linspace(lon0, lon1, nx)
        iy = np.where((lat >= la0) & (lat <= la1))[0]
        ix = np.where((lon >= lo0) & (lon <= lo1))[0]
        if iy.size == 0 or ix.size == 0:
            raise KeyError("riquadro fuori dal dominio del modello")
        sl = (slice(int(iy[0]), int(iy[-1]) + 1), slice(int(ix[0]), int(ix[-1]) + 1))
        if len(c.shape) == 3:
            sl = (slice(0, 1),) + sl
        dati = self._leggi(c, sl).reshape(iy.size, ix.size)
        return lat[iy], lon[ix], dati

    @staticmethod
    def _leggi(c, sl):
        try:
            a = c[sl]
        except Exception:
            a = c.read_array(sl)
        return np.asarray(a, dtype=np.float32)
