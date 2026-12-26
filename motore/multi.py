"""
Multimodello: media pesata dei modelli su Lazio, Italia ed Europa.
  Lazio:  ICON-2I, AROME, ECMWF, UKMO (pesi dalla pagella del Lazio)
  Italia: ICON-2I, ECMWF, UKMO, ICON-EU (pesi dalla pagella "Italia", stazioni del centro Italia)
  Europa: ECMWF, UKMO, ICON-EU (stessi pesi dell'Italia)

Ogni modello pesa in base a quanto ha sbagliato di recente (pagella delle Mappe Lazio):
peso = 1 / errore medio², calcolato per grandezza (temperatura, umidità, vento, pioggia)
e per distanza dall'inizio della corsa (0-12, 12-24, 24-48, 48-72 ore).
Dove un modello non copre il territorio (AROME a sud) la media si fa con gli altri.

Uso: python -m motore.multi <area>
Scrive in uscita/ le mappe (<area>/<parametro>_hNNN.png), indice_parziale.json e i valori nei punti
delle stazioni (punti_<area>.csv media pesata, punti_<area>_uguali.csv media semplice, per la pagella).
"""
import os
import sys
import json
import time
import shutil
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone, timedelta

import numpy as np
import requests

from . import genera as G
from .unica import classe_comune
from .catalogo import PARAMETRI, MODELLI

AREE_MULTI = {
    "lazio": dict(componenti=["icon2i", "arome", "ecmwf", "ukmo", "gfs", "iconeu", "arpege"], massimo=72, pagella="lazio",
                  wrf=True),
    "italia": dict(componenti=["icon2i", "ecmwf", "ukmo", "iconeu", "gfs", "arpege", "icon", "gem", "aifs"], massimo=168, pagella="italia"),
    "mediterraneo": dict(componenti=["ecmwf", "ukmo", "iconeu", "gfs", "arpege", "icon", "gem", "aifs"], massimo=168, pagella="italia"),
    "europa": dict(componenti=["ecmwf", "ukmo", "iconeu", "gfs", "arpege", "icon", "gem", "aifs"], massimo=168, pagella="italia"),
}
AREA = "lazio"       # area in elaborazione (impostata da esegui)
PASSO = 3            # ore tra una mappa e l'altra
URL_PAGELLA = "https://raw.githubusercontent.com/eremite1/meteo-mappe/pagella/pagella.json"
NOME = "Multimodello"

# parametro -> grandezza della pagella che decide i pesi ("G" = affidabilità generale)
PESO_DA = {
    "temperatura": "T", "delta_t24": "T", "tmax_giorno": "T", "tmin_giorno": "T", "delta_tmax": "T", "delta_tmin": "T", "percepita": "T", "humidex": "T", "t850": "T", "zero_termico": "T",
    "rugiada": "Td", "umidita": "Td",
    "vento": "V", "raffiche": "V",
    "pioggia": "P", "neve": "P",
    "nuvole": "G", "nuvole_basse": "G", "nuvole_medie": "G", "nuvole_alte": "G",
    "pressione": "G", "cape": "G", "quota_neve": "G",
    "pioggia_isobare": "P", "z500_t500": "G",
    "anom_t850": "T", "anom_z500": "G", "anom_pressione": "G", "anom_pioggia": "P",
    "pioggia_6h": "P", "pioggia_12h": "P", "pioggia_24h": "P", "grandine": "G",
}
# Suolo e agricoltura (30 novembre 2026): anche il multimodello li disegna
PESO_DA.update({"gelate": "T", "temperatura_suolo": "T", "umidita_suolo": "G", "evapotraspirazione": "G",
                "incendi": "G"})

# AFFIDABILITA' (30 novembre 2026): lo "spread" = quanto i modelli sono in disaccordo tra loro (deviazione
# standard dei campi dei singoli modelli, tutti con lo stesso peso). Poco spread = previsione solida;
# molto spread = previsione incerta. Le isolinee sono la media pesata, come nelle carte di spread dell'ECMWF.
_CMAP_SPREAD = ["#ffffff", "#fff3b0", "#ffd166", "#ffa94d", "#f76707", "#e03131", "#c2255c", "#862e9c", "#5f3dc4", "#364fc7"]


def _stile_spread(liv):
    from .catalogo import _st_spread
    return _st_spread(liv)


# parametro di partenza -> (id, titolo, unità, livelli, da dove prendere il campo: "campo" o "contorni")
SPREAD = {
    "z500_t500": ("spread_z500", "Spread geopotenziale 500 hPa",
                  "dam di disaccordo tra i modelli · isoipse: media pesata", [0.5, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20], "contorni"),
    "pressione": ("spread_pressione", "Spread pressione al suolo",
                  "hPa di disaccordo tra i modelli · isobare: media pesata", [0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12], "campo"),
    "t850": ("spread_t850", "Spread temperatura 850 hPa",
             "°C di disaccordo tra i modelli · isoipse: media pesata", [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10], "campo"),
    "temperatura": ("spread_temperatura", "Spread temperatura a 2 m",
                    "°C di disaccordo tra i modelli", [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10], "campo"),
    "pioggia_24h": ("spread_pioggia_24h", "Spread pioggia in 24 ore",
                    "mm di disaccordo tra i modelli", [1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60], "campo"),
}


def _spread(campi, w=None):
    """Spread PESATO tra i modelli, punto per punto: i modelli che sbagliano meno (pagella) contano di piu'.
    Deviazione standard pesata attorno alla media pesata; servono almeno 2 modelli nel punto."""
    nomi = list(campi)
    pila = np.stack([np.asarray(campi[m], dtype=float) for m in nomi])
    pesi = np.array([(w or {}).get(m, 1.0) for m in nomi], dtype=float).reshape(-1, *([1] * (pila.ndim - 1)))
    ok = np.isfinite(pila)
    pw = np.where(ok, pesi, 0.0)
    somma = pw.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        media = np.where(ok, pila, 0.0).__mul__(pw).sum(axis=0) / somma
        var = (pw * np.where(ok, pila - media, 0.0) ** 2).sum(axis=0) / somma
    return np.where(ok.sum(axis=0) >= 2, np.sqrt(var), np.nan)


FASCE = [(0, 12, "0-12 ore"), (12, 24, "12-24 ore"), (24, 48, "24-48 ore"), (48, 72, "48-72 ore"),
         (72, 120, "72-120 ore"), (120, 169, "120-168 ore")]
N_MINIMO = 30        # confronti minimi perché un errore della pagella sia considerato affidabile


# ---------------------------------------------------------------------------
# Pesi dalla pagella
# ---------------------------------------------------------------------------
def carica_pagella():
    # piu' tentativi (GitHub ogni tanto risponde "503 troppe connessioni") e in ultimo il ramo via API
    import time as _t
    ultimo = None
    for k in range(6):
        for url in (URL_PAGELLA, "https://github.com/eremite1/meteo-mappe/raw/pagella/pagella.json"):
            try:
                r = requests.get(url, timeout=60)
                r.raise_for_status()
                return r.json()
            except Exception as e:
                ultimo = e
        _t.sleep(10 * (k + 1))
    G.avviso(f"pagella non disponibile, pesi uguali: {ultimo}")
    return None


def fascia_di(ore):
    return next((f[2] for f in FASCE if f[0] <= ore < f[1]), FASCE[-1][2])


def errore(pag, modello, var, ore):
    """Errore medio del modello per la grandezza e la fascia di ore (o None se pochi dati)."""
    if not pag:
        return None
    # pagella del Lazio (sezione principale) oppure quella "italia" (griglia Italia, con ICON-EU)
    sez = pag if _M.get("sezione", "lazio") == "lazio" else (pag.get("italia") or {})
    r = (sez.get("riepilogo") or {}).get(modello, {}).get(var) or {}
    # errore che cambia GRADUALMENTE con le ore: interpolo tra i centri delle fasce che hanno dati
    # (prima i pesi cambiavano di colpo al passaggio da una fascia all'altra, es. a +12 h o +24 h)
    punti = []
    for a, b, nome in FASCE:
        s = r.get(nome)
        if s and s.get("n", 0) >= N_MINIMO and s.get("mae"):
            punti.append(((a + b) / 2, s["mae"]))
    if len(punti) >= 2:
        xs, ys = zip(*punti)
        return float(np.interp(ore, xs, ys))
    f = fascia_di(ore)
    s = r.get(f)
    if s and s.get("n", 0) >= N_MINIMO and s.get("mae"):
        return s["mae"]
    # fascia senza dati (es. le prime corse): prendo la fascia più vicina che ne ha
    nomi = [x[2] for x in FASCE]
    i = nomi.index(f)
    for d in range(1, len(nomi)):
        for j in (i - d, i + d):                      # (prima la fascia precedente, più ricca di dati)
            if 0 <= j < len(nomi):
                s = r.get(nomi[j])
                if s and s.get("n", 0) >= N_MINIMO and s.get("mae"):
                    return s["mae"]
    return None


def pesi(pag, var, presenti):
    """presenti: {modello: ore dall'inizio della sua corsa} -> {modello: peso (somma 1)}."""
    def per_var(v):
        e = {m: errore(pag, m, v, h) for m, h in presenti.items()}
        noti = [x for x in e.values() if x]
        if not noti:
            return None
        rif = float(np.median(noti))
        # (26/12/2026) pesi meno estremi: 1/errore (non al quadrato), con l'errore mai sotto meta' della mediana
        # (fasce con pochi dati o periodi asciutti davano errori minuscoli e un modello arrivava al 50%)
        return {m: 1.0 / max(x or rif, 0.5 * rif, 0.05) for m, x in e.items()}

    if var == "G":
        parti = [p for p in (per_var("T"), per_var("Td"), per_var("V")) if p]
        if parti:
            w = {m: float(np.mean([p[m] / sum(p.values()) for p in parti])) for m in presenti}
        else:
            w = None
    else:
        w = per_var(var)
    if not w:
        w = {m: 1.0 for m in presenti}
    s = sum(w.values())
    w = {m: v / s for m, v in w.items()}
    # 75% secondo la pagella + 25% in parti uguali: ogni modello conta sempre qualcosa (le medie equilibrate
    # sbagliano meno di quelle che si fidano troppo di un solo modello)
    n = len(w)
    return {m: 0.75 * v + 0.25 / n for m, v in w.items()}


def bias(pag, modello, var, ore):
    """Errore medio CON segno (modello meno stazioni) della grandezza alla fascia di ore, o None."""
    if not pag:
        return None
    sez = pag if _M.get("sezione", "lazio") == "lazio" else (pag.get("italia") or {})
    r = (sez.get("riepilogo") or {}).get(modello, {}).get(var) or {}
    punti = [((a + b) / 2, s["bias"]) for a, b, nome in FASCE
             if (s := r.get(nome)) and s.get("n", 0) >= 200 and s.get("bias") is not None]
    if not punti:
        return None
    if len(punti) == 1:
        return punti[0][1]
    xs, ys = zip(*punti)
    return float(np.interp(ore, xs, ys))


CORREGGI_BIAS = {"temperatura", "tmax_giorno", "tmin_giorno"}
PIOGGIA_PM = {"pioggia", "pioggia_isobare", "pioggia_6h", "pioggia_12h", "pioggia_24h", "neve"}


# (26/12/2026) MEDIA ROBUSTA: per le grandezze "lisce" (temperatura, vento, pressione, quote) un modello molto
# lontano da tutti gli altri in un punto conta di meno in quel punto. Non per pioggia, neve, nuvole e temporali:
# li' un modello isolato puo' essere l'unico che ha visto giusto (temporale locale), e lo diciamo con la mappa
# "Accordo dei modelli".
ROBUSTI = {"temperatura", "tmax_giorno", "tmin_giorno", "percepita", "t850", "zero_termico", "rugiada",
           "vento", "raffiche", "pressione", "z500_t500", "gelate", "temperatura_suolo"}
SOGLIA_MINIMA = {"pressione": 1.0, "z500_t500": 2.0, "zero_termico": 100.0, "vento": 3.0, "raffiche": 5.0}


def correzione_robusta(campi, w, id_=None):
    """Differenza tra la media pesata "robusta" e quella normale, punto per punto. Distanza di ogni modello dalla
    mediana misurata in "deviazioni tipiche" (MAD): fino a 2 peso pieno, da 2 a 4 scende fino alla meta', oltre
    4 resta a meta' (mai a zero). La differenza si somma alla media gia' calcolata, cosi' resta tutto armonioso."""
    nomi = [m for m in campi if w.get(m, 0) > 0]
    if len(nomi) < 4:
        return 0.0
    st = np.stack([campi[m] for m in nomi]).astype(np.float32)
    ww = np.array([w[m] for m in nomi], dtype=np.float32)[:, None, None] * np.isfinite(st)
    med = np.nanmedian(st, axis=0)
    mad = 1.4826 * np.nanmedian(np.abs(st - med), axis=0)
    mad = np.maximum(mad, SOGLIA_MINIMA.get(id_, 0.5))
    d = np.abs(st - med) / mad
    f = np.clip(1.0 - 0.25 * (d - 2.0), 0.5, 1.0)
    f = np.where(np.isfinite(d), f, 0.0)
    s0 = np.nan_to_num(st)
    normale = (ww * s0).sum(0) / np.maximum(ww.sum(0), 1e-9)
    wr = ww * f
    robusta = (wr * s0).sum(0) / np.maximum(wr.sum(0), 1e-9)
    delta = np.where(ww.sum(0) > 0, robusta - normale, 0.0)
    return np.nan_to_num(delta)


def media_pm(campo, campi, w):
    """Media "a probabilita' abbinata" (probability-matched mean, Ebert 2001): la media pesata decide DOVE piove,
    ma i valori vengono presi dalla distribuzione di tutti i modelli insieme, cosi' i nuclei intensi non si
    annacquano. Ogni cella della media prende il valore che ha lo stesso posto in classifica tra tutti i valori."""
    ok = np.isfinite(campo)
    if ok.sum() < 50:
        return campo
    vals, pes = [], []
    for m, c in campi.items():
        v = c[ok]
        v = v[np.isfinite(v)]
        if v.size:
            vals.append(v)
            pes.append(np.full(v.size, w.get(m, 0.0) / v.size))
    if not vals:
        return campo
    vals, pes = np.concatenate(vals), np.concatenate(pes)
    o = np.argsort(vals)
    vals, cum = vals[o], np.cumsum(pes[o])
    cum /= cum[-1]
    m_ = campo[ok]
    rango = (np.argsort(np.argsort(m_)) + 0.5) / m_.size
    nuovo = np.interp(rango, cum, vals)
    nuovo = np.where(m_ < 0.05, m_, nuovo)          # dove la media non da' pioggia resta asciutto
    out = campo.copy()
    out[ok] = nuovo
    return out


def dissolvenza(w, t):
    """Un modello che sta per finire (es. AROME dopo circa 42-51 ore) non sparisce di colpo:
    nelle sue ultime 9 ore il suo peso scende gradualmente. Pesi rinormalizzati a somma 1."""
    fine = _M.get("fine") or {}
    x = {}
    for m, v in w.items():
        if m in fine:
            rimaste = (fine[m] - t).total_seconds() / 3600
            v = v * float(np.clip((rimaste + PASSO) / (4 * PASSO), 0.25, 1.0))
        x[m] = v
    s = sum(x.values()) or 1.0
    return {m: v / s for m, v in x.items()}


# Bordo del territorio di un modello che non copre tutto (AROME a sud del Lazio).
# Prima il suo peso scendeva a zero in 10 km dal bordo: con piogge estese e intense, dove AROME e gli altri modelli
# sono molto diversi, restava un "gradino" dritto lungo il bordo. Ora:
#   1. dentro il suo territorio il peso del modello cresce dolcemente per SFUMA_DENTRO_KM;
#   2. fuori dal territorio il modello non sparisce: si prolunga la sua DIFFERENZA dagli altri modelli (rapporto per
#      la pioggia, differenza per temperatura ecc.), lisciata, che si spegne in SFUMA_FUORI_KM. Cosi' la transizione
#      segue le forme della pioggia invece della linea del bordo, e non c'e' piu' nessun taglio.
SFUMA_DENTRO_KM = 50.0
SFUMA_FUORI_KM = 40.0
LISCIA_KM = 8.0
COPRE_TUTTO = 0.995          # un modello che copre almeno il 99,5% del territorio degli altri "copre tutto"


def _gradino(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def _liscia_dentro(a, ok, sg):
    """Media gaussiana di a calcolata solo con le celle valide."""
    from scipy.ndimage import gaussian_filter
    den = gaussian_filter(ok.astype(np.float32), sg, mode="nearest")
    num = gaussian_filter(np.where(ok, a, 0.0).astype(np.float32), sg, mode="nearest")
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0)


def _media_semplice(campi, w):
    num = den = None
    for m, c in campi.items():
        ok = np.isfinite(c)
        x = np.where(ok, c, 0.0) * w[m]
        d = ok * float(w[m])
        num = x if num is None else num + x
        den = d if den is None else den + d
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def media(campi, w, moltiplicativo=False, cella_km=None):
    """Media pesata cella per cella; dove un modello non arriva (es. AROME a sud) la transizione e' invisibile:
    vedi SFUMA_DENTRO_KM / SFUMA_FUORI_KM qui sopra."""
    from scipy.ndimage import distance_transform_edt
    if not campi:
        return None
    ck = cella_km or CELLA_KM.get(AREA, 3.0)
    unione = np.zeros(next(iter(campi.values())).shape, bool)
    for c in campi.values():
        unione |= np.isfinite(c)
    n_un = max(int(unione.sum()), 1)
    pieni = {m: c for m, c in campi.items() if (np.isfinite(c) & unione).sum() >= COPRE_TUTTO * n_un}
    parziali = {m: c for m, c in campi.items() if m not in pieni and np.isfinite(c).any()}
    if not parziali:
        return _media_semplice(campi, w)
    if not pieni:                        # nessun riferimento completo: rampa larga e dolce, come ripiego
        pieni = {}
    rif = _media_semplice(pieni, w) if pieni else None
    num = np.zeros(unione.shape, np.float64)
    den = np.zeros(unione.shape, np.float64)
    for m, c in pieni.items():
        ok = np.isfinite(c)
        num += np.where(ok, c, 0.0) * w[m]
        den += ok * float(w[m])
    e = 0.3                                          # mm: evita rapporti assurdi dove piove pochissimo
    for m, c in parziali.items():
        ok = np.isfinite(c)
        d_in = distance_transform_edt(ok) * ck
        d_out, idx = distance_transform_edt(~ok, return_indices=True)
        d_out = d_out * ck
        if rif is not None:
            base = np.where(np.isfinite(rif), rif, 0.0)
            if moltiplicativo:
                a = np.log((np.where(ok, c, 0.0).clip(0) + e) / (base.clip(0) + e))
            else:
                a = np.where(ok, c, 0.0) - base
            a_s = _liscia_dentro(a, ok, LISCIA_KM / ck)
            a_ext = a_s[idx[0], idx[1]] * np.exp(-d_out / (SFUMA_FUORI_KM / 2.0))
            if moltiplicativo:
                fuori = (base.clip(0) + e) * np.exp(a_ext) - e
            else:
                fuori = base + a_ext
            val = np.where(ok, c, fuori)
            s = np.where(ok, d_in, -d_out)
            f = _gradino((s + SFUMA_FUORI_KM) / (SFUMA_DENTRO_KM + SFUMA_FUORI_KM))
            f = np.where(np.isfinite(rif) | ok, f, 0.0)
        else:
            val = np.where(ok, c, 0.0)
            f = np.where(ok, _gradino(d_in / SFUMA_DENTRO_KM), 0.0)
        val = np.where(np.isfinite(val), val, 0.0)
        num += val * w[m] * f
        den += float(w[m]) * f
    out = np.where(den > 1e-9, num / np.where(den > 1e-9, den, 1), np.nan)
    if moltiplicativo:
        out = np.clip(out, 0, None)
    return np.where(unione, out, np.nan)


# ---------------------------------------------------------------------------
_M = {}

# ---------------------------------------------------------------------------
# WRF di Nerola nel multimodello (12 dicembre 2026): le varianti di fisica migliori nella pagella, ognuna SOLO per la
# grandezza in cui va meglio: F3 e F4 (su ICON-EU) per la temperatura, F6 (su ICON-EU) per la pioggia.
# Dati dal ramo "fisica" di wrf-nerola (WRF 3 km, 48 ore). Il peso lo decide la pagella, come per gli altri modelli.
# ---------------------------------------------------------------------------
URL_FISICA = "https://raw.githubusercontent.com/eremite1/wrf-nerola/fisica"
WRF_MULTI = {
    "fis_iconeu_f3": dict(file="iconeu_f3.npz", nome="WRF 3 km ICON-EU F3", grandezze=("T",)),
    "fis_iconeu_f4": dict(file="iconeu_f4.npz", nome="WRF 3 km ICON-EU F4", grandezze=("T",)),
    "fis_iconeu_f6": dict(file="iconeu_f6.npz", nome="WRF 3 km ICON-EU F6", grandezze=("P",)),
}
WRF_PARAMETRI = {"temperatura": ("T", 0), "pioggia": ("P", PASSO), "pioggia_6h": ("P", 6), "pioggia_12h": ("P", 12),
                 "pioggia_24h": ("P", 24)}


def nome_modello(m):
    return WRF_MULTI[m]["nome"] if m in WRF_MULTI else MODELLI[m]["nome"]


def carica_wrf(griglia, massimo_ore):
    """Scarica le varianti WRF scelte e le porta sulla griglia dell'area (interpolazione lineare, fuori dal dominio
    WRF nessun dato: li' comandano gli altri modelli). Ritorna {id: {"corsa": datetime, "T": {t: campo}, "cum": {t: campo}}}."""
    import io
    from datetime import datetime, timezone
    from scipy.spatial import Delaunay
    la, lo = griglia
    LO, LA = np.meshgrid(lo, la)
    dest = np.column_stack([LO.ravel(), LA.ravel()])
    out = {}
    for m, cfg in WRF_MULTI.items():
        try:
            r = requests.get(f"{URL_FISICA}/{cfg['file']}", timeout=120)
            r.raise_for_status()
            z = np.load(io.BytesIO(r.content))
            tempi = [datetime.strptime(str(x), "%Y-%m-%d_%H:%M:%S").replace(tzinfo=timezone.utc) for x in z["tempi"]]
            tri = Delaunay(np.column_stack([z["lon"].ravel(), z["lat"].ravel()]))
            s = tri.find_simplex(dest)
            dentro = s >= 0
            X = tri.transform[s[dentro], :2]
            b = np.einsum("ijk,ik->ij", X, dest[dentro] - tri.transform[s[dentro], 2])
            bar = np.column_stack([b, 1 - b.sum(axis=1)])
            vert = tri.simplices[s[dentro]]

            def su_area(c):
                v = np.full(dest.shape[0], np.nan, np.float32)
                v[dentro] = (np.asarray(c, np.float64).ravel()[vert] * bar).sum(axis=1)
                return v.reshape(LA.shape)

            corsa = tempi[0]
            d = {"corsa": corsa, "T": {}, "cum": {}}
            cum = z["RAINC"] + z["RAINNC"]
            for k, t in enumerate(tempi):
                if t.hour % PASSO:
                    continue
                if "T" in cfg["grandezze"]:
                    d["T"][t] = su_area(z["T2"][k] - 273.15)
                if "P" in cfg["grandezze"]:
                    d["cum"][t] = su_area(cum[k])
            out[m] = d
            G.log(f"{m}: WRF corsa {corsa:%Y-%m-%d %H} UTC, {len(tempi)} ore, aggiunto al multimodello")
        except Exception as e:  # noqa: BLE001
            G.avviso(f"{m}: WRF non disponibile per il multimodello ({e})")
    return out


def campo_wrf(m, pid, t):
    """Campo del WRF m per il parametro pid all'istante t (None se non c'e')."""
    d = (_M.get("wrf") or {}).get(m)
    if not d or pid not in WRF_PARAMETRI:
        return None
    g, ore = WRF_PARAMETRI[pid]
    if g not in WRF_MULTI[m]["grandezze"]:
        return None
    if g == "T":
        return d["T"].get(t)
    from datetime import timedelta
    a, b = d["cum"].get(t), d["cum"].get(t - timedelta(hours=ore))
    if a is None or b is None:
        return None
    return np.clip(a - b, 0, None)
PUNTI_DA = {"T": "temperatura", "Td": "rugiada", "V": "vento", "P": "pioggia", "N": "nuvole"}


# ---------------------------------------------------------------------------
# Risoluzione uniforme: la "forma" della mappa segue i pesi della pagella,
# il dettaglio fine (rilievi, piccole celle) viene sempre dai modelli ad alta risoluzione.
# Cosi' la nitidezza non cambia quando cambiano i pesi.
# ---------------------------------------------------------------------------
CELLA_KM = {"lazio": 0.5, "italia": 3.0, "mediterraneo": 10.0, "europa": 20.0}
SCALA_KM = 14.0          # sotto questa scala comanda il dettaglio dei modelli fini (~ maglia del modello piu' grossolano)
ALTA_RIS_KM = 3.0        # modelli considerati "ad alta risoluzione" (ICON-2I, AROME)


def _ris_km(m):
    try:
        return float(MODELLI[m]["ris"].split()[0].replace(",", "."))
    except Exception:
        return 10.0


def _passa_basso(c, sg):
    """Media mobile gaussiana che ignora le celle senza dati."""
    from scipy.ndimage import gaussian_filter
    ok = np.isfinite(c)
    den = gaussian_filter(ok.astype(np.float32), sg, mode="nearest")
    num = gaussian_filter(np.where(ok, c, 0.0).astype(np.float32), sg, mode="nearest")
    return np.where(ok & (den > 1e-3), num / np.maximum(den, 1e-3), np.nan)


def media_armonica(campi, w, moltiplicativo=False):
    """Come media(), ma con la stessa nitidezza qualunque siano i pesi."""
    sg = SCALA_KM / 2.0 / CELLA_KM.get(AREA, 3.0)
    fini = [m for m in campi if _ris_km(m) <= ALTA_RIS_KM]
    if sg < 1.0 or not fini:
        return media(campi, w, moltiplicativo)       # griglia gia' grossolana o nessun modello fine
    basso = {m: _passa_basso(c, sg) for m, c in campi.items()}
    forma = media(basso, w, moltiplicativo)          # la forma generale: decisa dalla pagella
    alto = media({m: campi[m] for m in fini}, {m: 1.0 for m in fini}, moltiplicativo)
    alto_b = media({m: basso[m] for m in fini}, {m: 1.0 for m in fini}, moltiplicativo)
    if moltiplicativo:                               # pioggia/neve: il dettaglio e' un rapporto (mai negativo)
        e = 0.3
        rapporto = np.clip((alto + e) / (alto_b + e), 0.2, 4.0)
        out = forma * np.where(np.isfinite(rapporto), rapporto, 1.0)
    else:                                            # temperatura ecc.: il dettaglio si somma
        out = forma + np.where(np.isfinite(alto - alto_b), alto - alto_b, 0.0)
    if all(np.nanmin(c) >= 0 for c in campi.values() if np.isfinite(c).any()):
        out = np.clip(out, 0, None)
    return np.where(np.isfinite(forma), out, np.nan)


def _avvia():
    from .disegno import Disegnatore
    la, lo = _M["griglia"]
    _M["dis"] = Disegnatore(AREA, la, lo, _M["ombra"])


def _punti(t, h, medie):
    """Valori della media pesata e della media semplice nei punti delle stazioni (per la pagella)."""
    st = _M.get("stazioni") or []
    if not st or AREA not in ("lazio", "italia") or "T" not in medie:
        return []
    iy = np.array([x[1] for x in st])
    ix = np.array([x[2] for x in st])
    corsa = _M["corsa"].strftime("%Y-%m-%dT%H:%MZ")
    valido = t.strftime("%Y-%m-%dT%H:%MZ")
    z = _M["terreno"]["z"][iy, ix] if (_M.get("terreno") is not None and AREA == "lazio") else None
    righe = []
    for tipo, chiave in (("pesata", AREA), ("uguali", AREA + "_uguali")):
        val = {}
        for v in ("T", "Td", "V", "P", "N"):
            c = medie.get(v, {}).get(tipo)
            val[v] = None if c is None else c[iy, ix]
        for n, (sid, _, _) in enumerate(st):
            T = val["T"][n]
            if not np.isfinite(T):
                continue
            fmt = lambda v, k=1: None if val[v] is None or not np.isfinite(val[v][n]) else round(float(val[v][n]), k)
            p = fmt("P", 2) if h > 0 else None
            g = classe_comune(fmt("N", 0), round(float(T), 1), fmt("Td"), None if p is None else p / PASSO)
            righe.append([chiave, corsa, valido, h, PASSO, sid, round(float(T), 1), fmt("Td"), fmt("V"),
                          p, None if z is None else round(float(z[n])), g])
    return righe


def _fai(compito):
    t, h = compito
    lavori, pag = _M["lavori"], _M["pagella"]
    dis = _M["dis"]
    data, ora_utc = G.testo_ora(t)
    risultati, errori = [], []
    ctx, presenti = {}, {}
    for m, L in lavori.items():
        if t in [x[2] for x in L.istanti(AREA)]:
            ctx[m] = G.Contesto(L, AREA, t)
            presenti[m] = int(round((t - L.corsa).total_seconds() / 3600))
    if len(ctx) < 2:
        return risultati, errori, []
    medie = {}            # grandezza della pagella -> {"pesata": campo, "uguali": campo}
    for p in PARAMETRI:
        if p["id"] not in PESO_DA or AREA not in p["aree"]:
            continue
        if (AREA, p["id"]) in _M["scale"]:
            p = dict(p, stile=dict(p["stile"], livelli=_M["scale"][(AREA, p["id"])]), stile_europa=None)
        campi, cont, fre = {}, {}, {}
        contorni = None
        for m, c in ctx.items():
            try:
                r = p["calcolo"](c)
            except Exception as e:
                if not isinstance(e, (G.Mancante, KeyError)):
                    errori.append(f"{m}/{p['id']}/+{h}h: {type(e).__name__}: {e}")
                continue
            if isinstance(r, dict):
                campo, contorni, frecce, extra = r["campo"], r.get("contorni"), r.get("frecce"), r.get("extra")
            else:
                campo, contorni, frecce, extra = r, None, None, None
            if campo is None or not np.isfinite(campo).any():
                continue
            campi[m] = campo
            if contorni is not None:
                cont[m] = contorni
            if frecce is not None:
                fre[m] = frecce
        if len(campi) >= 2 and p["id"] in WRF_PARAMETRI:
            for m in _M.get("wrf") or {}:
                c = campo_wrf(m, p["id"], t)
                if c is not None and np.isfinite(c).any():
                    campi[m] = c
                    presenti[m] = int(round((t - _M["wrf"][m]["corsa"]).total_seconds() / 3600))
        if len(campi) < 2:
            continue
        w = pesi(pag, PESO_DA[p["id"]], {m: presenti[m] for m in campi})
        w = dissolvenza(w, t)
        if p["id"] == "pioggia" and h > 0:
            _M["_accordo_campi"] = {m: c.copy() for m, c in campi.items() if not str(m).startswith("wrf")}
        if p["id"] in CORREGGI_BIAS:
            # (26/12/2026) prima della media tolgo a ogni modello il suo errore fisso misurato dalla pagella
            # (es. un modello sempre 0,7 gradi troppo freddo): la media non eredita i difetti sistematici
            for m in list(campi):
                b_ = bias(pag, m, "T", presenti.get(m, 0))
                if b_:
                    campi[m] = campi[m] - float(np.clip(b_, -3.0, 3.0))
        try:
            campo = media_armonica(campi, w, moltiplicativo=PESO_DA[p["id"]] == "P" and not p["id"].startswith("anom"))
            if p["id"] in PIOGGIA_PM:
                campo = media_pm(campo, campi, w)
            elif p["id"] in ROBUSTI and len(campi) >= 4:
                campo = campo + correzione_robusta(campi, w, p["id"])
            for v, pid in PUNTI_DA.items():
                if pid == p["id"]:
                    medie[v] = {"pesata": campo, "uguali": media(campi, {m: 1.0 for m in campi}, PESO_DA[p["id"]] == "P")}
            contorni = None
            if cont:
                wc = {m: w[m] for m in cont}
                s = sum(wc.values())
                wc = {m: v / s for m, v in wc.items()}
                primo = next(iter(cont.values()))
                contorni = (media({m: c[0] for m, c in cont.items()}, wc), primo[1], primo[2])
            frecce = None
            if fre:
                wf = {m: w[m] for m in fre}
                s = sum(wf.values())
                wf = {m: v / s for m, v in wf.items()}
                frecce = (media({m: f[0] for m, f in fre.items()}, wf), media({m: f[1] for m, f in fre.items()}, wf))
            unita = p["unita"].replace("nelle ore precedenti", f"nelle {PASSO} ore precedenti")
            quote = " · ".join(f"{nome_modello(m)} {round(w[m] * 100)}%" for m in sorted(w, key=lambda k: -w[k]))
            info = f"Media pesata secondo la pagella: {quote} · ora italiana ({ora_utc})"
            nome = f"{p['id']}_h{h:03d}.png"
            dis.disegna(os.path.join(G.USCITA, AREA, nome), campo, p, NOME, (data.split(",")[0] + " · giornata intera") if p.get("giornata") else data, f"+{h}h", info,
                        contorni=contorni, frecce=frecce, unita=unita, extra=extra)
            risultati.append((AREA, p["id"], nome, h, t.strftime("%Y-%m-%dT%H:%MZ"), {m: round(w[m], 3) for m in w}))
        except Exception as e:
            errori.append(f"multi/{p['id']}/+{h}h: {type(e).__name__}: {e}")
        if p["id"] in SPREAD:
            sid, stit, sun, sliv, dove = SPREAD[p["id"]]
            try:
                base = {m: c[0] for m, c in cont.items()} if dove == "contorni" else campi
                if len(base) >= 2:
                    ps = dict(id=sid, titolo=stit, categoria="Affidabilità", unita=sun, stile=_stile_spread(sliv),
                              aree=p["aree"])
                    nome = f"{sid}_h{h:03d}.png"
                    quote = " · ".join(f"{nome_modello(m)} {round(w.get(m, 0) * 100)}%" for m in sorted(base, key=lambda k: -w.get(k, 0)))
                    dis.disegna(os.path.join(G.USCITA, AREA, nome), _spread({m: base[m] for m in base}, w), ps, NOME, data, f"+{h}h",
                                f"Disaccordo pesato secondo la pagella: {quote} · ora italiana ({ora_utc})", contorni=contorni)
                    risultati.append((AREA, sid, nome, h, t.strftime("%Y-%m-%dT%H:%MZ"), {}))
            except Exception as e:
                errori.append(f"multi/{sid}/+{h}h: {type(e).__name__}: {e}")
    # (26/12/2026) ACCORDO tra i modelli sulla pioggia: quanti modelli (in %) danno almeno 1 mm nelle 3 ore
    pa = _M.get("_accordo_campi")
    if pa:
        try:
            num = np.zeros(next(iter(pa.values())).shape)
            den = np.zeros_like(num)
            for c in pa.values():
                ok = np.isfinite(c)
                num += (ok & (np.nan_to_num(c) >= 1.0))
                den += ok
            frac = np.where(den >= 2, 100.0 * num / np.maximum(den, 1), np.nan)
            ps = dict(id="accordo_pioggia", titolo="Accordo dei modelli sulla pioggia", categoria="Affidabilità",
                      unita=f"% dei modelli con almeno 1 mm in {PASSO} ore ({len(pa)} modelli)",
                      stile=dict(livelli=[0, 10, 30, 50, 70, 90, 100.01],
                                 colori=["#ffffff", "#d7ecf7", "#9fd0ea", "#5aa8d8", "#2b6cb3", "#173f80"],
                                 extend="neither", tacche=[0, 10, 30, 50, 70, 90, 100]), aree=[AREA])
            nome = f"accordo_pioggia_h{h:03d}.png"
            dis.disegna(os.path.join(G.USCITA, AREA, nome), np.clip(frac, 0, 100), ps, NOME, data, f"+{h}h",
                        f"Modelli: {', '.join(nome_modello(m) for m in pa)} · ora italiana ({ora_utc})")
            risultati.append((AREA, "accordo_pioggia", nome, h, t.strftime("%Y-%m-%dT%H:%MZ"), {}))
        except Exception as e:
            errori.append(f"multi/accordo_pioggia/+{h}h: {type(e).__name__}: {e}")
        _M["_accordo_campi"] = None
    # «che tempo fa» del multimodello: dalle medie pesate di nuvole, temperatura, rugiada e pioggia
    pct = next((x for x in PARAMETRI if x["id"] == "che_tempo"), None)
    if pct and AREA in pct["aree"] and all(k in medie for k in ("N", "T", "Td", "P")):
        try:
            from .calcoli import che_tempo
            campo = che_tempo(medie["N"]["pesata"], medie["T"]["pesata"], medie["Td"]["pesata"],
                              np.nan_to_num(medie["P"]["pesata"]) / PASSO)
            nome = f"che_tempo_h{h:03d}.png"
            dis.disegna(os.path.join(G.USCITA, AREA, nome), campo, pct, NOME, data, f"+{h}h",
                        f"Dalle medie pesate di nuvole, temperatura, rugiada e pioggia · ora italiana ({ora_utc})")
            risultati.append((AREA, "che_tempo", nome, h, t.strftime("%Y-%m-%dT%H:%MZ"), {}))
        except Exception as e:
            errori.append(f"multi/che_tempo/+{h}h: {type(e).__name__}: {e}")
    try:
        righe = _punti(t, h, medie)
    except Exception as e:
        righe = []
        errori.append(f"punti/+{h}h: {type(e).__name__}: {e}")
    for L in lavori.values():
        L.libera(t)
    return risultati, errori, righe


def esegui(area="lazio", processi=None):
    global AREA
    AREA = area
    conf = AREE_MULTI[area]
    massimo = conf["massimo"]
    t0 = time.time()
    G.log(f"=== {NOME} {area} ===")
    if os.path.exists(G.CARTELLA_DATI):
        shutil.rmtree(G.CARTELLA_DATI)
    griglia = G.griglia_area(AREA)
    terreno = None
    if area == "lazio":
        dem = G.carica_dem()
        terreno = G.prepara_terreno(dem, *griglia) if dem is not None else None

    lavori = {}
    for m in conf["componenti"]:
        if AREA not in MODELLI[m]["aree"]:
            continue
        try:
            L = G.Lavoro(m, [AREA])
        except Exception as e:
            G.avviso(f"{m}: escluso dal multimodello ({e})")
            continue
        # nel multimodello ogni modello si usa ogni 3 ore, con la pioggia delle 3 ore precedenti
        L.cfg = dict(L.cfg, aree={AREA: (PASSO, min(massimo, MODELLI[m]["aree"][AREA][1]))})
        L.passo[AREA] = PASSO
        L.terreno = terreno
        G.log(f"{m}: corsa {L.corsa:%Y-%m-%d %H} UTC, scarico i dati...")
        L.scarica()
        L.prepara_cumulate()
        try:
            L.prepara_giorni()
        except Exception as e:  # noqa: BLE001
            G.avviso(f"{m}: massime e minime della giornata non calcolate ({e})")
        lavori[m] = L
    if len(lavori) < 2:
        raise RuntimeError("servono almeno due modelli per il multimodello")

    # la corsa di riferimento è la più recente; le ore partono da lì
    ref = max(L.corsa for L in lavori.values())
    tempi = sorted({x[2] for L in lavori.values() for x in L.istanti(AREA)})
    compiti = []
    for t in tempi:
        h = int(round((t - ref).total_seconds() / 3600))
        if 0 <= h <= massimo and h % PASSO == 0:
            if sum(t in [x[2] for x in L.istanti(AREA)] for L in lavori.values()) >= 2:
                compiti.append((t, h))
    if os.environ.get("MAX_ISTANTI"):
        compiti = compiti[:int(os.environ["MAX_ISTANTI"])]
    G.log(f"Istanti da elaborare: {len(compiti)} · modelli: {', '.join(lavori)}")

    # scale delle temperature: quelle del primo modello disponibile
    scale = {}
    for m in conf["componenti"]:
        if m in lavori:
            lavori[m].calcola_scale()
            scale = lavori[m].scale_corsa
            break

    if os.path.exists(G.USCITA):
        shutil.rmtree(G.USCITA)
    os.makedirs(os.path.join(G.USCITA, AREA), exist_ok=True)

    pag = carica_pagella()
    stazioni = G.carica_stazioni(*griglia) if AREA in ("lazio", "italia") else []
    fine = {}
    for m, L in lavori.items():
        ist = [x[2] for x in L.istanti(AREA)]
        if ist:
            fine[m] = max(ist)
    # un modello che arriva fino all'ultima ora elaborata non "finisce": niente dissolvenza
    ultimo = max(t for t, h in compiti) if compiti else None
    fine = {m: f for m, f in fine.items() if ultimo is None or f < ultimo}
    _M.update(fine=fine)
    if conf.get("wrf"):
        _M["wrf"] = carica_wrf(griglia, massimo)
    _M.update(lavori=lavori, pagella=pag, corsa=ref, griglia=griglia, scale=scale, sezione=conf["pagella"],
              stazioni=stazioni, terreno=terreno, ombra=terreno["ombra"] if terreno is not None else None)
    _avvia()
    tutti, errori, punti = [], [], []
    nproc = processi or max(1, min(4, os.cpu_count() or 1))
    if nproc == 1:
        for c in compiti:
            r, e, pu = _fai(c)
            tutti += r
            errori += e
            punti += pu
    else:
        with ProcessPoolExecutor(nproc, mp_context=mp.get_context("fork")) as ex:
            for n, (r, e, pu) in enumerate(ex.map(_fai, compiti)):
                tutti += r
                errori += e
                punti += pu
                if (n + 1) % 5 == 0:
                    G.log(f"  istanti completati: {n + 1}/{len(compiti)}")
    G.log(f"Mappe disegnate: {len(tutti)}")
    if errori:
        G.avviso(f"[{NOME} {area}] {len(errori)} mappe con errori, es.: " + " | ".join(errori[:4]))
    G.scrivi_punti(punti)

    corsa_txt = ref.strftime("%Y-%m-%dT%H:%MZ")
    indice = dict(modello="multi", nome=NOME, risoluzione="media pesata",
                  corsa=corsa_txt, corse={AREA: corsa_txt},
                  componenti={AREA: {m: L.corsa.strftime("%Y-%m-%dT%H:%MZ") for m, L in lavori.items()}},
                  pagella=(pag or {}).get("aggiornato"),
                  aggiornato_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), aree={})
    for a, pid, nome, h, v, w in sorted(tutti, key=lambda x: (x[0], x[1], x[3])):
        indice["aree"].setdefault(a, {}).setdefault(pid, []).append(
            dict(file=f"{a}/{nome}", scadenza=h, valido_utc=v, pesi=w))
    with open(os.path.join(G.USCITA, "indice_parziale.json"), "w") as f:
        json.dump(indice, f, separators=(",", ":"))
    G.log(f"=== Fine {NOME} {area}: {len(tutti)} mappe in {time.time() - t0:.0f} s ===")
    return len(tutti)


def gia_fatto(area):
    """True se il multimodello pubblicato per l'area usa già le corse più recenti di tutti i modelli."""
    from .controlla import corsa_disponibile
    try:
        r = requests.get("https://raw.githubusercontent.com/eremite1/meteo-mappe/mappe-multi/indice.json", timeout=30)
        if r.status_code != 200:
            return False
        usate = (r.json().get("componenti") or {}).get(area) or {}
    except Exception:
        return False
    if not usate:
        return False
    for m in AREE_MULTI[area]["componenti"]:
        if area not in MODELLI[m]["aree"]:
            continue
        c = corsa_disponibile(m)
        if c and c[:13] != (usate.get(m) or "")[:13]:
            return False
    return True


if __name__ == "__main__":
    area = sys.argv[1] if len(sys.argv) > 1 else "lazio"
    if os.environ.get("FORZA", "false").lower() != "true" and gia_fatto(area):
        G.log(f"Multimodello {area} già aggiornato con le ultime corse, niente da fare.")
        sys.exit(0)
    if esegui(area) == 0:
        sys.exit(1)
