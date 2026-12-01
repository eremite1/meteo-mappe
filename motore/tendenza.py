"""
Tendenza per settimane, decadi e mesi sull'Europa (versione 2, 30 novembre 2026).

Perche' una versione nuova: la prima (solo indici, regressione punto per punto) aveva un'affidabilita' quasi nulla gia'
dalla seconda settimana e mappe tutte puntinate. Dalla letteratura (Vitart 2014, Monhart et al. 2018, Barnston 1994,
Huang et al. 1996, Cassou 2008, Baldwin & Dunkerton 2001) le strade che danno davvero piu' affidabilita' sono:

  1. MODELLO DINAMICO PER LE PRIME SETTIMANE: le anomalie settimanali dell'ECMWF a 46 giorni (EC46, gia' corrette dal
     loro clima del modello) per le settimane 1-6 sono di gran lunga la fonte piu' affidabile (correlazione ~0,85 la prima
     settimana, ~0,6 la seconda, ~0,4 la terza). Si fondono con il modello statistico pesandole con la loro affidabilita'.
  2. REGRESSIONE SUI "MODI" DELL'EUROPA invece che punto per punto: si scompone il tempo europeo nei suoi schemi principali
     (EOF, componenti principali) e si prevedono solo quelli. Il rumore dei singoli punti sparisce, le mappe diventano
     coerenti e l'abilita' nelle prove sul passato sale (e' il principio della "pattern regression" / CCA).
  3. OCN (Optimal Climate Normals, NOAA CPC): l'anomalia media degli ultimi 10 anni per lo stesso periodo e lo stesso
     punto. Per la temperatura in Europa e' il predittore stagionale singolo piu' affidabile (riscaldamento non lineare).
  4. Nuovi indici: MJO (onda tropicale che sposta la NAO dopo 1-3 settimane, Cassou 2008), mare Mediterraneo (ERSST),
     AMO ricalcolata da ERSST (la serie NOAA si e' fermata nel 2023) e vortice polare aggiornato col GFS
     (la rianalisi NCEP/NCAR si e' fermata a marzo 2026: senza correzione il vortice non veniva piu' usato).
  5. Piu' esempi: 5 date per anno (±14 giorni) invece di 3.
  6. Affidabilita' onesta: validazione incrociata per gruppi di anni, rifacendo anche gli schemi EOF senza gli anni
     da prevedere; per i periodi con EC46 l'affidabilita' e' quella combinata delle due fonti.

Uso: python -m motore.tendenza --out uscita_tendenza --cache cartella_memoria [--prova]
"""
import argparse
import json
import os
import re
import shutil
from datetime import date, datetime, timedelta, timezone

import numpy as np

from motore import stagionale as st

DATASET = "https://psl.noaa.gov/thredds/dodsC/Datasets/ncep.reanalysis.dailyavgs/"
G0 = date(1950, 1, 1)
DAILY = {
    "NAO": "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.nao.cdas.z500.19500101_current.csv",
    "AO": "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.ao.cdas.z1000.19500101_current.csv",
    "PNA": "https://ftp.cpc.ncep.noaa.gov/cwlinks/norm.daily.pna.cdas.z500.19500101_current.csv",
}
MJO_URL = "http://www.bom.gov.au/climate/mjo/graphics/rmm.74toRealtime.txt"
MENSILI = ["ENSO", "QBO", "AMO", "EA", "SCA", "EAWR", "POL", "MEDSST"]
NOMI = {
    "NAO10": "NAO degli ultimi 10 giorni", "NAO30": "NAO dell'ultimo mese", "AO10": "AO degli ultimi 10 giorni",
    "AO30": "AO dell'ultimo mese", "PNA30": "PNA dell'ultimo mese", "VORT10": "vortice polare",
    "VORTD": "tendenza del vortice polare", "MJO1": "MJO (Oceano Indiano / Pacifico)", "MJO2": "MJO (Continente Marittimo)",
    "ENSO": "El Niño / La Niña", "QBO": "QBO", "AMO": "Atlantico (AMO)",
    "EA": "East Atlantic (EA)", "SCA": "Scandinavo (SCA)", "EAWR": "East Atlantic / West Russia",
    "POL": "Polare-Eurasiatico", "MEDSST": "mare Mediterraneo", "TREND": "riscaldamento globale",
    "OCN": "clima degli ultimi 10 anni", "EC46": "modello ECMWF a 46 giorni",
}
LAMBDA = [0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0]
K_PROVA = [3, 5, 8, 12, 16, 22]
SPOSTAMENTI = (-14, -7, 0, 7, 14)
MESI = st.MESI

# Affidabilita' delle anomalie settimanali EC46 sull'Europa (correlazione della media dell'ensemble con la realta')
# per settimana di anticipo: valori tipici dalla letteratura (Vitart 2014; Monhart et al. 2018, QJRMS 144).
# Si usano finche' l'archivio di verifica del sito non avra' abbastanza casi propri.
SKILL_EC46 = {"t": [0.85, 0.62, 0.42, 0.31, 0.24, 0.19], "p": [0.62, 0.36, 0.19, 0.13, 0.09, 0.07]}


def log(*a):
    print(*a, flush=True)


def gi(d):
    return (d - G0).days


# ------------------------------------------------------------------------------------------------ dati
def serie_giornaliera_cpc(url, n):
    s = np.full(n, np.nan)
    t = st._get(url)
    if not t:
        log("  non disponibile:", url)
        return s
    for riga in t.splitlines():
        p = re.split(r"[,\s]+", riga.strip())
        if len(p) >= 4 and re.fullmatch(r"\d{4}", p[0]):
            try:
                k = gi(date(int(p[0]), int(p[1]), int(p[2])))
                x = float(p[3])
            except ValueError:
                continue
            if 0 <= k < n and abs(x) < 90:
                s[k] = x
    return s


def serie_mjo(n):
    """RMM1 e RMM2 giornalieri (Wheeler e Hendon 2004, Bureau of Meteorology) dal 1974."""
    r1, r2 = np.full(n, np.nan), np.full(n, np.nan)
    t = st._get(MJO_URL)
    if not t:
        log("  MJO non disponibile")
        return r1, r2
    for riga in t.splitlines():
        p = riga.split()
        if len(p) >= 5 and re.fullmatch(r"\d{4}", p[0]):
            try:
                k = gi(date(int(p[0]), int(p[1]), int(p[2])))
                a, b = float(p[3]), float(p[4])
            except ValueError:
                continue
            if 0 <= k < n and abs(a) < 90 and abs(b) < 90:
                r1[k], r2[k] = a, b
    log(f"  MJO: {np.isfinite(r1).sum()} giorni")
    return r1, r2


# ERA5 (Copernicus/ECMWF) dall'archivio pubblico di Open-Meteo: dal 1940 fino a ~5 giorni fa, ora per ora, 0,25°.
# Si leggono solo le righe di latitudine ogni 1,5° e si fa la media di 6 punti in longitudine (celle 1,5° x 1,5°).
ERA5 = "openmeteo/data/copernicus_era5/"
E5_LAT = np.arange(30.0, 72.01, 1.5)
E5_IX0, E5_NX = int((st.LON[0] + 180) * 4), 46
E5_LON = st.LON[0] + 0.625 + 1.5 * np.arange(E5_NX)
EPOCA = date(1970, 1, 1)


def _s3():
    import fsspec
    return fsspec.filesystem("s3", anon=True)


def _leggi_file(fs, percorso):
    """Righe di latitudine dell'Europa da un file .om di ERA5: [righe, celle, ore] (media di 6 punti in longitudine)."""
    import omfiles
    from concurrent.futures import ThreadPoolExecutor

    def riga(lat):
        iy = int(round((lat + 90) * 4))
        for prova in range(4):
            try:
                rd = omfiles.OmFileReader.from_fsspec(fs, percorso)
                x = np.asarray(rd[iy:iy + 1, E5_IX0:E5_IX0 + 6 * E5_NX, :], dtype="float32")[0]
                return x.reshape(E5_NX, 6, -1).mean(axis=1)
            except Exception as e:  # noqa: BLE001
                err = e
        raise err
    with ThreadPoolExecutor(29) as ex:
        return np.stack(list(ex.map(riga, E5_LAT)))


def _giornaliero(x, somma):
    n = x.shape[-1] // 24
    y = x[..., :n * 24].reshape(x.shape[0], x.shape[1], n, 24)
    ok = np.isfinite(y).all(axis=-1)
    v = y.sum(axis=-1) if somma else y.mean(axis=-1)
    return np.where(ok, v, np.nan).transpose(2, 0, 1).astype("float32")


def era5_anno(anno, fs, ultimo_chunk):
    """Temperatura media (°C) e pioggia (mm) giornaliere di un anno, da ERA5."""
    out = {}
    for var, somma in (("temperature_2m", False), ("precipitation", True)):
        if anno <= 2021:
            ore = _leggi_file(fs, f"{ERA5}{var}/year_{anno}.om")
        else:
            h0 = (date(anno, 1, 1) - EPOCA).days * 24
            h1 = (date(anno + 1, 1, 1) - EPOCA).days * 24
            pezzi = []
            for c in range(h0 // 504, min((h1 - 1) // 504, ultimo_chunk) + 1):
                x = _leggi_file(fs, f"{ERA5}{var}/chunk_{c}.om")
                a, b = max(h0, c * 504) - c * 504, min(h1, (c + 1) * 504) - c * 504
                pezzi.append(x[:, :, a:b])
            ore = np.concatenate(pezzi, axis=-1)
        out[var] = _giornaliero(ore, somma)
    g0 = gi(date(anno, 1, 1))
    nd = out["temperature_2m"].shape[0]
    validi = np.isfinite(out["temperature_2m"][:, 0, 0])
    k = np.arange(g0, g0 + nd)[validi]
    return {"k": k, "T": out["temperature_2m"][validi], "P": out["precipitation"][validi]}


def ncep_vortice(anno):
    """Vento zonale medio a 10 hPa e 60° N (rianalisi NCEP/NCAR: ERA5 di Open-Meteo non ha la stratosfera)."""
    import xarray as xr
    u = xr.open_dataset(DATASET + f"pressure/uwnd.{anno}.nc")["uwnd"].sel(level=10, lat=60.0).mean("lon").load()
    return np.array([gi(np.datetime64(t, "D").astype(object)) for t in u["time"].values]), u.values.astype("float64")


def rianalisi(n, cache):
    """Serie giornaliere dal 1950 (ERA5 per temperatura e pioggia, NCEP/NCAR per il vortice), anno per anno, memorizzate
    in `cache`: gli anni chiusi non si riscaricano; l'anno in corso si rilegge ogni giorno."""
    import time
    os.makedirs(cache, exist_ok=True)
    oggi = datetime.now(timezone.utc).date()
    fs = _s3()
    nomi = [x.split("/")[-1] for x in fs.ls(ERA5 + "temperature_2m")]
    ultimo_chunk = max(int(x[6:-3]) for x in nomi if x.startswith("chunk_"))
    lat, lon = E5_LAT, E5_LON
    T = np.full((n, len(lat), len(lon)), np.nan, dtype="float32")
    P = np.full((n, len(lat), len(lon)), np.nan, dtype="float32")
    U = np.full(n, np.nan)
    inizio = time.time()
    for anno in [oggi.year, oggi.year - 1] + list(range(oggi.year - 2, 1949, -1)):
        f = os.path.join(cache, f"e5_{anno}.npz")
        z = dict(np.load(f)) if os.path.exists(f) else None
        if z is None and time.time() - inizio > 140 * 60:
            log(f"  ERA5 {anno}: rimandato al prossimo giro (tempo esaurito)")
        elif z is None or (len(z["k"]) < 365 and anno >= oggi.year - 1):
            t0 = time.time()
            try:
                z = era5_anno(anno, fs, ultimo_chunk)
                np.savez_compressed(f, **z)
                log(f"  ERA5 {anno}: {len(z['k'])} giorni ({time.time() - t0:.0f} s)")
            except Exception as e:  # noqa: BLE001
                log(f"  ERA5 {anno} non letto: {e}")
        if z is not None:
            ok = (z["k"] >= 0) & (z["k"] < n)
            T[z["k"][ok]] = z["T"][ok]
            P[z["k"][ok]] = z["P"][ok]
        # vortice polare: dai vecchi file NCEP memorizzati, oppure scaricato solo il vento a 10 hPa
        fu = os.path.join(cache, f"r_{anno}.npz")
        fv = os.path.join(cache, f"u_{anno}.npz")
        kU = vU = None
        if os.path.exists(fv):
            zz = np.load(fv)
            kU, vU = zz["kU"], zz["U"]
        elif os.path.exists(fu):
            zz = np.load(fu)
            kU, vU = zz["kU"], zz["U"]
            if len(kU) >= 365:
                np.savez_compressed(fv, kU=kU, U=vU)
        if (kU is None or len(kU) < 365) and anno >= oggi.year - 1 or kU is None:
            try:
                kU, vU = ncep_vortice(anno)
                np.savez_compressed(fv, kU=kU, U=vU)
            except Exception as e:  # noqa: BLE001
                log(f"  vortice NCEP {anno} non letto: {e}")
        if kU is not None:
            okU = (kU >= 0) & (kU < n)
            U[kU[okU]] = vU[okU]
    # i vecchi file completi della rianalisi NCEP non servono piu': si tolgono per non gonfiare la memoria
    for x in os.listdir(cache):
        if x.startswith("r_"):
            os.remove(os.path.join(cache, x))
    return T, P, U, lat, lon


def anomalie(s):
    """Anomalia rispetto al clima 1991-2020 del giorno dell'anno (lisciato su 31 giorni). s: [giorni, ...]."""
    n = s.shape[0]
    giorni = [G0 + timedelta(days=k) for k in range(n)]
    doy = np.array([min(g.timetuple().tm_yday, 365) - 1 for g in giorni])
    anni = np.array([g.year for g in giorni])
    sel = (anni >= 1991) & (anni <= 2020)
    clima = np.stack([np.nanmean(s[sel & (doy == d)], axis=0) for d in range(365)])
    pad = np.concatenate([clima[-15:], clima, clima[:15]])
    c = np.cumsum(np.concatenate([np.zeros((1,) + pad.shape[1:]), pad]), axis=0)
    lis = (c[31:] - c[:-31]) / 31
    return (s - lis[doy]).astype("float32"), lis, doy


# ------------------------------------------------------------------------------------------------ dati "di oggi" dai modelli
def _info(ds):
    from motore import fonti
    return fonti.ultimo(ds) if hasattr(fonti, "ultimo") else fonti.info(ds)


def vortice_gfs(cache, k_oggi, lisU):
    """Vento zonale medio a 10 hPa e 60° N dall'analisi GFS di oggi (la rianalisi NCEP/NCAR si e' fermata):
    i valori si accumulano giorno per giorno nella memoria, cosi' le medie di 10 giorni tornano complete."""
    f = os.path.join(cache, "vortice_gfs.json")
    memoria = {}
    if os.path.exists(f):
        try:
            memoria = json.load(open(f))
        except Exception:
            memoria = {}
    try:
        from motore import fonti
        info = _info("ncep_gfs025")
        v = info["valid_times"][0]
        fo = fonti.FileOM("ncep_gfs025", info, v)
        try:
            la, lo, u = fo.leggi("wind_u_component_10hPa", [-180, 180, 59.8, 60.2])
        finally:
            fo.chiudi()
        u = np.asarray(u, dtype=float)
        valore = float(np.nanmean(u))
        g = datetime.strptime(v[:10], "%Y-%m-%d").date()
        memoria[g.isoformat()] = valore
        json.dump(memoria, open(f, "w"))
        log(f"  vortice dal GFS ({v}): {valore:.1f} m/s")
    except Exception as e:  # noqa: BLE001
        log("  vortice dal GFS non disponibile:", e)
    out = {}
    for s, val in memoria.items():
        k = gi(date.fromisoformat(s))
        doy = min((G0 + timedelta(days=k)).timetuple().tm_yday, 365) - 1
        out[k] = val - float(lisU[doy])
    return out


def ec46(lat, lon):
    """Anomalie settimanali EC46 (temperatura in °C, pioggia in mm/giorno) portate sulla griglia della rianalisi.
    Ritorna (giorno di emissione, [(inizio settimana, campo T, campo P)])."""
    try:
        from motore import fonti
        info = _info("ecmwf_ec46_weekly")
        rif = datetime.strptime(info["reference_time"][:10], "%Y-%m-%d").date()
        dlat, dlon = abs(lat[1] - lat[0]), abs(lon[1] - lon[0])
        settimane = []
        for v in info["valid_times"]:
            fo = fonti.FileOM("ecmwf_ec46_weekly", info, v)
            try:
                rq = [float(lon.min() - dlon), float(lon.max() + dlon), float(lat.min() - dlat), float(lat.max() + dlat)]
                la, lo, t = fo.leggi("temperature_2m_anomaly", rq)
                _, _, p = fo.leggi("precipitation_anomaly", rq)
                pm = fo.leggi("precipitation_mean", rq)[2] if fo.ha("precipitation_mean") else None
            finally:
                fo.chiudi()
            # la pioggia di EC46 e' il totale della settimana: se le medie sono "grandi" si divide per 7
            if pm is not None and np.nanmedian(pm) > 5:
                p = p / 7.0
            # media dei punti EC46 dentro ogni cella della griglia della rianalisi
            iy = np.clip(np.round((la - lat[0]) / (lat[1] - lat[0])).astype(int), 0, len(lat) - 1)
            ix = np.clip(np.round((lo - lon[0]) / (lon[1] - lon[0])).astype(int), 0, len(lon) - 1)
            campi = []
            for x in (t, p):
                s = np.zeros((len(lat), len(lon)))
                c = np.zeros((len(lat), len(lon)))
                ok = np.isfinite(x)
                np.add.at(s, (iy[ok], ix[ok]), x[ok])
                np.add.at(c, (iy[ok], ix[ok]), 1)
                campi.append(np.where(c > 0, s / np.maximum(c, 1), np.nan))
            settimane.append((datetime.strptime(v[:10], "%Y-%m-%d").date(), campi[0], campi[1]))
        log(f"  EC46 emesso il {rif}: {len(settimane)} settimane, T media Europa settimana 1 = {np.nanmean(settimane[0][1]):+.2f} °C")
        return rif, settimane
    except Exception as e:  # noqa: BLE001
        log("  EC46 non disponibile:", e)
        return None, []


def ec46_periodo(rif, settimane, ini, fin):
    """Anomalia EC46 media sul periodo, quota di giorni coperti e settimana di anticipo media."""
    if not settimane:
        return None
    giorni = [(ini + timedelta(days=j)) for j in range(((fin - ini).days + 1))]
    T, P, pesi, sett = [], [], [], []
    for g in giorni:
        for w, (s0, ct, cp) in enumerate(settimane):
            if s0 <= g < s0 + timedelta(days=7):
                T.append(ct)
                P.append(cp)
                sett.append(min(5, max(0, ((g - rif).days - 1) // 7)))
                break
    if not T:
        return None
    return dict(t=np.nanmean(np.stack(T), axis=0), p=np.nanmean(np.stack(P), axis=0),
                copertura=len(T) / len(giorni), sett=sett)


# ------------------------------------------------------------------------------------------------ predittori
def media(s, k, giorni):
    v = s[max(0, k - giorni + 1):k + 1]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def predittori(k, d, ind_m):
    g = G0 + timedelta(days=k)
    im = st.idx(g.year, g.month) - 1
    x = {"NAO10": media(d["NAO"], k, 10), "NAO30": media(d["NAO"], k, 30), "AO10": media(d["AO"], k, 10),
         "AO30": media(d["AO"], k, 30), "PNA30": media(d["PNA"], k, 30),
         "VORT10": media(d["aU"], k, 10), "VORTD": media(d["aU"], k, 10) - media(d["aU"], k - 10, 10),
         "MJO1": media(d["RMM1"], k, 7), "MJO2": media(d["RMM2"], k, 7),
         "TREND": (g.year - 1990) / 30.0}
    for nome in MENSILI:
        s = ind_m.get(nome)
        v = np.nan
        for j in range(im, im - 3, -1):
            if s is not None and 0 <= j < len(s) and np.isfinite(s[j]):
                v = float(s[j])
                break
        x[nome] = v
    return x


def periodi(oggi):
    out = []
    lun = oggi + timedelta(days=(7 - oggi.weekday()) % 7 or 7)
    for s in range(6):
        a = lun + timedelta(days=7 * s)
        out.append(("settimana", a, a + timedelta(days=6)))
    g = oggi.day
    a = date(oggi.year, oggi.month, 11 if g <= 10 else 21) if g <= 20 else date(oggi.year + (oggi.month == 12), oggi.month % 12 + 1, 1)
    for _ in range(18):
        b = date(a.year, a.month, 10) if a.day == 1 else date(a.year, a.month, 20) if a.day == 11 else \
            date(a.year + (a.month == 12), a.month % 12 + 1, 1) - timedelta(days=1)
        out.append(("decade", a, b))
        a = b + timedelta(days=1)
    a = date(oggi.year + (oggi.month == 12), oggi.month % 12 + 1, 1)
    for _ in range(3):
        b = date(a.year + (a.month == 12), a.month % 12 + 1, 1) - timedelta(days=1)
        out.append(("mese", a, b))
        a = b + timedelta(days=1)
    return out


def nome_periodo(tipo, a, b):
    if tipo == "mese":
        return f"{MESI[a.month - 1]} {a.year}"
    if tipo == "decade":
        return f"{['1ª', '2ª', '3ª'][min((a.day - 1) // 10, 2)]} decade di {MESI[a.month - 1]}"
    return f"{a.day} {MESI[a.month - 1][:3]} – {b.day} {MESI[b.month - 1][:3]}"


# ------------------------------------------------------------------------------------------------ il modello statistico
def _ridge(A, B, lam):
    return np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)


def modello_eof(Xs, Y, O, anni, w, xs_now, o_now):
    """Regressione sui modi principali (EOF) del campo europeo.
    Xs: indici standardizzati [n, q]; Y: anomalie [n, P]; O: campo OCN di ogni esempio [n, P];
    w: pesi d'area [P]; xs_now, o_now: valori di oggi.
    Ritorna previsione [P], correlazione nelle prove sul passato [P], errore tipico [P], contributi degli indici [q, P],
    contributo OCN [P], numero di modi usati."""
    n, P = Y.shape
    anni_u = np.unique(anni)
    gruppi = np.array_split(np.random.default_rng(1).permutation(anni_u), 10)
    Kmax = max(K_PROVA)
    # --- validazione incrociata: per ogni gruppo di anni si rifanno media, EOF e regressioni senza quegli anni
    prev_cv = {k: np.zeros((n, P)) for k in K_PROVA}
    mse_lam = np.zeros((len(LAMBDA), Kmax))
    for g in gruppi:
        te = np.isin(anni, g)
        tr = ~te
        mu = Y[tr].mean(0)
        Z = (Y[tr] - mu) * w
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        V = Vt[:Kmax].T                                   # [P, K]
        pc_tr = Z @ V
        pc_te = ((Y[te] - mu) * w) @ V
        oc_tr = ((O[tr] - mu) * w) @ V
        oc_te = ((O[te] - mu) * w) @ V
        stima = np.zeros((te.sum(), Kmax))
        for j in range(Kmax):
            A_tr = np.column_stack([np.ones(tr.sum()), Xs[tr], oc_tr[:, j]])
            A_te = np.column_stack([np.ones(te.sum()), Xs[te], oc_te[:, j]])
            migliore = None
            for li, lam in enumerate(LAMBDA):
                b = _ridge(A_tr, pc_tr[:, j], lam)
                e = A_te @ b
                mse_lam[li, j] += np.sum((e - pc_te[:, j]) ** 2)
                if migliore is None:
                    migliore = {}
                migliore[li] = e
            stima[:, j] = migliore[3]                     # provvisorio: lambda medio, sostituito sotto
        # ricostruzioni con K modi (si rifara' con il lambda scelto)
        for k in K_PROVA:
            prev_cv[k][te] = mu + (stima[:, :k] @ V[:, :k].T) / w
    lam_j = [LAMBDA[int(np.argmin(mse_lam[:, j]))] for j in range(Kmax)]
    # secondo giro con il lambda scelto per ogni modo
    prev_cv = {k: np.zeros((n, P)) for k in K_PROVA}
    for g in gruppi:
        te = np.isin(anni, g)
        tr = ~te
        mu = Y[tr].mean(0)
        Z = (Y[tr] - mu) * w
        U, S, Vt = np.linalg.svd(Z, full_matrices=False)
        V = Vt[:Kmax].T
        pc_tr = Z @ V
        oc_tr = ((O[tr] - mu) * w) @ V
        oc_te = ((O[te] - mu) * w) @ V
        stima = np.zeros((te.sum(), Kmax))
        for j in range(Kmax):
            A_tr = np.column_stack([np.ones(tr.sum()), Xs[tr], oc_tr[:, j]])
            A_te = np.column_stack([np.ones(te.sum()), Xs[te], oc_te[:, j]])
            stima[:, j] = A_te @ _ridge(A_tr, pc_tr[:, j], lam_j[j])
        for k in K_PROVA:
            prev_cv[k][te] = mu + (stima[:, :k] @ V[:, :k].T) / w

    def corr(a, b):
        a, b = a - a.mean(0), b - b.mean(0)
        return (a * b).sum(0) / np.maximum(np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0)), 1e-12)

    punteggio = {k: float(np.average(corr(prev_cv[k], Y), weights=w ** 2)) for k in K_PROVA}
    K = max(punteggio, key=punteggio.get)
    r = corr(prev_cv[K], Y)
    sig = np.sqrt(np.mean((prev_cv[K] - Y) ** 2, axis=0))
    # --- modello finale con tutti gli anni
    mu = Y.mean(0)
    Z = (Y - mu) * w
    U, S, Vt = np.linalg.svd(Z, full_matrices=False)
    V = Vt[:K].T
    pc = Z @ V
    oc = ((O - mu) * w) @ V
    oc_now = ((o_now - mu) * w) @ V
    stima_now = np.zeros(K)
    contrib_pc = np.zeros((Xs.shape[1] + 1, K))
    for j in range(K):
        A = np.column_stack([np.ones(n), Xs, oc[:, j]])
        b = _ridge(A, pc[:, j], lam_j[j])
        a_now = np.concatenate([[1.0], xs_now, [oc_now[j]]])
        stima_now[j] = a_now @ b
        contrib_pc[:, j] = b[1:] * a_now[1:]
    prev = mu + (stima_now @ V.T) / w
    contrib = (contrib_pc @ V.T) / w                       # [q+1, P]: indici e, in fondo, OCN
    return prev, r, sig, contrib[:-1], contrib[-1], K, punteggio


def combina(prev_s, r_s, prev_d, r_d):
    """Fusione di due previsioni con pesi dall'affidabilita' (media pesata con l'inverso dell'errore).
    Il modello statistico conta la meta' quando c'e' EC46, perche' le due fonti si sovrappongono in parte
    (anche EC46 'vede' NAO, vortice ed El Niño)."""
    rs = np.clip(np.nan_to_num(r_s), 0, 0.95)
    rd = np.clip(np.nan_to_num(r_d), 0, 0.95)
    ws = 0.5 * rs ** 2 / (1 - rs ** 2)
    wd = rd ** 2 / (1 - rd ** 2)
    tot = ws + wd
    prev = np.where(tot > 0, (ws * prev_s + wd * np.nan_to_num(prev_d)) / np.maximum(tot, 1e-9), prev_s)
    prev = np.where(np.isfinite(prev_d), prev, prev_s)
    r = np.sqrt(1 - 1 / (1 + tot))
    r = np.where(np.isfinite(prev_d), np.maximum(r, rs), rs)
    quota_d = np.where(np.isfinite(prev_d) & (tot > 0), wd / np.maximum(tot, 1e-9), 0.0)
    return prev, r, quota_d


# ------------------------------------------------------------------------------------------------ principale
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="cache_tendenza")
    ap.add_argument("--prova", action="store_true", help="calcola e stampa i punteggi senza disegnare")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    oggi = datetime.now(timezone.utc).date()
    n = gi(oggi) + 1
    log("Indici mensili...")
    ind_m = st.scarica_indici(oggi)
    log("Indici giornalieri...")
    d = {k: serie_giornaliera_cpc(u, n) for k, u in DAILY.items()}
    d["RMM1"], d["RMM2"] = serie_mjo(n)
    log("Rianalisi giornaliera...")
    T, P, U, lat, lon = rianalisi(n, a.cache)
    aT, climaT, doy = anomalie(T)
    aP, climaP, _ = anomalie(P)
    aU, lisU, _ = anomalie(U)
    for k, v in vortice_gfs(a.cache, n - 1, lisU).items():
        if 0 <= k < n:
            aU[k] = v
    d["aU"] = aU
    ultimo = int(np.where(np.isfinite(T[:, 0, 0]))[0].max())
    log("Rianalisi fino al", G0 + timedelta(days=ultimo))
    k_ora = max([k for k in range(n - 1, n - 20, -1) if np.isfinite(d["NAO"][k])] or [n - 1])
    oggi_d = G0 + timedelta(days=k_ora)
    x_ora = predittori(k_ora, d, ind_m)
    nomi = list(x_ora)
    log("Indici di oggi:", {k: round(v, 2) for k, v in x_ora.items() if np.isfinite(v)})
    log("Modello EC46...")
    rif46, sett46 = ec46(lat, lon)
    ny, nx = len(lat), len(lon)
    w = np.repeat(np.sqrt(np.cos(np.radians(lat)))[:, None], nx, axis=1).ravel()
    anno_giorni = 365.2425
    risultati, riepilogo = [], []
    for num, (tipo, ini, fin) in enumerate(periodi(oggi)):
        off0, lung = (ini - oggi_d).days, (fin - ini).days + 1
        righe, yT, yP, oT, oP, anni = [], [], [], [], [], []
        for anno in range(1951, oggi.year):
            for sposta in SPOSTAMENTI:
                g = date(anno, oggi_d.month, min(oggi_d.day, 28)) + timedelta(days=sposta)
                k = gi(g)
                k1, k2 = k + off0, k + off0 + lung
                if k2 > ultimo:
                    continue
                righe.append(predittori(k, d, ind_m))
                yT.append(np.nanmean(aT[k1:k2], axis=0).ravel())
                yP.append(np.nanmean(aP[k1:k2], axis=0).ravel())
                # OCN: media dello stesso periodo nei 10 anni precedenti
                ocT, ocP = [], []
                for j in range(1, 11):
                    s = int(round(j * anno_giorni))
                    if k1 - s >= 0:
                        ocT.append(np.nanmean(aT[k1 - s:k2 - s], axis=0))
                        ocP.append(np.nanmean(aP[k1 - s:k2 - s], axis=0))
                oT.append(np.nanmean(ocT, axis=0).ravel() if ocT else np.zeros(ny * nx))
                oP.append(np.nanmean(ocP, axis=0).ravel() if ocP else np.zeros(ny * nx))
                anni.append(anno)
        if len(righe) < 80:
            log(f"  {tipo} {ini}: pochi esempi ({len(righe)})")
            continue
        X = np.array([[x[k] for k in nomi] for x in righe], dtype="float64")
        mu, sd = np.nanmean(X, axis=0), np.nanstd(X, axis=0)
        sd[~np.isfinite(sd) | (sd == 0)] = 1.0
        xo = np.array([x_ora[k] for k in nomi])
        usa = np.isfinite(mu) & (np.isfinite(X).mean(axis=0) > 0.5) & np.isfinite(xo)
        usa[nomi.index("TREND")] = True
        Xs = np.where(np.isfinite(X), (X - mu) / sd, 0.0)[:, usa]
        xs = np.where(np.isfinite(xo), (xo - mu) / sd, 0.0)[usa]
        nomi_u = [k for k, u in zip(nomi, usa) if u]
        anni = np.array(anni)
        # OCN di oggi: lo stesso periodo negli ultimi 10 anni osservati
        k1o = gi(ini)
        ocn_now = {}
        for var, A in (("t", aT), ("p", aP)):
            vals = []
            for j in range(1, 12):
                s = int(round(j * anno_giorni))
                if k1o - s + lung <= ultimo + 1:
                    vals.append(np.nanmean(A[k1o - s:k1o - s + lung], axis=0))
                if len(vals) == 10:
                    break
            ocn_now[var] = np.nanmean(vals, axis=0).ravel()
        dd = [min((ini + timedelta(days=j)).timetuple().tm_yday, 365) - 1 for j in range(lung)]
        clP = np.mean(climaP[dd], axis=0)
        dyn = ec46_periodo(rif46, sett46, ini, fin)
        voce = {"tipo": tipo, "nome": nome_periodo(tipo, ini, fin), "dal": ini.isoformat(), "al": fin.isoformat(),
                "esempi": len(righe), "immagini": {}}
        for var, Y, O in (("t", np.array(yT), np.array(oT)), ("p", np.array(yP), np.array(oP))):
            riga_ok = np.isfinite(Y).mean(axis=1) > 0.5
            Y, O = np.nan_to_num(Y[riga_ok]), np.nan_to_num(O[riga_ok])
            prev_s, r_s, sig, contrib, c_ocn, K, punt = modello_eof(Xs[riga_ok], Y, O, anni[riga_ok], w, xs,
                                                                    np.nan_to_num(ocn_now[var]))
            sd_obs = Y.std(0)
            # dove le prove sul passato dicono che gli indici non aiutano (correlazione sotto 0,2) l'anomalia si attenua
            # verso la media: meglio dire "nella norma" che dare un segnale che nel passato non ha funzionato
            prev_s = prev_s * np.clip(r_s / 0.2, 0, 1)
            # parte dinamica (EC46)
            if dyn is not None:
                sk = np.mean([SKILL_EC46[var][s] for s in dyn["sett"]]) * dyn["copertura"]
                prev_d = dyn[var].ravel()
                prev, r, quota_d = combina(prev_s, r_s, prev_d, np.full_like(r_s, sk))
            else:
                sk, prev, r, quota_d = 0.0, prev_s, r_s, np.zeros_like(r_s)
            sig_c = sd_obs * np.sqrt(np.maximum(1 - np.clip(r, 0, 0.98) ** 2, 0.04))
            prev2, r2, sig2 = prev.reshape(ny, nx), r.reshape(ny, nx), sig_c.reshape(ny, nx)
            prob = st.prob_sopra(prev2, sig2)
            box = {}
            box_r_s = st.media_box(r_s.reshape(ny, nx), lat, lon, st.CENTRO_ITALIA)
            if var == "t":
                box["anomalia"] = round(st.media_box(prev2, lat, lon, st.CENTRO_ITALIA), 2)
                box["solo_indici"] = round(st.media_box(prev_s.reshape(ny, nx), lat, lon, st.CENTRO_ITALIA), 2)
            else:
                perc = 100 * prev2 / np.maximum(clP, 0.2)
                box["percento"] = int(round(st.media_box(perc, lat, lon, st.CENTRO_ITALIA)))
                box["anomalia"] = round(st.media_box(prev2, lat, lon, st.CENTRO_ITALIA), 2)
                box["solo_indici"] = int(round(st.media_box(100 * prev_s.reshape(ny, nx) / np.maximum(clP, 0.2), lat, lon, st.CENTRO_ITALIA)))
            box["prob_sopra"] = int(round(st.media_box(prob, lat, lon, st.CENTRO_ITALIA)))
            box["abilita"] = round(st.media_box(r2, lat, lon, st.CENTRO_ITALIA), 2)
            box["abilita_indici"] = round(box_r_s, 2)
            box["abilita_europa"] = round(float(np.average(r, weights=w ** 2)), 2)
            box["quota_ec46"] = int(round(100 * st.media_box(quota_d.reshape(ny, nx), lat, lon, st.CENTRO_ITALIA)))
            box["modi"] = K
            ct = [(st.media_box(contrib[j].reshape(ny, nx), lat, lon, st.CENTRO_ITALIA), nomi_u[j]) for j in range(len(nomi_u))]
            ct.append((st.media_box(c_ocn.reshape(ny, nx), lat, lon, st.CENTRO_ITALIA), "OCN"))
            ct.sort(key=lambda z: -abs(z[0]))
            peso_s = 1 - box["quota_ec46"] / 100
            perche = []
            if box["quota_ec46"] >= 50:
                perche.append({"indice": "EC46", "nome": NOMI["EC46"], "valore": round(sk, 2), "effetto": None})
            perche += [{"indice": c[1], "nome": NOMI.get(c[1], c[1]),
                        "valore": round(x_ora[c[1]], 2) if c[1] in x_ora and np.isfinite(x_ora[c[1]]) else 0.0,
                        "effetto": round(c[0] * peso_s, 3)} for c in ct[:3] if abs(c[0]) > 0.02]
            box["perche"] = perche[:3]
            voce[var] = box
            if a.prova:
                continue
            sotto = (f"Tendenza MeteoNerola al {oggi_d:%d/%m/%Y} · indici + clima recente" +
                     (f" + ECMWF a 46 giorni (peso {box['quota_ec46']}% sull'Italia centrale)" if dyn is not None else "") +
                     " · colori sbiaditi: affidabilità bassa")
            if var == "t":
                st.disegna(lat, lon, prev2, f"Temperatura · {voce['nome']}", sotto, os.path.join(a.out, f"t_{num}.png"),
                           np.arange(-2.5, 2.51, 0.25), "RdBu_r", "°C rispetto alla media 1991-2020", sbiadisci=r2)
                voce["immagini"]["temperatura"] = f"t_{num}.png"
            else:
                st.disegna(lat, lon, np.clip(100 * prev2 / np.maximum(clP, 0.2), -60, 60), f"Pioggia · {voce['nome']}", sotto,
                           os.path.join(a.out, f"p_{num}.png"), np.arange(-50, 51, 10), "BrBG",
                           "% rispetto alla pioggia normale 1991-2020", sbiadisci=r2)
                voce["immagini"]["pioggia"] = f"p_{num}.png"
                st.disegna(lat, lon, r2, f"Affidabilità · {voce['nome']}",
                           "Correlazione stimata tra previsione e realtà (prove sul passato; per le prime settimane insieme a EC46)",
                           os.path.join(a.out, f"a_{num}.png"), np.arange(0, 0.91, 0.1), "viridis", "correlazione (affidabilità)")
                voce["immagini"]["affidabilita"] = f"a_{num}.png"
            riepilogo.append((voce["nome"], var, K, punt))
        risultati.append(voce)
        log(f"  {voce['nome']}: T {voce['t']['anomalia']:+.2f} (r={voce['t']['abilita']}, solo indici r={voce['t']['abilita_indici']}, "
            f"Europa r={voce['t']['abilita_europa']}, EC46 {voce['t']['quota_ec46']}%, modi {voce['t']['modi']}) · "
            f"P {voce['p']['percento']:+d}% (r={voce['p']['abilita']}, solo indici r={voce['p']['abilita_indici']}, Europa r={voce['p']['abilita_europa']})")
    uscita = {"versione": 2, "emessa": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ"), "indici_al": oggi_d.isoformat(),
              "rianalisi_al": (G0 + timedelta(days=ultimo)).isoformat(), "ec46_emesso": rif46.isoformat() if rif46 else None,
              "indici": {k: (round(v, 2) if np.isfinite(v) else None) for k, v in x_ora.items()},
              "nomi": NOMI, "periodi": risultati,
              "fonti": ["ECMWF, previsioni a 46 giorni (EC46) tramite Open-Meteo, CC BY 4.0",
                        "NOAA CPC (NAO, AO, PNA giornalieri; EA, SCA, EA/WR, POL)", "Bureau of Meteorology (MJO)",
                        "NOAA PSL (ENSO, QBO, ERSST v5 per Atlantico e Mediterraneo)", "GFS (vortice polare di oggi)",
                        "ERA5 di Copernicus/ECMWF tramite Open-Meteo (temperatura e pioggia dal 1950, CC BY 4.0)", "Rianalisi NCEP/NCAR (vortice polare dal 1950)"]}
    with open(os.path.join(a.out, "tendenza.json"), "w") as f:
        json.dump(uscita, f, ensure_ascii=False, separators=(",", ":"))
    pagina = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tendenza.html")
    if os.path.exists(pagina):
        shutil.copy(pagina, os.path.join(a.out, "index.html"))
    log("Scritto tendenza.json con", len(risultati), "periodi")


if __name__ == "__main__":
    main()
