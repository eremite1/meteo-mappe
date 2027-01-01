"""
Catalogo: modelli, aree geografiche e parametri (con colori e modo di calcolo).
Per aggiungere un parametro basta aggiungere una voce a PARAMETRI.
"""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import calcoli as C


# ---------------------------------------------------------------------------
# MODELLI
# fonti: per ogni area, i dataset dell'archivio Open-Meteo da cui leggere (in ordine di
#        preferenza: se un parametro manca nel primo si cerca nel secondo)
# aree:  passo tra le mappe (ore) e scadenza massima (ore)
# sigma: quanto lisciare il terreno per imitare quello "visto" dal modello (celle da 500 m)
# min_ore: si elaborano solo le corse lunghe almeno così (scarta le corse brevi intermedie)
# ---------------------------------------------------------------------------
MODELLI = {
    "icon2i": dict(nome="ICON-2I", ris="2,2 km", sigma=4, min_ore=40,
                   fonti={"*": ["italia_meteo_arpae_icon_2i"]},
                   aree={"lazio": (1, 72), "italia": (3, 168)}),
    "arome": dict(nome="AROME", ris="1,3 km", sigma=3, min_ore=40,
                  fonti={"*": ["meteofrance_arome_france_hd"]},
                  aree={"lazio": (1, 72)}),
    "ecmwf": dict(nome="ECMWF IFS", ris="9 km", sigma=12, min_ore=90,
                  fonti={"lazio": ["ecmwf_ifs", "ecmwf_ifs025"],
                         "italia": ["ecmwf_ifs", "ecmwf_ifs025"],
                         "mediterraneo": ["ecmwf_ifs025"],
                         "europa": ["ecmwf_ifs025"]},
                  # Europa fino a 15 giorni (dopo 144 ore i dati sono ogni 6 ore: le mappe seguono da sole).
                  # Le corse delle 06 e 18 arrivano solo a 144 ore: per l'Europa si usa sempre l'ultima corsa lunga (00 o 12)
                  aree={"lazio": (3, 72), "italia": (3, 168), "mediterraneo": (3, 240), "europa": (3, 360)},
                  # (29/12/2026) anche il Mediterraneo usa sempre la corsa lunga (00 o 12): con quelle delle 06 e 18
                  # si fermava a 144 ore invece di 240
                  min_ore_aree={"europa": 300, "mediterraneo": 200},
                  ris_aree={"europa": "0,25° ≈ 25 km"}),
    "ukmo": dict(nome="UKMO", ris="10 km", sigma=14, min_ore=90,
                 fonti={"*": ["ukmo_global_deterministic_10km"]},
                 aree={"lazio": (3, 72), "italia": (3, 168), "mediterraneo": (3, 168), "europa": (3, 168)}),
    "gfs": dict(nome="GFS", ris="13 km", sigma=18, min_ore=90,
                fonti={"lazio": ["ncep_gfs013", "ncep_gfs025"], "italia": ["ncep_gfs013", "ncep_gfs025"],
                       "mediterraneo": ["ncep_gfs013", "ncep_gfs025"], "europa": ["ncep_gfs013", "ncep_gfs025"]},
                aree={"lazio": (3, 72), "italia": (3, 168), "mediterraneo": (3, 240), "europa": (3, 384)}),   # Europa fino a 16 giorni
    "iconeu": dict(nome="ICON-EU", ris="7 km", sigma=10, min_ore=90,
                   fonti={"*": ["dwd_icon_eu_native"]},
                   # Lazio aggiunto il 30 novembre 2026 (7 km: come ECMWF/UKMO sul Lazio)
                   aree={"lazio": (3, 72), "italia": (3, 120), "mediterraneo": (3, 120), "europa": (3, 120)}),   # ICON-EU arriva a 120 ore
    # (26/12/2026) altri modelli globali gratuiti, per le mappe e per il multimodello
    "aifs": dict(nome="ECMWF AIFS", ris="0,25° ≈ 28 km · IA", sigma=30, min_ore=200,
                 fonti={"*": ["ecmwf_aifs025_single"]},
                 aree={"italia": (6, 240), "mediterraneo": (6, 240), "europa": (6, 360)}),
    "arpege": dict(nome="ARPEGE", ris="0,1° ≈ 11 km", sigma=15, min_ore=90,
                   fonti={"*": ["meteofrance_arpege_europe"]},
                   aree={"lazio": (3, 72), "italia": (3, 102), "mediterraneo": (3, 102), "europa": (3, 102)}),
    "icon": dict(nome="ICON globale", ris="13 km", sigma=18, min_ore=150,
                 fonti={"*": ["dwd_icon_global_native"]},
                 aree={"italia": (3, 180), "mediterraneo": (3, 180), "europa": (3, 180)}),
    "gem": dict(nome="GEM", ris="15 km", sigma=20, min_ore=200,
                fonti={"*": ["cmc_gem_gdps_15km", "cmc_gem_gdps_15km_upper_level"]},
                aree={"italia": (3, 240), "mediterraneo": (3, 240), "europa": (3, 240)}),
    # (01/01/2027) modelli ad altissima risoluzione dell'Agenzia ItaliaMeteo su MeteoHub (motore/fonte_meteohub.py)
    "moloch": dict(nome="MOLOCH", ris="≈1 km", sigma=2, min_ore=60,
                   fonti={"*": ["meteohub_moloch"]},
                   aree={"lazio": (1, 72), "italia": (3, 72)},
                   crediti="dati Agenzia ItaliaMeteo / CNR-ISAC (MeteoHub)"),
    "icon2iruc": dict(nome="ICON-2I RUC", ris="2,2 km · aggiornamento rapido", sigma=4, min_ore=20,
                      fonti={"*": ["meteohub_ruc"]},
                      aree={"lazio": (1, 24), "italia": (1, 24)},
                      crediti="dati Agenzia ItaliaMeteo (MeteoHub)"),
    # (29/12/2026) WeatherNext 3 di Google DeepMind: media dell'ensemble (64 membri) a 0,1°, un dato ogni ora fino a 15 giorni.
    # Solo parametri al suolo (le quote sono nell'archivio a pagamento). Dati letti da motore/fonte_wn3.py
    "wn3": dict(nome="WeatherNext 3", ris="0,1° ≈ 11 km · IA, media di 64 membri", sigma=15, min_ore=300,
                fonti={"*": ["weathernext3"]},
                aree={"lazio": (1, 72), "italia": (3, 168), "mediterraneo": (6, 240), "europa": (6, 360)},
                crediti="dati sperimentali Google DeepMind WeatherNext, non sostituiscono le allerte ufficiali"),
    # ENSEMBLE (30 novembre 2026): lo "spread" di ogni modello, cioè quanto le sue tante corse leggermente diverse
    # (i "membri") sono in disaccordo. Si disegnano solo le mappe di affidabilità (e la media per pressione e quota).
    "ecmwfens": dict(nome="ECMWF ENS", ris="9 km · 51 membri", sigma=12, min_ore=140,
                     fonti={"*": ["ecmwf_ifs_europe_ensemble"]},
                     aree={"italia": (6, 144), "europa": (12, 240)},
                     solo={"spread_temperatura", "spread_pressione", "spread_raffiche"},
                     variabili=[f"{v}_member{i:02d}" for v in ("temperature_2m", "pressure_msl", "wind_gusts_10m")
                                for i in range(1, 51)]),
    "gefsens": dict(nome="GEFS ENS", ris="0,25° · media dei membri", sigma=18, min_ore=200,
                    fonti={"*": ["ncep_hgefs025_ensemble_mean"]},
                    aree={"italia": (6, 240), "europa": (6, 240)},
                    solo={"spread_z500", "spread_pressione", "spread_t850", "spread_temperatura", "spread_pioggia_6h",
                          "z500_t500", "pressione", "t850"},
                    variabili=["geopotential_height_500hPa_spread", "pressure_msl_spread", "temperature_850hPa_spread",
                               "temperature_2m_spread", "precipitation_spread"]),
}


def fonti_di(modello, area):
    f = MODELLI[modello]["fonti"]
    return f.get(area) or f["*"]


# ---------------------------------------------------------------------------
# AREE GEOGRAFICHE
# ---------------------------------------------------------------------------
AREE = {
    "lazio": dict(nome="Lazio", extent=[11.3, 14.1, 40.75, 42.92], passo=0.005,   # (22/12/2026) con le isole Pontine e la punta nord sopra Acquapendente
                  proiezione="piatta", terreno=True, scala_coste="10m",
                  confini="province", frecce_ogni=0.12, figsize=(10, 8.6),
                  citta={"RM": (12.4964, 41.9028), "LT": (12.9043, 41.4676),
                         "FR": (13.3441, 41.6390), "RI": (12.8634, 42.4036),
                         "VT": (12.1081, 42.4204), "Nerola": (12.7856, 42.1606),
                         "Ponza": (12.9600, 40.8950), "Ventotene": (13.4300, 40.7970)}),
    "italia": dict(nome="Italia", extent=[6.0, 19.0, 36.0, 47.4], passo=0.03,
                   dati=[3.0, 22.0, 34.5, 48.9],
                   proiezione="lambert", centro=(12.5, 42.0), scala_coste="10m",
                   confini="regioni", frecce_ogni=0.55, figsize=(9.2, 9.4),
                   citta={"Roma": (12.50, 41.90), "Milano": (9.19, 45.46),
                          "Napoli": (14.27, 40.85), "Torino": (7.69, 45.07),
                          "Palermo": (13.36, 38.12), "Bari": (16.87, 41.12),
                          "Firenze": (11.26, 43.77), "Bologna": (11.34, 44.49),
                          "Venezia": (12.33, 45.44), "Cagliari": (9.11, 39.22),
                          "Reggio C.": (15.65, 38.11), "Pescara": (14.21, 42.46),
                          "Ancona": (13.52, 43.62), "Genova": (8.93, 44.41)}),
    # (22/12/2026) Mediterraneo centrato sull'Italia: dalla Spagna alla Turchia, dalle Alpi al Nord Africa
    "mediterraneo": dict(nome="Mediterraneo", extent=[-8.0, 33.0, 29.5, 48.5], passo=0.1,
                         dati=[-17.0, 42.0, 24.0, 55.0],
                         proiezione="lambert", centro=(12.5, 39.0), scala_coste="50m",
                         confini="stati", frecce_ogni=1.1, figsize=(10, 6.9),
                         citta={"Roma": (12.50, 41.90), "Madrid": (-3.70, 40.42), "Barcellona": (2.17, 41.39),
                                "Marsiglia": (5.37, 43.30), "Algeri": (3.06, 36.75), "Tunisi": (10.18, 36.81),
                                "Tripoli": (13.19, 32.89), "Atene": (23.73, 37.98), "Istanbul": (28.98, 41.01),
                                "Milano": (9.19, 45.46), "Palermo": (13.36, 38.12), "Belgrado": (20.46, 44.79)}),
    "europa": dict(nome="Europa", extent=[-20.0, 40.0, 33.0, 68.0], passo=0.2,
                   dati=[-52.0, 78.0, 24.0, 80.0],     # più ampia: la proiezione mostra anche gli angoli
                   proiezione="lambert", centro=(10.0, 50.0), scala_coste="50m",
                   confini="stati", frecce_ogni=2.2, figsize=(10, 7.8),
                   citta={"Roma": (12.50, 41.90), "Parigi": (2.35, 48.86),
                          "Londra": (-0.13, 51.51), "Berlino": (13.40, 52.52),
                          "Madrid": (-3.70, 40.42), "Vienna": (16.37, 48.21),
                          "Varsavia": (21.01, 52.23), "Atene": (23.73, 37.98),
                          "Oslo": (10.75, 59.91), "Kiev": (30.52, 50.45),
                          "Istanbul": (28.98, 41.01), "Lisbona": (-9.14, 38.72)}),
}


# ---------------------------------------------------------------------------
# COLORI
# ---------------------------------------------------------------------------
def cm(colori, nome):
    return LinearSegmentedColormap.from_list(nome, colori)


# stile Meteo2 (stessa scala delle mappe del WRF): viola-blu il freddo, azzurro lo zero, verde il mite, giallo-rosso il caldo
CMAP_TEMP = LinearSegmentedColormap.from_list("temp", [
    (0 / 75, "#f0b4ff"), (5 / 75, "#c86eff"), (10 / 75, "#8c28dc"), (15 / 75, "#4b14b4"), (20 / 75, "#1e3cc8"),
    (25 / 75, "#0a78f0"), (30 / 75, "#28b4ff"), (33 / 75, "#7ddcf5"), (36 / 75, "#3cc88c"), (40 / 75, "#64d23c"),
    (44 / 75, "#c8e632"), (48 / 75, "#fff03c"), (52 / 75, "#ffc81e"), (56 / 75, "#ff8c14"), (60 / 75, "#f04614"),
    (65 / 75, "#c81428"), (70 / 75, "#8c0a3c"), (75 / 75, "#5a0050")])
CMAP_PIOGGIA = ["#c8e6ff", "#96cdff", "#5aaaf5", "#1e78dc", "#00b45a", "#5ad200",
                "#c8e600", "#ffdc00", "#ffa000", "#ff3c00", "#c80078", "#800080"]
# neve: si parte da un azzurro ciano ben visibile (non bianco, altrimenti si confonde col terreno)
CMAP_NEVE = ["#8fe3f0", "#4fcbe6", "#1fa9dc", "#1f7fd2", "#3d5ccc", "#6544c4",
             "#8f33b8", "#b5249e", "#d6197c", "#e8125a"]
# vento: dal bianco (calma) al verde, poi giallo-arancio-rosso per il vento forte e viola per quello violento,
# cosi' i colori "caldi" e scuri richiamano subito l'attenzione sui valori pericolosi
CMAP_VENTO = cm(["#f4f9f4", "#c9ecc0", "#86d07f", "#3faf4f", "#f2e14c", "#f5a524", "#ec6a1c",
                 "#d7301f", "#a50f3c", "#c51b8a", "#7a1fa2", "#3f0f7a"], "vento")
# raffiche: una classe di colore netto per ogni gradino, rosso da 80 km/h, viola oltre 115 km/h
COLORI_RAFFICHE = ["#b7e4a8", "#5cc46b", "#f4e04d", "#f5b22e", "#ef7d1a", "#e04a1f",
                   "#c81e2e", "#9e0e47", "#c21fa0", "#8a2be2", "#4b1fa8", "#1c0f5a"]
CMAP_NUVOLE = cm(["#eef2f6", "#c3cbd3", "#8e99a6", "#56606c"], "nuvole")
CMAP_INSTAB = cm(["#fffbd0", "#fee391", "#fec44f", "#fe9929", "#ec7014", "#cc4c02",
                  "#b3001b", "#7a0177", "#49006a"], "instab")
CMAP_UMIDO = cm(["#f6e8c3", "#dfc27d", "#f5f5f5", "#c7eae5", "#80cdc1", "#35978f",
                 "#01665e", "#003c30"], "umido")


def livelli(da, a, passo):
    return list(np.round(np.arange(da, a + passo / 2, passo), 3))


# scala delle temperature "standard" (uguale al WRF): il passaggio dal verde all'azzurro e' esattamente a 0 °C
# al suolo, a 925 e a 850 hPa; a 500 hPa la stessa scala e' spostata di 30 gradi (confine verde/azzurro a -30 °C).
# I colori sono legati al valore, non all'intervallo della mappa: -2 °C ha sempre lo stesso azzurro chiaro.
ANCORE_TEMP = [(-45, "#fbe3fb"), (-38, "#e9a6ef"), (-32, "#c96be0"), (-26, "#9338c9"), (-20, "#5a20b0"),
               (-15, "#2b31b8"), (-10, "#1f62d8"), (-6, "#2f92f0"), (-3, "#5cbcf7"), (-0.001, "#a3def9"),
               (0, "#b6e8a6"), (4, "#6fcc5c"), (8, "#33a851"), (12, "#a6d63a"), (16, "#f4e33c"), (20, "#ffbf2e"),
               (24, "#ff8b1e"), (28, "#f04b1a"), (32, "#c8152c"), (38, "#8c0a3c"), (45, "#5a0050")]
_CMAP_T_ASS = LinearSegmentedColormap.from_list("temp_ass", [((v + 45) / 90, c) for v, c in ANCORE_TEMP], N=900)


def stile_temp(da, a, passo, zero=0, **extra):
    """Stile di una mappa di temperatura: un colore per gradino, preso dalla scala assoluta (zero = valore che
    deve cadere sul confine verde/azzurro: 0 al suolo e a 850 hPa, -30 a 500 hPa)."""
    liv = livelli(da, a, passo)
    return dict(livelli=liv, colori=colori_temp(liv, zero), extend="both", temp_zero=zero, **extra)


def colori_temp(liv, zero=0):
    """Un colore per ogni gradino tra i livelli, preso dalla scala assoluta delle temperature."""
    from matplotlib.colors import to_hex
    centri = [(liv[i] + liv[i + 1]) / 2 - zero for i in range(len(liv) - 1)]
    return [to_hex(_CMAP_T_ASS(min(max((v + 45) / 90, 0), 1))) for v in centri]


S_TEMP = stile_temp(-30, 45, 1)
S_TEMP_EU = stile_temp(-36, 44, 2)
S_PIOGGIA = dict(livelli=[0.2, 0.5, 1, 2, 5, 10, 15, 20, 30, 50, 75, 100, 150],
                 colori=CMAP_PIOGGIA, extend="max", ombra=True)
S_PIOGGIA_TOT = dict(livelli=[1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200],
                     colori=CMAP_PIOGGIA, extend="max", ombra=True)
S_NEVE = dict(livelli=[0.2, 0.5, 1, 2, 3, 5, 10, 15, 20, 30, 50],
              colori=CMAP_NEVE, extend="max", ombra=True)
S_NEVE_SUOLO = dict(livelli=[1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200],
                    colori=CMAP_NEVE, extend="max", ombra=True)


# ---------------------------------------------------------------------------
# PARAMETRI
# Ogni parametro: id, titolo, categoria, unità, stile, aree, funzione di calcolo.
# La funzione riceve "c" (contesto) e restituisce una mappa oppure un dizionario
# con chiavi: campo, contorni=(campo, livelli), frecce=(u, v).
# Se un dato necessario manca, il contesto solleva un'eccezione e la mappa viene saltata.
# ---------------------------------------------------------------------------
TUTTE = {"lazio", "italia", "mediterraneo", "europa"}
LOC = {"lazio", "italia"}
PARAMETRI = []


def P(id, titolo, categoria, unita, stile, aree, calcolo, **extra):
    PARAMETRI.append(dict(id=id, titolo=titolo, categoria=categoria, unita=unita,
                          stile=stile, aree=aree, calcolo=calcolo, **extra))


def _isobare(c, liscia):
    p = c.v("pressure_msl")
    return c.liscia(p, liscia)


def _liscia_isobare(c):
    return {"lazio": 16, "italia": 6, "mediterraneo": 3, "europa": 1.5}[c.area]


def _passo_isobare(c):
    return {"lazio": 1, "italia": 2, "mediterraneo": 4, "europa": 4}[c.area]


def _livelli_da(campo, passo):
    v = campo[np.isfinite(campo)]
    if v.size == 0:
        return [0, 1]
    return list(np.arange(np.floor(v.min() / passo) * passo, np.ceil(v.max() / passo) * passo + passo, passo))


# --- Temperatura ------------------------------------------------------------
P("temperatura", "Temperatura a 2 m", "Temperatura", "°C", S_TEMP, TUTTE,
  lambda c: c.t2m(), stile_europa=S_TEMP_EU)
P("delta_t24", "Variazione di temperatura in 24 ore", "Temperatura", "°C rispetto alla stessa ora del giorno prima (rosso più caldo, blu più freddo)",
  dict(livelli=livelli(-12, 12, 1), cmap=plt.get_cmap("RdBu_r"), extend="both"), TUTTE,
  lambda c: c.t2m() - c.prima(24).t2m())
P("tmax_giorno", "Temperatura massima della giornata", "Temperatura", "°C · la più alta tra mezzanotte e mezzanotte (ora italiana)",
  S_TEMP, TUTTE, lambda c: c.giorno("max"), stile_europa=S_TEMP_EU, giornata=True)
P("tmin_giorno", "Temperatura minima della giornata", "Temperatura", "°C · la più bassa tra mezzanotte e mezzanotte (ora italiana)",
  S_TEMP, TUTTE, lambda c: c.giorno("min"), stile_europa=S_TEMP_EU, giornata=True)
P("delta_tmax", "Massima: variazione dal giorno prima", "Temperatura", "°C · massima del giorno meno quella del giorno prima (rosso più caldo)",
  dict(livelli=livelli(-12, 12, 1), cmap=plt.get_cmap("RdBu_r"), extend="both"), TUTTE,
  lambda c: c.giorno("max") - c.giorno("max", 1), giornata=True)
P("delta_tmin", "Minima: variazione dal giorno prima", "Temperatura", "°C · minima del giorno meno quella del giorno prima (rosso più mite)",
  dict(livelli=livelli(-12, 12, 1), cmap=plt.get_cmap("RdBu_r"), extend="both"), TUTTE,
  lambda c: c.giorno("min") - c.giorno("min", 1), giornata=True)
P("percepita", "Temperatura percepita", "Temperatura", "°C (vento e umidità)", S_TEMP, LOC,
  lambda c: C.temperatura_percepita(c.t2m(), c.ur2m(), c.vel("10m")))
P("rugiada", "Punto di rugiada", "Temperatura", "°C",
  dict(livelli=livelli(-24, 28, 2), cmap=cm(["#7f3b08", "#e08214", "#fee0b6", "#f7f7f7",
                                               "#d8daeb", "#8073ac", "#2d004b"], "td"),
       extend="both"), TUTTE, lambda c: c.td2m())
P("bulbo_umido", "Temperatura di bulbo umido", "Temperatura", "°C", S_TEMP, LOC,
  lambda c: C.bulbo_umido(c.t2m(), c.ur2m()))
P("umidita", "Umidità relativa", "Temperatura", "%",
  dict(livelli=livelli(0, 100, 10), cmap=CMAP_UMIDO, extend="neither"), LOC,
  lambda c: c.ur2m())
def _gelate(c):
    """Brina o gelo secco: la temperatura della superficie viene dal modello (differenza suolo-aria applicata alla
    temperatura a 2 m corretta per la quota) oppure, se manca, dal raffreddamento con cielo sereno e vento debole."""
    t, ur, nuv, vento = c.t2m(), c.ur2m(), c.nuvole(), c.vel("10m")
    if c.ha("soil_temperature_0cm") or c.ha("soil_temperature_0_to_7cm"):
        ts = t + np.clip(c.primo("soil_temperature_0cm", "soil_temperature_0_to_7cm") - c.v("temperature_2m"), -8, 1)
    else:
        ts = t - 3.5 * np.clip((60 - nuv) / 60, 0, 1) * np.clip((15 - vento) / 15, 0, 1)
    sm = c.primo("soil_moisture_0_to_1cm", "soil_moisture_0_to_7cm", minimo=0) \
        if (c.ha("soil_moisture_0_to_1cm") or c.ha("soil_moisture_0_to_7cm")) else None
    return C.classe_gelo(t, ur, ts, vento, nuv, sm)


P("gelate", "Brina e gelate", "Temperatura",
  "brina solo con aria abbastanza umida vicino al suolo; con aria secca gelo secco (ghiaccia solo l'acqua già presente)",
  dict(livelli=[0.5, 1.5, 2.5, 3.5, 4.5, 5.5], colori=["#b39ddb", "#bfe3ff", "#4f9fe6", "#6a3d9a", "#1f3f9a"],
       extend="neither", ombra=True, etichette=C.CLASSI_GELO), LOC, _gelate)
P("zero_termico", "Zero termico", "Temperatura", "metri di quota",
  dict(livelli=livelli(0, 4500, 250), cmap=plt.get_cmap("Spectral_r"), extend="max"), TUTTE,
  lambda c: c.zero_termico())
P("quota_neve", "Quota neve", "Temperatura", "metri di quota",
  dict(livelli=livelli(0, 3000, 200), cmap=plt.get_cmap("Spectral_r"), extend="max"), TUTTE,
  lambda c: c.quota_neve())

# --- Precipitazioni -----------------------------------------------------------
P("pioggia", "Precipitazioni", "Precipitazioni", "mm nelle ore precedenti", S_PIOGGIA, TUTTE,
  lambda c: c.acc("precipitation"))
P("pioggia_isobare", "Precipitazioni e isobare", "Precipitazioni", "mm nelle ore precedenti · isobare in hPa",
  S_PIOGGIA, {"italia", "mediterraneo", "europa"},
  lambda c: dict(campo=c.acc("precipitation"),
                 contorni=(_isobare(c, _liscia_isobare(c)), None, _passo_isobare(c))))
P("pioggia_totale", "Precipitazioni totali", "Precipitazioni", "mm dall'inizio della previsione",
  S_PIOGGIA_TOT, TUTTE, lambda c: c.acc_totale("precipitation"))
P("rovesci", "Rovesci e temporali", "Precipitazioni", "mm di pioggia convettiva nelle ore precedenti",
  S_PIOGGIA, LOC, lambda c: c.acc("showers"))
P("neve", "Neve fresca", "Precipitazioni", "cm nelle ore precedenti", S_NEVE, TUTTE,
  lambda c: c.neve_acc())
P("neve_totale", "Neve fresca totale", "Precipitazioni", "cm dall'inizio della previsione",
  S_NEVE_SUOLO, LOC, lambda c: c.neve_acc(totale=True))
P("neve_suolo", "Neve al suolo", "Precipitazioni", "cm", S_NEVE_SUOLO, TUTTE,
  lambda c: c.neve_suolo())

# --- Vento ------------------------------------------------------------------
P("vento", "Vento a 10 m", "Vento", "km/h (le frecce indicano la direzione)",
  dict(livelli=[0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 75, 90, 110], cmap=CMAP_VENTO, extend="max"),
  TUTTE, lambda c: dict(campo=c.vel("10m"), frecce=c.uv("10m")))
P("raffiche", "Raffiche di vento", "Vento", "km/h",
  dict(livelli=[20, 30, 40, 50, 60, 70, 80, 90, 100, 115, 130, 150, 180], colori=COLORI_RAFFICHE,
       extend="max", ombra=True), TUTTE, lambda c: c.v("wind_gusts_10m", minimo=0, unita="vento"))
P("vento_850", "Vento a 850 hPa (~1500 m)", "Vento", "km/h",
  dict(livelli=[10, 20, 30, 40, 50, 60, 70, 80, 100, 120, 140], cmap=CMAP_VENTO, extend="max"),
  TUTTE, lambda c: dict(campo=c.vel("850hPa"), frecce=c.uv("850hPa")))
P("getto", "Corrente a getto (300 hPa)", "Vento", "km/h a circa 9000 m",
  dict(livelli=[80, 100, 120, 140, 160, 180, 200, 220, 250, 280, 320], cmap=CMAP_VENTO, extend="max"),
  {"italia", "mediterraneo", "europa"}, lambda c: dict(campo=c.vel(c.livello_getto()), frecce=c.uv(c.livello_getto())))

# --- Nuvole, pressione, visibilità -----------------------------------------
S_NUV = dict(livelli=[10, 20, 30, 40, 50, 60, 70, 80, 90, 100], cmap=CMAP_NUVOLE, extend="neither", ombra=True)
P("nuvole", "Nuvolosità totale", "Nuvole e pressione", "% di cielo coperto", S_NUV, TUTTE,
  lambda c: c.nuvole())
def _nuvole_sat(c):
    """Quanto "bianco" vedrebbe il satellite: le nuvole basse e medie sono spesse e luminose, quelle alte (cirri)
    sottili e semitrasparenti."""
    try:
        l, m, h = [c.v(f"cloud_cover_{s}", 0, 100) / 100 for s in ("low", "mid", "high")]
        return 100 * (1 - (1 - l) * (1 - 0.9 * m) * (1 - 0.55 * h))
    except Exception:  # noqa: BLE001
        return c.nuvole()


P("nuvole_satellite", "Nuvole come dal satellite", "Nuvole e pressione",
  "% · bianco = nuvole spesse, velato = nuvole alte sottili",
  dict(livelli=[0, 20, 40, 60, 80, 100], cmap=cm(["#0b1d30", "#5d6b78", "#b8c2cb", "#ffffff"], "sat"), extend="neither",
       satellite=True), TUTTE, _nuvole_sat)
P("nuvole_basse", "Nuvole basse", "Nuvole e pressione", "% (sotto i 2000 m)", S_NUV, TUTTE,
  lambda c: c.v("cloud_cover_low", 0, 100))
P("nuvole_medie", "Nuvole medie", "Nuvole e pressione", "% (2000-6000 m)", S_NUV, TUTTE,
  lambda c: c.v("cloud_cover_mid", 0, 100))
P("nuvole_alte", "Nuvole alte", "Nuvole e pressione", "% (sopra i 6000 m)", S_NUV, TUTTE,
  lambda c: c.v("cloud_cover_high", 0, 100))
P("pressione", "Pressione al livello del mare", "Nuvole e pressione", "hPa",
  dict(livelli=livelli(960, 1050, 2), cmap=plt.get_cmap("RdBu_r"), extend="both", alpha=0.55),
  TUTTE, lambda c: dict(campo=_isobare(c, _liscia_isobare(c)),
                        contorni=(_isobare(c, _liscia_isobare(c)), None, _passo_isobare(c))))
P("visibilita", "Visibilità e nebbia", "Nuvole e pressione", "km",
  dict(livelli=[0.2, 0.5, 1, 2, 5, 10], colori=["#7a7a7a", "#9a9a9a", "#b8b8b8", "#d4d4d4", "#ececec"],
       extend="min", inverso=True), LOC, lambda c: c.visibilita())
P("radiazione", "Radiazione solare", "Nuvole e pressione", "W/m²",
  dict(livelli=livelli(50, 1000, 50), cmap=plt.get_cmap("inferno"), extend="max"), LOC,
  lambda c: c.v("shortwave_radiation", minimo=0))

# --- Quota (carte sinottiche) -------------------------------------------------
# CARTA SINOTTICA ANALIZZATA (solo Europa): fronti, masse d'aria, getto, linee temporalesche, richiami caldi,
# assi di saccatura e promontorio, isobare e centri A/B (motore/analisi.py), disegnata in stile scuro
# (motore/disegno_sinottica.py). "speciale" dice a genera.py di usare quel disegno.
def _sinottica(c):
    from .analisi import Griglia, analizza
    lat, lon = c.L.griglie[c.area]
    G = Griglia(lat, lon)
    u, v = c.uv("850hPa")
    mslp = _isobare(c, _liscia_isobare(c))
    try:
        cape = c.v("cape", minimo=0)
    except Exception:
        cape = None
    try:
        prec = c.acc("precipitation")
    except Exception:
        prec = None
    a = analizza(G, c.v("temperature_850hPa"), c.v("relative_humidity_850hPa", 0, 100), u, v, mslp,
                 c.v("geopotential_height_500hPa"), c.vel(c.livello_getto()), cape=cape, prec=prec,
                 extent=AREE[c.area]["extent"])
    a["mslp"] = mslp
    return dict(campo=np.ones_like(mslp), speciale="sinottica", analisi=a, griglia=G)


P("sinottica", "Carta sinottica", "Quota", "fronti, masse d'aria, getto, isobare e centri di pressione (analisi automatica)",
  dict(livelli=[0, 1, 2], colori=["#000000", "#000000"], extend="neither"), {"europa"}, _sinottica)
P("z500_t500", "Geopotenziale e temperatura a 500 hPa", "Quota", "°C a 500 hPa · isoipse in decametri",
  stile_temp(-50, -10, 2, zero=-30), {"italia", "mediterraneo", "europa"},
  lambda c: dict(campo=c.v("temperature_500hPa"),
                 contorni=(c.liscia(c.v("geopotential_height_500hPa"), 1) / 10, None,
                           4 if c.area == "europa" else 2)))
P("t850", "Temperatura a 850 hPa e geopotenziale", "Quota", "°C a circa 1500 m · isoipse in decametri",
  stile_temp(-28, 30, 2), TUTTE,
  lambda c: dict(campo=c.v("temperature_850hPa"),
                 contorni=(c.liscia(c.v("geopotential_height_850hPa"), 1) / 10, None,
                           4 if c.area == "europa" else 2)))
P("umidita_700", "Umidità relativa a 700 hPa", "Quota", "% a circa 3000 m",
  dict(livelli=livelli(10, 100, 10), cmap=CMAP_UMIDO, extend="neither"), TUTTE,
  lambda c: c.v("relative_humidity_700hPa", 0, 100))
P("moti_verticali", "Moti verticali a 700 hPa", "Quota", "cm/s (positivo = aria che sale)",
  dict(livelli=[-60, -40, -25, -15, -8, -3, 3, 8, 15, 25, 40, 60], cmap=plt.get_cmap("RdBu"),
       extend="both", buco_centrale=True), TUTTE, lambda c: c.ascesa("700hPa"))
P("theta_e_850", "Theta-e a 850 hPa", "Quota", "°C (aria calda e umida = più energia)",
  dict(livelli=livelli(0, 80, 4), cmap=CMAP_TEMP, extend="both"), TUTTE,
  lambda c: C.theta_e(c.v("temperature_850hPa"), c.td_livello("850hPa"), 850.0))
P("acqua_precipitabile", "Acqua precipitabile", "Quota", "mm di vapore nella colonna d'aria",
  dict(livelli=[5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60],
       cmap=cm(["#fff7d6", "#c7e9b4", "#7fcdbb", "#41b6c4", "#1d91c0", "#225ea8", "#253494",
                "#5e2a84", "#9e1f86"], "pw"), extend="max"), TUTTE,
  lambda c: c.v("total_column_integrated_water_vapour", minimo=0))
P("temperatura_mare", "Temperatura del mare", "Quota", "°C in superficie",
  stile_temp(6, 30, 1, solo_mare=True),
  {"italia", "mediterraneo", "europa"}, lambda c: c.v("sea_surface_temperature"))
P("strato_limite", "Altezza dello strato rimescolato", "Quota", "metri",
  dict(livelli=[100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000],
       cmap=plt.get_cmap("YlGnBu"), extend="max"), LOC,
  lambda c: c.v("boundary_layer_height", minimo=0))

# --- Temporali e instabilità --------------------------------------------------
def _opz(c, nome, **kw):
    """Un campo che non tutti i modelli hanno: None se manca."""
    try:
        return c.v(nome, **kw)
    except Exception:  # noqa: BLE001
        return None


def _indice_temporali(c):
    k = None
    try:
        k = C.k_index(c.v("temperature_850hPa"), c.td_livello("850hPa"), c.v("temperature_700hPa"), c.td_livello("700hPa"),
                      c.v("temperature_500hPa"))
    except Exception:  # noqa: BLE001
        pass
    try:
        prec = c.acc("precipitation") / max(1.0, float(c.L.passo[c.area]))
    except Exception:  # noqa: BLE001
        prec = None
    li = None
    try:
        li = C.lifted_index(c.t2m(), c.td2m(), c.pressione_suolo(), c.v("temperature_500hPa"))
    except Exception:  # noqa: BLE001
        pass
    return C.indice_temporali(c.v("cape", minimo=0), _opz(c, "convective_inhibition"), li, k,
                              _opz(c, "relative_humidity_700hPa", minimo=0, massimo=100), prec, None,
                              _opz(c, "lightning_potential", minimo=0))


P("temporali", "Probabilità di temporali (indice temporali)", "Temporali",
  "% · indice MeteoNerola: instabilità (CAPE, Lifted Index, K-Index), blocco (CIN), umidità in quota, innesco, fulmini",
  dict(livelli=[5, 10, 20, 30, 40, 50, 60, 70, 80, 90], cmap=CMAP_INSTAB, extend="max", ombra=True), TUTTE, _indice_temporali)
P("cape", "CAPE (energia per i temporali, per esperti)", "Temporali", "J/kg",
  dict(livelli=[50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000], cmap=CMAP_INSTAB,
       extend="max", ombra=True), TUTTE, lambda c: c.v("cape", minimo=0))
P("cin", "CIN (inibizione convettiva)", "Temporali", "J/kg (più alto = temporali più 'bloccati')",
  dict(livelli=[5, 25, 50, 100, 150, 200, 300, 400, 500], cmap=plt.get_cmap("Blues"),
       extend="max", ombra=True), LOC, lambda c: np.abs(c.v("convective_inhibition")))
P("fulminazioni", "Potenziale di fulminazione", "Temporali", "J/kg (Lightning Potential Index)",
  dict(livelli=[0.5, 1, 2, 5, 10, 20, 35, 50, 75, 100], cmap=CMAP_INSTAB, extend="max", ombra=True),
  LOC, lambda c: c.v("lightning_potential", minimo=0))
P("k_index", "K-Index", "Temporali", "sopra 30: temporali probabili · sopra 35: diffusi",
  dict(livelli=[15, 20, 24, 28, 30, 32, 34, 36, 38, 40, 44], cmap=CMAP_INSTAB, extend="both"), TUTTE,
  lambda c: C.k_index(c.v("temperature_850hPa"), c.td_livello("850hPa"),
                      c.v("temperature_700hPa"), c.td_livello("700hPa"), c.v("temperature_500hPa")))
P("total_totals", "Total Totals", "Temporali", "sopra 48: temporali · sopra 55: forti",
  dict(livelli=[40, 44, 46, 48, 50, 52, 54, 56, 58, 60, 64], cmap=CMAP_INSTAB, extend="both"), TUTTE,
  lambda c: C.total_totals(c.v("temperature_850hPa"), c.td_livello("850hPa"), c.v("temperature_500hPa")))
P("showalter", "Showalter Index", "Temporali", "sotto 0: instabile · sotto -4: molto instabile",
  dict(livelli=[-9, -7, -5, -4, -3, -2, -1, 0, 1, 2, 4], cmap=CMAP_INSTAB, extend="both", inverso=True),
  TUTTE, lambda c: C.showalter(c.v("temperature_850hPa"), c.td_livello("850hPa"), c.v("temperature_500hPa")))
P("lifted_index", "Lifted Index (dal suolo)", "Temporali", "sotto 0: instabile · sotto -4: molto instabile",
  dict(livelli=[-9, -7, -5, -4, -3, -2, -1, 0, 1, 2, 4], cmap=CMAP_INSTAB, extend="both", inverso=True),
  {"lazio"}, lambda c: C.lifted_index(c.t2m(), c.td2m(), c.pressione_suolo(), c.v("temperature_500hPa")))
P("shear", "Wind shear 0-6 km", "Temporali", "m/s (sopra 15-20: temporali organizzati)",
  dict(livelli=[5, 10, 12.5, 15, 17.5, 20, 25, 30, 40], cmap=plt.get_cmap("YlGnBu"), extend="max"), TUTTE,
  lambda c: dict(campo=C.shear(*c.uv("10m"), *c.uv("500hPa")) / 3.6,
                 frecce=tuple(a - b for a, b in zip(c.uv("500hPa"), c.uv("10m")))))
P("sweat", "SWEAT Index", "Temporali", "sopra 300: temporali forti · sopra 400: possibili tornado",
  dict(livelli=[100, 150, 200, 250, 300, 350, 400, 500, 600], cmap=CMAP_INSTAB, extend="max"), TUTTE,
  lambda c: c.sweat())

# --- Altri indici ---------------------------------------------------------------
P("incendi", "Pericolo incendi (Fosberg)", "Altri indici", "0-100 (sopra 50: alto)",
  dict(livelli=[10, 20, 30, 40, 50, 60, 70, 80],
       cmap=cm(["#fff7bc", "#fec44f", "#fe9929", "#ec7014", "#cc4c02", "#8c2d04"], "fuoco"),
       extend="max"), LOC, lambda c: C.fosberg(c.t2m(), c.ur2m(), c.vel("10m")))


# --- Parametri aggiuntivi -------------------------------------------------------
P("humidex", "Humidex (afa)", "Temperatura", "°C percepiti col caldo umido (sopra 40: disagio forte)",
  dict(livelli=livelli(20, 48, 2), cmap=cm(["#ffffcc", "#ffeda0", "#fed976", "#feb24c", "#fd8d3c",
                                               "#fc4e2a", "#e31a1c", "#b10026", "#67001f"], "afa"),
       extend="both"), LOC, lambda c: C.humidex(c.t2m(), c.td2m()))
P("inversione", "Inversione termica", "Temperatura",
  "°C: temperatura a 1500 m meno quella al suolo (positiva = aria più calda in quota)",
  dict(livelli=[-14, -12, -10, -8, -6, -4, -2, 0, 2, 4, 6, 8, 10], cmap=plt.get_cmap("RdBu_r"),
       extend="both"), {"lazio"}, lambda c: c.v("temperature_850hPa") - c.t2m())
P("t925", "Temperatura a 925 hPa (~800 m)", "Temperatura", "°C",
  stile_temp(-24, 34, 2), LOC,
  lambda c: c.v("temperature_925hPa"))
P("tipo_precipitazione", "Pioggia, neve o mista", "Precipitazioni", "tipo di precipitazione nelle ore precedenti",
  dict(livelli=[0.5, 1.5, 2.5, 3.5], colori=["#2f80ed", "#f2a12e", "#d6249f"], extend="neither",
       ombra=True, etichette=["pioggia", "mista", "neve"]), LOC,
  lambda c: C.tipo_precipitazione(c.acc("precipitation"), C.bulbo_umido(c.t2m(), c.ur2m())))
P("vento_925", "Vento a 925 hPa (~800 m)", "Vento", "km/h",
  dict(livelli=[10, 20, 30, 40, 50, 60, 70, 80, 100, 120], cmap=CMAP_VENTO, extend="max"), LOC,
  lambda c: dict(campo=c.vel("925hPa"), frecce=c.uv("925hPa")))
P("vento_700", "Vento a 700 hPa (~3000 m)", "Vento", "km/h",
  dict(livelli=[10, 20, 30, 40, 50, 60, 80, 100, 120, 150], cmap=CMAP_VENTO, extend="max"), TUTTE,
  lambda c: dict(campo=c.vel("700hPa"), frecce=c.uv("700hPa")))
P("vento_500", "Vento a 500 hPa (~5500 m)", "Vento", "km/h",
  dict(livelli=[20, 40, 60, 80, 100, 120, 140, 160, 200, 240], cmap=CMAP_VENTO, extend="max"), TUTTE,
  lambda c: dict(campo=c.vel("500hPa"), frecce=c.uv("500hPa")))
P("base_nubi", "Base delle nubi cumuliformi", "Nuvole e visibilità", "metri sopra il suolo",
  dict(livelli=[100, 250, 500, 750, 1000, 1500, 2000, 2500, 3000], cmap=plt.get_cmap("GnBu_r"),
       extend="max"), LOC, lambda c: C.base_nubi(c.t2m(), c.td2m()))
S_CHE_TEMPO = dict(livelli=[x + 0.5 for x in range(10)],
                   colori=["#ffd75e", "#a9b4bf", "#6e7a86", "#e6dfcf", "#bdb197", "#9cc8f2", "#2f80ed", "#34508f",
                           "#b6ecff"], extend="neither", ombra=True,
                   etichette=["sereno", "nuvoloso", "uggioso", "foschia", "nebbia", "pioviggine", "pioggia",
                              "pioggia e nebbia", "neve"])
P("che_tempo", "Che tempo fa", "Nuvole e visibilità",
  "tempo dell'ora", S_CHE_TEMPO, LOC,
  lambda c: C.che_tempo(c.nuvole(), c.t2m(), c.td2m(), c.acc("precipitation") / (c.L.passo[c.area] or 1)))
P("nebbia", "Rischio nebbia", "Nuvole e visibilità", "",
  dict(livelli=[0.5, 1.5, 2.5, 3.5], colori=["#d9d9d9", "#a6a6a6", "#6e6e6e"], extend="neither",
       ombra=True, etichette=["basso", "moderato", "alto"]), LOC,
  lambda c: C.rischio_nebbia(c.t2m(), c.td2m(), c.vel("10m"),
                             c.v("cloud_cover_low", 0, 100) if c.ha("cloud_cover_low") else None))
P("umidita_850", "Umidità relativa a 850 hPa", "Pressione e quota", "% a circa 1500 m",
  dict(livelli=livelli(10, 100, 10), cmap=CMAP_UMIDO, extend="neither"), TUTTE,
  lambda c: c.v("relative_humidity_850hPa", 0, 100))
P("gradiente_850_500", "Gradiente termico 850-500 hPa", "Pressione e quota",
  "°C per km (sopra 7: atmosfera instabile)",
  dict(livelli=[4, 4.5, 5, 5.5, 6, 6.5, 7, 7.5, 8, 8.5, 9], cmap=CMAP_INSTAB, extend="both"), TUTTE,
  lambda c: C.gradiente_verticale(c.v("temperature_850hPa"), c.v("temperature_500hPa"),
                                  c.v("geopotential_height_850hPa"), c.v("geopotential_height_500hPa")))
P("cape_shear", "Temporali organizzati (CAPE × shear)", "Temporali",
  "sopra 1: possibili temporali organizzati · sopra 2: supercelle",
  dict(livelli=[0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4], cmap=CMAP_INSTAB, extend="max", ombra=True), TUTTE,
  lambda c: (c.v("cape", minimo=0) / 1000.0) * (C.shear(*c.uv("10m"), *c.uv("500hPa")) / 3.6 / 20.0))
P("instabilita_potenziale", "Instabilità potenziale", "Temporali",
  "°C: theta-e a 850 meno theta-e a 500 hPa (positivo = instabile se l'aria viene sollevata)",
  dict(livelli=[-12, -8, -4, -2, 0, 2, 4, 6, 8, 12, 16], cmap=CMAP_INSTAB, extend="both"), TUTTE,
  lambda c: C.theta_e(c.v("temperature_850hPa"), c.td_livello("850hPa"), 850.0)
            - C.theta_e(c.v("temperature_500hPa"), c.td_livello("500hPa"), 500.0))
P("temperatura_suolo", "Temperatura del terreno in superficie", "Suolo e agricoltura", "°C",
  stile_temp(-10, 40, 2), LOC,
  lambda c: c.primo("soil_temperature_0cm", "soil_temperature_0_to_7cm"))
P("umidita_suolo", "Umidità del terreno (primi cm)", "Suolo e agricoltura", "% di acqua nel terreno",
  dict(livelli=[5, 10, 15, 20, 25, 30, 35, 40, 45], cmap=cm(["#8c510a", "#d8b365", "#f6e8c3", "#c7eae5",
                                                              "#5ab4ac", "#01665e"], "suolo"), extend="both"),
  LOC, lambda c: c.primo("soil_moisture_0_to_1cm", "soil_moisture_0_to_7cm", minimo=0) * 100)
P("evapotraspirazione", "Evapotraspirazione (ET0)", "Suolo e agricoltura",
  "mm/ora d'acqua persa da un prato (riferimento per irrigare)",
  dict(livelli=[0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8],
       cmap=cm(["#f7fcb9", "#addd8e", "#41ab5d", "#006837", "#004529"], "et0"), extend="max"), LOC,
  lambda c: C.et0_oraria(c.t2m(), c.ur2m(), c.vel("10m"), c.v("shortwave_radiation"), c.quota_suolo()))

# --- Cumulate di pioggia e grandine -------------------------------------------------
P("pioggia_6h", "Pioggia in 6 ore", "Precipitazioni", "mm nelle 6 ore precedenti",
  S_PIOGGIA_TOT, TUTTE, lambda c: c.acc("precipitation", ore=6))
P("pioggia_12h", "Pioggia in 12 ore", "Precipitazioni", "mm nelle 12 ore precedenti",
  S_PIOGGIA_TOT, TUTTE, lambda c: c.acc("precipitation", ore=12))
P("pioggia_24h", "Pioggia in 24 ore", "Precipitazioni", "mm nelle 24 ore precedenti",
  S_PIOGGIA_TOT, TUTTE, lambda c: c.acc("precipitation", ore=24))


def _rapporto_mescolanza_max(c):
    """g/kg della particella più umida tra il suolo e 850 hPa."""
    r = C.rapporto_mescolanza(c.td_livello("850hPa"), 850.0) * 1000
    try:
        r = np.fmax(r, C.rapporto_mescolanza(c.td2m(), c.pressione_suolo()) * 1000)
    except Exception:
        pass
    return r


P("grandine", "Rischio grandine (SHIP)", "Temporali",
  "Significant Hail Parameter · sopra 0,5: grandine possibile · sopra 1: grandine grossa (oltre 5 cm)",
  dict(livelli=[0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4],
       colori=["#fff3b0", "#ffd166", "#ffa94d", "#ff7043", "#e53935", "#c2185b", "#8e24aa", "#4a148c"],
       extend="max", ombra=True), TUTTE,
  lambda c: C.ship(c.v("cape", minimo=0), _rapporto_mescolanza_max(c),
                   C.gradiente_verticale(c.v("temperature_700hPa"), c.v("temperature_500hPa"),
                                         c.v("geopotential_height_700hPa"), c.v("geopotential_height_500hPa")),
                   c.v("temperature_500hPa"), C.shear(*c.uv("10m"), *c.uv("500hPa")) / 3.6,
                   c.zero_termico()))

# --- Anomalie rispetto al clima 1991-2020 (rianalisi NCEP/NCAR) -----------------------
from . import clima as CL

S_ANOM_T = dict(livelli=livelli(-14, 14, 1), cmap=plt.get_cmap("RdBu_r"), extend="both")
P("anom_t850", "Anomalia di temperatura a 850 hPa", "Anomalie",
  "°C rispetto alla media 1991-2020 dello stesso giorno (rosso più caldo, blu più freddo)", S_ANOM_T, {"italia", "mediterraneo", "europa"},
  lambda c: dict(campo=c.v("temperature_850hPa") - CL.area("t850", c),
                 contorni=(c.liscia(c.v("geopotential_height_500hPa"), 1) / 10, None, 4)))
P("anom_t2m", "Anomalia di temperatura a 2 m (media del giorno)", "Anomalie",
  "°C della media del giorno (ore 6, 12, 18, 24 UTC) rispetto alla media 1991-2020, a scala regionale (circa 150 km) · rosso più caldo, blu più freddo",
  S_ANOM_T, {"italia", "mediterraneo", "europa"}, lambda c: _anom_t2m(c))
P("anom_z500", "Anomalia di geopotenziale a 500 hPa", "Anomalie",
  "decametri rispetto alla media 1991-2020 (rosso alta pressione in quota, blu saccature) · isoipse in dam",
  dict(livelli=livelli(-36, 36, 3), cmap=plt.get_cmap("RdBu_r"), extend="both"), {"italia", "mediterraneo", "europa"},
  lambda c: dict(campo=(c.v("geopotential_height_500hPa") - CL.area("z500", c)) / 10,
                 contorni=(c.liscia(c.v("geopotential_height_500hPa"), 1) / 10, None, 4)))
P("anom_pressione", "Anomalia di pressione al livello del mare", "Anomalie",
  "hPa rispetto alla media 1991-2020 · isobare in hPa",
  dict(livelli=livelli(-30, 30, 2), cmap=plt.get_cmap("PuOr_r"), extend="both"), {"italia", "mediterraneo", "europa"},
  lambda c: dict(campo=_isobare(c, 0) - CL.area("mslp", c),
                 contorni=(_isobare(c, _liscia_isobare(c)), None, _passo_isobare(c))))


def _anom_t2m(c):
    """Anomalia della temperatura media del giorno, confrontata alla scala della rianalisi.
    Le medie 1991-2020 della rianalisi NCEP/NCAR sono medie giornaliere su celle di circa 200 km, con le
    montagne spianate: per confrontare cose omogenee la temperatura del modello viene mediata nel giorno
    (4 orari sinottici) e nello spazio (filtro di circa 150 km), senza correzioni empiriche di quota."""
    from scipy.ndimage import gaussian_filter
    if c.t.hour != 0 or (c.t - c.L.corsa).total_seconds() < 18 * 3600 - 1:
        raise KeyError("una mappa al giorno, alle 24 UTC")
    media = np.mean([c.t2m()] + [c.prima(h).t2m() for h in (6, 12, 18)], axis=0)
    lat, lon = c.L.griglie[c.area]
    passo = abs(float(lat[1] - lat[0]))
    ok = np.isfinite(media)
    sig = 0.7 / passo
    num = gaussian_filter(np.where(ok, media, 0.0), sig, mode="nearest")
    den = gaussian_filter(ok.astype(float), sig, mode="nearest")
    liscia = np.where(den > 0.3, num / np.maximum(den, 1e-6), np.nan)
    from datetime import timedelta
    clima = CL.su_griglia("t2m", c.t - timedelta(hours=12), lat, lon)
    return np.where(ok, liscia - clima, np.nan)


def _pioggia_norma(c):
    giorni = (c.t - c.L.corsa).total_seconds() / 86400
    if giorni < 1 - 1e-6 or round(giorni * 24) % 24:
        raise KeyError("una mappa al giorno")          # saltata di proposito, non e' un errore
    norma = np.maximum(CL.area("pioggia", c) * giorni, 0.5)
    return np.clip(100 * c.acc_totale("precipitation") / norma, 0, 1000)


P("anom_pioggia", "Precipitazioni rispetto alla norma", "Anomalie",
  "% della pioggia normale 1991-2020 dall'inizio della previsione (100 = nella norma)",
  dict(livelli=[0, 10, 25, 50, 75, 90, 110, 150, 200, 300, 1001],
       colori=["#8c510a", "#bf812d", "#dfc27d", "#f6e8c3", "#fbf3e0", "#f5f5f5", "#c7eae5", "#80cdc1", "#35978f", "#01665e"],
       extend="neither"), {"italia", "mediterraneo", "europa"}, _pioggia_norma)

# --- Affidabilità: spread degli ensemble (ECMWF ENS con i 51 membri, GEFS con lo spread già calcolato) -------
# scala dello spread (15 dicembre 2026): sfumatura continua bianco -> azzurro -> verde -> giallo -> arancio -> rosso -> viola,
# con 4 sotto-gradini tra un valore e l'altro (niente "scalini" netti); sulla barra solo i valori principali.
_ANCORE_SPREAD = ["#ffffff", "#d7ecfb", "#8fcbe8", "#4fae86", "#b9d65b", "#f6e463", "#f9a43f", "#e8572e", "#b5163f", "#6b1b8f"]


def _st_spread(liv, sotto=4):
    from matplotlib.colors import LinearSegmentedColormap
    fini = []
    for a, b in zip(liv[:-1], liv[1:]):
        fini += list(np.linspace(a, b, sotto + 1)[:-1])
    fini.append(liv[-1])
    cm = LinearSegmentedColormap.from_list("spread", _ANCORE_SPREAD)
    n = len(fini) - 1
    colori = [cm(i / max(n - 1, 1)) for i in range(n)]
    return dict(livelli=[round(float(x), 3) for x in fini], colori=colori, extend="max", tacche=list(liv), alpha=0.9)


def _membri(c, var):
    """Campi del controllo e dei membri dell'ensemble (ECMWF ENS): ne servono almeno 10."""
    campi = []
    for nome in [var] + [f"{var}_member{i:02d}" for i in range(1, 51)]:
        if not c.ha(nome):
            continue
        x = c.v(nome)
        if var == "pressure_msl" and np.nanmedian(x) > 5000:     # il controllo arriva in hPa, i membri in Pa
            x = x / 100.0
        campi.append(x)
    if len(campi) < 10:
        raise KeyError(var + " (membri)")          # (KeyError: come un dato mancante, la mappa si salta)
    return np.stack(campi)


def _spread_ens(c, var, contorni=None):
    if c.ha(var + "_spread"):                        # GEFS: spread già pronto
        s = c.v(var + "_spread")
        media = c.v(var) if contorni else None
    else:                                            # ECMWF ENS: deviazione standard dei membri
        pila = _membri(c, var)
        s = np.nanstd(pila, axis=0)
        media = np.nanmean(pila, axis=0) if contorni else None
    return s, media


def _spread_p(c, var, scala=1.0, passo_iso=None, sposta=0.0, colore="#1a1a1a"):
    s, media = _spread_ens(c, var, contorni=passo_iso is not None)
    s = c.liscia(s * scala, 1.2)                     # niente "quadretti" della griglia larga dell'ensemble
    if var == "pressure_msl":                        # alcuni dati sono in Pa: lo spread in hPa non supera mai ~30
        if np.nanmedian(s) > 30:
            s = s / 100.0
        if media is not None and np.nanmedian(media) > 5000:
            media = media / 100.0
    if passo_iso is None:
        return s
    return dict(campo=s, contorni=(c.liscia(media * scala + sposta, 1.5), None, passo_iso),
                extra=dict(colore_contorni=colore, spessore_contorni=1.0, testo_contorni=8))


_LIV_T = [0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10]
_ENS = {"italia", "mediterraneo", "europa"}
P("spread_z500", "Spread geopotenziale 500 hPa", "Affidabilità",
  "dam di disaccordo tra i membri · isoipse: media", _st_spread([0.5, 1, 2, 3, 4, 6, 8, 10, 12, 15, 20]), _ENS,
  lambda c: _spread_p(c, "geopotential_height_500hPa", 0.1, 4 if c.area == "europa" else 2))
P("spread_pressione", "Spread pressione al suolo", "Affidabilità",
  "hPa di disaccordo tra i membri · isobare: media", _st_spread([0.5, 1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12]), _ENS,
  lambda c: _spread_p(c, "pressure_msl", 1.0, 4 if c.area == "europa" else 2))
P("spread_t850", "Spread temperatura 850 hPa", "Affidabilità",
  "°C di disaccordo tra i membri · isoterme: media", _st_spread(_LIV_T), _ENS,
  lambda c: _spread_p(c, "temperature_850hPa", 1.0, 4 if c.area == "europa" else 2,
                      -273.15 if np.nanmedian(c.v("temperature_850hPa")) > 150 else 0.0, "#17375e"))
P("spread_temperatura", "Spread temperatura a 2 m", "Affidabilità",
  "°C di disaccordo tra i membri", _st_spread(_LIV_T), _ENS, lambda c: _spread_p(c, "temperature_2m"))
P("spread_raffiche", "Spread raffiche di vento", "Affidabilità",
  "km/h di disaccordo tra i membri", _st_spread([3, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60]), _ENS,
  lambda c: _spread_p(c, "wind_gusts_10m"))
P("spread_pioggia_6h", "Spread pioggia in 6 ore", "Affidabilità",
  "mm di disaccordo tra i membri", _st_spread([1, 2, 3, 5, 8, 10, 15, 20, 30, 40, 60]), _ENS,
  lambda c: _spread_p(c, "precipitation"))

# --- Macrocategorie (ordine e raggruppamento sulla pagina) -------------------------
CATEGORIA_DI = {
    "Temperatura": ["temperatura", "tmax_giorno", "tmin_giorno", "delta_tmax", "delta_tmin", "delta_t24", "percepita", "humidex", "rugiada", "bulbo_umido", "umidita",
                    "inversione", "t925", "zero_termico", "quota_neve"],
    "Precipitazioni": ["pioggia", "tipo_precipitazione", "pioggia_isobare", "pioggia_6h", "pioggia_12h",
                       "pioggia_24h", "pioggia_totale", "rovesci",
                       "neve", "neve_totale", "neve_suolo"],
    "Vento": ["vento", "raffiche", "vento_925", "vento_850", "vento_700", "vento_500", "getto"],
    "Nuvole e visibilità": ["che_tempo", "nuvole_satellite", "nuvole", "nuvole_basse", "nuvole_medie", "nuvole_alte", "base_nubi",
                            "nebbia", "visibilita", "radiazione"],
    "Pressione e quota": ["pressione", "z500_t500", "t850", "umidita_850", "umidita_700",
                          "moti_verticali", "theta_e_850", "gradiente_850_500", "acqua_precipitabile",
                          "strato_limite", "temperatura_mare"],
    "Temporali": ["temporali", "grandine", "cape", "cin", "fulminazioni", "cape_shear", "instabilita_potenziale", "k_index",
                  "total_totals", "showalter", "lifted_index", "shear", "sweat"],
    "Anomalie": ["anom_t2m", "anom_t850", "anom_z500", "anom_pressione", "anom_pioggia"],
    "Suolo e agricoltura": ["gelate", "temperatura_suolo", "umidita_suolo", "evapotraspirazione", "incendi"],
    "Affidabilità": ["spread_z500", "spread_pressione", "spread_t850", "spread_temperatura", "spread_raffiche",
                     "spread_pioggia_6h"],
}
# parametri che hanno senso solo sulla terraferma: il mare li copre
for _p in PARAMETRI:
    if _p["id"] in ("temperatura_suolo", "umidita_suolo", "evapotraspirazione", "incendi", "inversione", "gelate"):
        _p["stile"] = dict(_p["stile"], solo_terra=True)

for _cat, _ids in CATEGORIA_DI.items():
    for _p in PARAMETRI:
        if _p["id"] in _ids:
            _p["categoria"] = _cat
CATEGORIE = list(CATEGORIA_DI)
_ordine = [i for ids in CATEGORIA_DI.values() for i in ids]
PARAMETRI.sort(key=lambda p: _ordine.index(p["id"]) if p["id"] in _ordine else 999)
