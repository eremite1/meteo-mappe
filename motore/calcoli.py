"""
Calcoli meteorologici: grandezze derivate e indici di instabilità.

Tutte le funzioni lavorano su array numpy (una mappa intera alla volta).
Unità: temperature in °C, pressioni in hPa, umidità relativa in %, vento in km/h
(salvo dove indicato), quote in metri.
"""
import numpy as np

RD = 287.04        # costante dei gas per l'aria secca (J/kg/K)
CP = 1005.7        # calore specifico a pressione costante (J/kg/K)
LV = 2.501e6       # calore latente di vaporizzazione (J/kg)
EPS = 0.622
K0 = 273.15


# ---------------------------------------------------------------------------
# Umidità
# ---------------------------------------------------------------------------
def pressione_vapore_sat(t):
    """Pressione di vapore saturo (hPa) a temperatura t (°C), formula di Bolton."""
    return 6.112 * np.exp(17.67 * t / (t + 243.5))


def punto_rugiada(t, ur):
    """Punto di rugiada (°C) da temperatura (°C) e umidità relativa (%)."""
    ur = np.clip(ur, 1, 100)
    g = np.log(ur / 100.0) + 17.67 * t / (t + 243.5)
    return 243.5 * g / (17.67 - g)


def umidita_relativa(t, td):
    return np.clip(100.0 * pressione_vapore_sat(td) / pressione_vapore_sat(t), 0, 100)


def bulbo_umido(t, ur):
    """Temperatura di bulbo umido (°C), formula di Stull (2011), valida a ~1000 hPa."""
    ur = np.clip(ur, 5, 99)
    return (t * np.arctan(0.151977 * np.sqrt(ur + 8.313659))
            + np.arctan(t + ur) - np.arctan(ur - 1.676331)
            + 0.00391838 * ur ** 1.5 * np.arctan(0.023101 * ur) - 4.686035)


def rapporto_mescolanza(td, p):
    """Rapporto di mescolanza (kg/kg) da punto di rugiada (°C) e pressione (hPa)."""
    e = pressione_vapore_sat(td)
    return EPS * e / (p - e)


# ---------------------------------------------------------------------------
# Temperature potenziali e sollevamento di una particella
# ---------------------------------------------------------------------------
def theta_e(t, td, p):
    """Temperatura potenziale equivalente (°C) secondo Bolton (1980)."""
    tk = t + K0
    r = rapporto_mescolanza(td, p)
    tl = 1.0 / (1.0 / (td + K0 - 56.0) + np.log(tk / (td + K0)) / 800.0) + 56.0
    th = tk * (1000.0 / p) ** (0.2854 * (1 - 0.28 * r))
    return th * np.exp((3.376 / tl - 0.00254) * r * 1000 * (1 + 0.81 * r)) - K0


def _gradiente_umido(tk, p):
    """dT/dp (K/hPa) lungo l'adiabatica satura (pseudo-adiabatica)."""
    es = 6.112 * np.exp(17.67 * (tk - K0) / (tk - K0 + 243.5))
    rs = EPS * es / (p - es)
    num = (RD * tk + LV * rs) / p
    den = CP + (LV * LV * rs * EPS) / (RD * tk * tk)
    return num / den


def solleva(t, td, p_da, p_a=500.0, passi=40):
    """Temperatura (°C) che raggiunge una particella sollevata da p_da a p_a hPa:
    adiabatica secca fino al livello di condensazione, poi adiabatica satura."""
    tk = t + K0
    tdk = td + K0
    # temperatura e pressione al livello di condensazione (Bolton)
    t_lcl = 1.0 / (1.0 / (tdk - 56.0) + np.log(tk / tdk) / 800.0) + 56.0
    p_lcl = p_da * (t_lcl / tk) ** (CP / RD)
    p_lcl = np.minimum(p_lcl, p_da)
    # sopra p_a già al livello di condensazione: solo adiabatica secca
    secco = p_lcl <= p_a
    t_fin_secco = tk * (p_a / p_da) ** (RD / CP)
    # adiabatica satura da p_lcl a p_a, integrata a passi
    p = np.where(secco, p_a, p_lcl).astype(float)
    tt = np.where(secco, t_fin_secco, t_lcl).astype(float)
    dp = (p_a - p) / passi
    for _ in range(passi):
        k1 = _gradiente_umido(tt, p)
        k2 = _gradiente_umido(tt + 0.5 * dp * k1, p + 0.5 * dp)
        tt = tt + dp * k2
        p = p + dp
    return np.where(secco, t_fin_secco, tt) - K0


# ---------------------------------------------------------------------------
# Indici di instabilità
# ---------------------------------------------------------------------------
def k_index(t850, td850, t700, td700, t500):
    return (t850 - t500) + td850 - (t700 - td700)


def total_totals(t850, td850, t500):
    return t850 + td850 - 2.0 * t500


def showalter(t850, td850, t500):
    """Showalter: T500 dell'ambiente meno T500 di una particella sollevata da 850 hPa."""
    return t500 - solleva(t850, td850, 850.0, 500.0)


def lifted_index(t, td, p_suolo, t500):
    """Lifted Index da particella al suolo (pressione al suolo in hPa)."""
    return t500 - solleva(t, td, p_suolo, 500.0)


def sweat(td850, tt, v850_kt, v500_kt, dir850, dir500):
    """SWEAT index (Miller 1972). Velocità in nodi, direzioni in gradi (da cui spira)."""
    a = 12.0 * np.maximum(td850, 0)
    b = 20.0 * np.maximum(tt - 49.0, 0)
    c = 2.0 * v850_kt + v500_kt
    s = np.sin(np.radians(dir500 - dir850))
    d = 125.0 * (s + 0.2)
    cond = ((dir850 >= 130) & (dir850 <= 250) & (dir500 >= 210) & (dir500 <= 310)
            & ((dir500 - dir850) > 0) & (v850_kt >= 15) & (v500_kt >= 15))
    d = np.where(cond, np.maximum(d, 0), 0)
    return a + b + c + d


def shear(u_basso, v_basso, u_alto, v_alto):
    """Differenza vettoriale di vento (stesse unità dell'input)."""
    return np.hypot(u_alto - u_basso, v_alto - v_basso)


# ---------------------------------------------------------------------------
# Vento
# ---------------------------------------------------------------------------
def uv_da_vel_dir(vel, direzione):
    rad = np.radians(direzione)
    return -vel * np.sin(rad), -vel * np.cos(rad)


def vel_dir_da_uv(u, v):
    vel = np.hypot(u, v)
    direzione = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
    return vel, direzione


# ---------------------------------------------------------------------------
# Indici "pratici"
# ---------------------------------------------------------------------------
def temperatura_percepita(t, ur, vento_kmh):
    """Wind chill (freddo e vento) o Heat Index (caldo e umido), altrimenti la temperatura."""
    v = np.maximum(vento_kmh, 0)
    wc = 13.12 + 0.6215 * t - 11.37 * v ** 0.16 + 0.3965 * t * v ** 0.16
    tf = t * 9 / 5 + 32
    hi_f = (-42.379 + 2.04901523 * tf + 10.14333127 * ur - 0.22475541 * tf * ur
            - 6.83783e-3 * tf * tf - 5.481717e-2 * ur * ur + 1.22874e-3 * tf * tf * ur
            + 8.5282e-4 * tf * ur * ur - 1.99e-6 * tf * tf * ur * ur)
    hi = (hi_f - 32) * 5 / 9
    out = np.array(t, dtype=float, copy=True)
    freddo = (t <= 10) & (v > 4.8)
    caldo = (t >= 27) & (ur >= 40)
    out[freddo] = wc[freddo]
    out[caldo] = hi[caldo]
    return out


def rischio_gelate(t, ur, nuvole, vento_kmh):
    """Indice 0-4 di rischio gelo/brina.
    Parte dalla temperatura di bulbo umido (più bassa della temperatura quando l'aria è secca)
    e aumenta il rischio con cielo sereno e vento debole (forte raffreddamento notturno)."""
    tw = bulbo_umido(t, ur)
    base = np.select([tw <= -2, tw <= 0, tw <= 1.5, tw <= 3], [3.0, 2.0, 1.0, 0.5], 0.0)
    sereno = np.clip((60 - nuvole) / 60, 0, 1)
    calmo = np.clip((15 - vento_kmh) / 15, 0, 1)
    bonus = np.where(tw <= 4, sereno * calmo, 0)
    return np.clip(base + bonus, 0, 4)


def punto_brina(t, ur):
    """Punto di brina (°C): temperatura a cui l'aria diventa satura rispetto al ghiaccio (Magnus sul ghiaccio)."""
    e = np.clip(ur, 1, 100) / 100.0 * 6.112 * np.exp(17.62 * t / (243.12 + t))
    x = np.log(np.maximum(e, 1e-3) / 6.112)
    return 272.62 * x / (22.46 - x)


CLASSI_GELO = ["gelo secco (solo acqua)", "brina leggera", "brina diffusa", "gelata forte secca",
               "gelata forte con brina"]


def classe_gelo(t, ur, ts, vento_kmh, nuvole, umid_suolo=None):
    """Classe di gelo (stessa regola del WRF di meteonerola):
      0 nessun gelo
      1 gelo secco: la superficie va sotto zero ma l'aria e' troppo secca per depositare la brina -> niente strato
        bianco, ghiaccia solo dove c'e' gia' acqua (pozzanghere, rugiada, strade bagnate)
      2 brina leggera            3 brina diffusa (strato bianco)
      4 gelata forte secca       5 gelata forte con brina   (forte = aria a 2 m a -3 °C o meno)
    t, ts in °C (aria a 2 m e superficie), ur in %, nuvole in %, umid_suolo in m3/m3 (primi cm)."""
    tf = punto_brina(t, ur)
    gelo = (ts <= 0) | (t <= 0.5)
    margine = tf - ts
    calmo = vento_kmh <= 12
    secco_suolo = (umid_suolo < 0.10) if umid_suolo is not None else np.zeros(np.shape(t), dtype=bool)
    brina_d = gelo & calmo & (margine >= 1.0) & (nuvole < 70) & ~secco_suolo
    brina_l = gelo & calmo & (margine >= -1.0) & ~brina_d & ~(secco_suolo & (margine < 0.5))
    forte = t <= -3
    return np.select([forte & (brina_d | brina_l), forte, brina_d, brina_l, gelo], [5, 4, 3, 2, 1], 0).astype("float64")


def fosberg(t, ur, vento_kmh):
    """Fosberg Fire Weather Index (0-100): pericolo meteorologico di incendi
    (senza memoria dei giorni precedenti)."""
    tf = t * 9 / 5 + 32
    h = np.clip(ur, 0, 100)
    m = np.where(h < 10, 0.03229 + 0.281073 * h - 0.000578 * h * tf,
         np.where(h <= 50, 2.22749 + 0.160107 * h - 0.01478 * tf,
                  21.0606 + 0.005565 * h * h - 0.00035 * h * tf - 0.483199 * h))
    eta = 1 - 2 * (m / 30) + 1.5 * (m / 30) ** 2 - 0.5 * (m / 30) ** 3
    u_mph = vento_kmh / 1.609
    return np.clip(eta * np.sqrt(1 + u_mph ** 2) / 0.3002, 0, 100)


# ---------------------------------------------------------------------------
# Zero termico dai livelli di pressione (quando il modello non lo fornisce)
# ---------------------------------------------------------------------------
def zero_termico_da_livelli(temps, quote, t2m=None, z_suolo=None):
    """temps, quote: liste di mappe dal basso verso l'alto (°C, m).
    Restituisce la quota (m) a cui la temperatura scende sotto 0 °C la prima volta."""
    out = np.full(temps[0].shape, np.nan)
    if t2m is not None and z_suolo is not None:
        temps = [t2m] + list(temps)
        quote = [z_suolo] + list(quote)
    for k in range(len(temps) - 1):
        ta, tb, za, zb = temps[k], temps[k + 1], quote[k], quote[k + 1]
        attraversa = np.isnan(out) & (ta > 0) & (tb <= 0)
        f = ta / np.where(ta - tb == 0, np.nan, ta - tb)
        out = np.where(attraversa, za + f * (zb - za), out)
    # già sotto zero al livello più basso: zero termico "al suolo"
    gelo = np.isnan(out) & (temps[0] <= 0)
    out = np.where(gelo, quote[0], out)
    return np.maximum(out, 0)


def quota_neve_da_livelli(temps, urs, quote, soglia=1.0):
    """Quota neve (m) dai livelli di pressione, per i modelli che non la forniscono (22/12/2026).
    Metodo del bulbo umido: un fiocco che scende resta neve finche' l'aria ha bulbo umido sotto circa +1 °C
    (sotto 0 non fonde, tra 0 e +1 fonde troppo poco per diventare pioggia). La quota neve e' quindi la quota
    a cui il bulbo umido, scendendo dall'alto, supera +1 °C. Livelli dal basso verso l'alto: temps (°C), urs (%), quote (m)."""
    tw = [bulbo_umido(t, u) for t, u in zip(temps, urs)]
    out = np.full(np.shape(temps[0]), np.nan)
    # si parte dall'alto e si scende: primo strato in cui il bulbo umido passa sopra la soglia
    for k in range(len(tw) - 1, 0, -1):
        ta, tb, za, zb = tw[k], tw[k - 1], quote[k], quote[k - 1]   # a = sopra, b = sotto
        attraversa = np.isnan(out) & (ta <= soglia) & (tb > soglia)
        f = (soglia - ta) / np.where(tb - ta == 0, np.nan, tb - ta)
        out = np.where(attraversa, za + f * (zb - za), out)
    # tutta la colonna sotto la soglia: neve fino al livello piu' basso
    out = np.where(np.isnan(out) & (tw[0] <= soglia), quote[0], out)
    return np.maximum(out, 0)


# ---------------------------------------------------------------------------
# Parametri aggiuntivi
# ---------------------------------------------------------------------------
def humidex(t, td):
    """Humidex (indice di afa, canadese)."""
    e = 6.11 * np.exp(5417.7530 * (1 / 273.16 - 1 / (td + K0)))
    return t + 0.5555 * (e - 10.0)


def tipo_precipitazione(pioggia_mm, tw):
    """1 = pioggia, 2 = mista (pioggia e neve), 3 = neve; NaN dove non precipita.
    Si basa sulla temperatura di bulbo umido vicino al suolo."""
    tipo = np.where(tw <= 0.5, 3.0, np.where(tw <= 1.5, 2.0, 1.0))
    # 0 = non precipita (lasciato trasparente); NaN solo fuori dal territorio del modello
    return np.where(pioggia_mm >= 0.2, tipo, np.where(np.isfinite(pioggia_mm), 0.0, np.nan))


def base_nubi(t, td):
    """Quota approssimata della base delle nubi cumuliformi sopra il suolo (m): 125 m per grado di scarto."""
    return np.clip(125.0 * (t - td), 0, None)


def rischio_nebbia(t, td, vento_kmh, nuvole_basse=None):
    """0 nessuno · 1 basso · 2 moderato · 3 alto. Aria quasi satura e vento debole."""
    scarto = np.clip((2.5 - (t - td)) / 2.5, 0, 1)
    calma = np.clip((15 - vento_kmh) / 12, 0, 1)
    r = 3.0 * scarto * calma
    if nuvole_basse is not None:
        r = np.where(nuvole_basse > 80, np.maximum(r, 1.5 * scarto * 2), r)
    return np.clip(np.round(r), 0, 3)


def et0_oraria(t, ur, vento10_kmh, rad_wm2, quota_m=0.0):
    """Evapotraspirazione di riferimento FAO-56 su base oraria (mm/ora): quanta acqua
    perde un prato ben irrigato. Utile per orto e irrigazione."""
    u2 = np.maximum(vento10_kmh / 3.6 * 0.748, 0.1)
    p = 101.3 * ((293 - 0.0065 * quota_m) / 293) ** 5.26
    gam = 0.000665 * p
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    ea = es * np.clip(ur, 0, 100) / 100
    delta = 4098 * es / (t + 237.3) ** 2
    rs = np.clip(rad_wm2, 0, None) * 0.0036
    rn = 0.77 * rs - 0.07
    g = np.where(rs > 0.01, 0.1 * rn, 0.5 * rn)
    et = (0.408 * delta * (rn - g) + gam * (37 / (t + 273)) * u2 * (es - ea)) / (delta + gam * (1 + 0.34 * u2))
    return np.clip(et, 0, None)


def gradiente_verticale(t_basso, t_alto, z_basso, z_alto):
    """Diminuzione di temperatura con la quota (°C per km) tra due livelli."""
    dz = np.where(np.abs(z_alto - z_basso) < 1, np.nan, (z_alto - z_basso) / 1000.0)
    return (t_basso - t_alto) / dz


def ship(cape, mr_gkg, gradiente_700_500, t500, shear_ms, zero_termico_m):
    """Significant Hail Parameter (SHIP) del Storm Prediction Center (NOAA).
    cape: J/kg · mr_gkg: rapporto di mescolanza della particella più umida (g/kg)
    gradiente_700_500: °C/km · t500: °C · shear_ms: shear 0-6 km (m/s) · zero_termico_m: m.
    Sopra 0,5 grandine possibile; sopra 1 grandine grossa (oltre 5 cm) favorita."""
    cape = np.clip(np.nan_to_num(cape), 0, None)
    mr = np.clip(mr_gkg, 11.0, 13.6)
    lr = np.clip(gradiente_700_500, 0, None)
    t5 = np.minimum(t500, -5.5)
    sh = np.clip(shear_ms, 7.0, 27.0)
    s = cape * mr * lr * (-t5) * sh / 42.0e6
    s = s * np.where(cape < 1300, cape / 1300.0, 1.0)
    s = s * np.where(lr < 5.8, lr / 5.8, 1.0)
    s = s * np.where(zero_termico_m < 2400, np.clip(zero_termico_m, 0, None) / 2400.0, 1.0)
    return np.clip(s, 0, None)


def _rampa(x, a, b):
    return np.clip((np.asarray(x, dtype="float64") - a) / (b - a), 0.0, 1.0)


def indice_temporali(cape, cin=None, li=None, k=None, rh700=None, prec=None, w700=None, lpi=None):
    """Probabilita' di temporali (0-100 %): «Indice temporali MeteoNerola», tipo thunderstorm index.

    Combina gli ingredienti di un temporale invece del solo CAPE:
      instabilita'  : il massimo tra CAPE (0 a 50, pieno a 800 J/kg), Lifted Index (0 a +1, pieno a -4) e K-Index
                      (0 a 25, pieno a 35, pesato 0,8);
      blocco (CIN)  : un'inibizione forte toglie fino al 75 % (da 25 a 200 J/kg);
      umidita' in quota: aria secca a 700 hPa (sotto il 30 %) spegne i temporali, sopra il 70 % pieno effetto
                      (fattore da 0,3 a 1);
      innesco       : il massimo tra pioggia prevista (da 0,1 a 2 mm/h), moto verso l'alto a 700 hPa (da 0,05 a 0,5 m/s,
                      solo WRF) e un minimo di 0,25 (anche senza innesco visibile un temporale puo' nascere);
      fulmini       : se il modello calcola il Lightning Potential Index, la probabilita' e' almeno quella che dice lui.
    Tutti gli argomenti tranne il CAPE possono mancare (None)."""
    cape = np.nan_to_num(np.asarray(cape, dtype="float64"), nan=0.0)
    inst = _rampa(cape, 50.0, 800.0)
    if li is not None:
        inst = np.maximum(inst, _rampa(-np.nan_to_num(li, nan=5.0), -1.0, 4.0))
    if k is not None:
        inst = np.maximum(inst, 0.8 * _rampa(np.nan_to_num(k, nan=0.0), 25.0, 35.0))
    blocco = 1.0 if cin is None else 1.0 - 0.75 * _rampa(np.abs(np.nan_to_num(cin, nan=0.0)), 25.0, 200.0)
    umido = 1.0 if rh700 is None else 0.3 + 0.7 * _rampa(np.nan_to_num(rh700, nan=50.0), 30.0, 70.0)
    innesco = np.full(cape.shape, 0.25)
    if prec is not None:
        innesco = np.maximum(innesco, _rampa(np.nan_to_num(prec, nan=0.0), 0.1, 2.0))
    if w700 is not None:
        innesco = np.maximum(innesco, _rampa(np.nan_to_num(w700, nan=0.0), 0.05, 0.5))
    p = 100.0 * inst * blocco * umido * innesco
    if lpi is not None:
        p = np.maximum(p, 100.0 * _rampa(np.nan_to_num(lpi, nan=0.0), 0.5, 5.0))
    return np.clip(p, 0, 100)


def che_tempo(nub, t, td, p_ora):
    """«Che tempo fa» cella per cella. Quando ci sono piu' fenomeni insieme vince il piu' importante:
    neve > pioggia (con nebbia, se c'e' anche la nebbia) > pioviggine > nebbia > foschia > uggioso > nuvoloso > sereno.
    Classi: 1 sereno o poco nuvoloso · 2 nuvoloso · 3 uggioso (coperto e molto umido) · 4 foschia · 5 nebbia ·
    6 pioviggine · 7 pioggia · 8 pioggia e nebbia · 9 neve.
    Per la pagella unica si raggruppano (GRUPPO_FINE): stessa formula di motore/unica.py, classe_comune."""
    t, td, p = np.asarray(t, float), np.asarray(td, float), np.clip(np.asarray(p_ora, float), 0, None)
    nub = np.asarray(nub, float)
    es = lambda x: np.exp(17.625 * x / (243.04 + x))  # noqa: E731
    rh = 100 * es(td) / es(t)
    vis = 1609.0 * 6000.0 * np.clip((t - td) * 1.8, 0, None) / np.maximum(rh, 1) ** 1.75
    vis = np.where(rh >= 99.5, 400.0, vis)
    out = np.where(nub < 45, 1.0, np.where((rh >= 85) & (nub >= 80), 3.0, 2.0))
    nebbioso = (vis < 5000) & (nub >= 30)
    out = np.where(nebbioso, np.where(vis < 1000, 5.0, 4.0), out)
    out = np.where((p >= 0.05) & (rh >= 90) & (nub >= 60), 6.0, out)
    out = np.where(p >= 0.3, np.where(vis < 1000, 8.0, 7.0), out)
    out = np.where((p >= 0.1) & (t <= 0.5), 9.0, out)
    return np.where(np.isfinite(t) & np.isfinite(nub), out, np.nan)


# classe fine della mappa -> gruppo della pagella (0 sereno, 1 nuvoloso, 2 nebbia/foschia, 3 pioggia, 4 neve)
GRUPPO_FINE = {1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4}
