"""
WeatherNext 3 (Google DeepMind): statistiche dell'ensemble (64 membri) su Google Cloud Storage.

Archivio gratuito (accesso su richiesta, account di servizio nel segreto WEATHERNEXT_KEY):
  gs://weathernext3_statistics_spatial/weathernext_3_0_0_statistics/zarr/2026_to_present/<YYYYMMDD>_<HH>hr_01_preds/
Corse 00/06/12/18 fino a 360 ore, un dato ogni ora, griglia 0,1° (lat -90..90, lon 0..359,9).
Si usa la MEDIA dell'ensemble; i nomi vengono tradotti in quelli di Open-Meteo usati dal resto del programma.
Licenza: dati in tempo reale con le condizioni sperimentali GDM (servizi derivati con attribuzione),
dati più vecchi di un'ora CC BY 4.0.
"""
import os
import threading
from datetime import datetime, timedelta, timezone
import numpy as np

RADICE = "weathernext3_statistics_spatial/weathernext_3_0_0_statistics/zarr/2026_to_present"
ORE_MAX = 360

# nome Open-Meteo -> (variabile WN3, funzione di conversione)
K = lambda a: a - 273.15
TRADUZIONE = {
    "temperature_2m": ("temperature_2m_mean", K),
    "dew_point_2m": ("dewpoint_temperature_2m_mean", K),
    "pressure_msl": ("mean_sea_level_pressure_mean", lambda a: a / 100.0),
    "precipitation": ("total_precipitation_1hr_mean", lambda a: np.maximum(a, 0) * 1000.0),
    "precipitation_p90": ("total_precipitation_1hr_p90", lambda a: np.maximum(a, 0) * 1000.0),
    "cloud_cover": ("total_cloud_cover_mean", lambda a: np.clip(a, 0, 1) * 100.0),
    "cloud_cover_low": ("low_cloud_cover_mean", lambda a: np.clip(a, 0, 1) * 100.0),
    "cloud_cover_mid": ("medium_cloud_cover_mean", lambda a: np.clip(a, 0, 1) * 100.0),
    "cloud_cover_high": ("high_cloud_cover_mean", lambda a: np.clip(a, 0, 1) * 100.0),
    "wind_speed_10m": ("wind_speed_10m_mean", None),
    "wind_u_component_10m": ("u_component_of_wind_10m_mean", None),
    "wind_v_component_10m": ("v_component_of_wind_10m_mean", None),
    "wind_speed_100m": ("wind_speed_100m_mean", None),
    "wind_u_component_100m": ("u_component_of_wind_100m_mean", None),
    "wind_v_component_100m": ("v_component_of_wind_100m_mean", None),
    "shortwave_radiation": ("surface_solar_radiation_downwards_1hr_mean", lambda a: np.maximum(a, 0) / 3600.0),
    "sea_surface_temperature": ("sea_surface_temperature_mean", K),
}

_fs = None
_ds = {}
_lucchetto = threading.Lock()


def _filesystem():
    global _fs
    if _fs is None:
        import gcsfs
        chiave = os.environ.get("WEATHERNEXT_KEY_FILE", "/tmp/weathernext.json")
        _fs = gcsfs.GCSFileSystem(token=chiave)
    return _fs


def _cartella(corsa):
    """corsa ISO 'YYYY-MM-DDTHH...' -> nome della cartella dell'archivio."""
    return f"{corsa[:4]}{corsa[5:7]}{corsa[8:10]}_{corsa[11:13]}hr_01_preds"


def _info(corsa_dt):
    rt = corsa_dt.strftime("%Y-%m-%dT%H:00:00Z")
    return {
        "reference_time": rt,
        "valid_times": [(corsa_dt + timedelta(hours=h)).strftime("%Y-%m-%dT%H:%MZ") for h in range(1, ORE_MAX + 1)],
        "completed": True,
        "bbox": [-90.0, -180.0, 90.0, 179.9],
        "nativa": False, "ridotta": False, "ordine": 0,
        "crs_wkt": "WeatherNext 3 0.1deg",
    }


def completa(corsa):
    try:
        return _filesystem().exists(f"{RADICE}/{_cartella(corsa)}/success")
    except Exception:
        return False


def ultimo(dataset=None):
    """Ultima corsa principale (00/06/12/18) completa, nello stesso formato di fonti.ultimo()."""
    try:
        fs = _filesystem()
        ora = datetime.now(timezone.utc)
        for k in range(0, 8 * 4):
            c = (ora - timedelta(hours=6 * k)).replace(minute=0, second=0, microsecond=0)
            c = c.replace(hour=c.hour - c.hour % 6)
            if fs.exists(f"{RADICE}/{_cartella(c.isoformat())}/success"):
                return _info(c)
    except Exception as e:
        print("WeatherNext: archivio non raggiungibile:", e, flush=True)
    return None


def info_corsa(dataset, corsa, base=None):
    if corsa[11:13] not in ("00", "06", "12", "18") or corsa[14:16] != "00":
        return None
    if base and base["reference_time"][:16] == corsa[:16]:
        return base
    if not completa(corsa):
        return None
    return _info(datetime.fromisoformat(corsa[:16]).replace(tzinfo=timezone.utc))


def _apri(corsa):
    with _lucchetto:
        if corsa not in _ds:
            import xarray as xr
            fs = _filesystem()
            _ds[corsa] = xr.open_zarr(fs.get_mapper(f"{RADICE}/{_cartella(corsa)}/predictions.zarr"),
                                      consolidated=None)
        return _ds[corsa]


class FileWN3:
    """Stessa interfaccia di fonti.FileOM per un istante di una corsa WeatherNext 3."""

    def __init__(self, dataset, info, valido, tentativi=4, cartella=None):
        self.info = info
        corsa = info["reference_time"]
        t0 = datetime.fromisoformat(corsa[:16]).replace(tzinfo=timezone.utc)
        t = datetime.fromisoformat(valido.replace("Z", "")[:16]).replace(tzinfo=timezone.utc)
        h = int(round((t - t0).total_seconds() / 3600))
        if not 1 <= h <= ORE_MAX:
            raise IOError(f"WeatherNext: scadenza {h} h non disponibile")
        self.ds = _apri(corsa)
        self.i = h - 1
        self.nomi = {n for n, (v, _) in TRADUZIONE.items() if v in self.ds.data_vars}
        self._campi = {}
        lat = self.ds["lat_0p1"].values.astype(np.float64)
        lon = self.ds["lon_0p1"].values.astype(np.float64)
        lon = np.where(lon >= 180, lon - 360, lon)
        self._ordine = np.argsort(lon)
        self.lat, self.lon = lat, lon[self._ordine]

    def ha(self, nome):
        return nome in self.nomi

    def _campo(self, nome):
        if nome not in self._campi:
            v, conv = TRADUZIONE[nome]
            a = None
            for k in range(4):
                try:
                    a = np.asarray(self.ds[v].isel(lead_time=self.i).values, dtype=np.float32)
                    break
                except Exception:
                    if k == 3:
                        raise
                    import time
                    time.sleep(3 * (k + 1))
            a = a[:, self._ordine]
            self._campi[nome] = conv(a) if conv else a
        return self._campi[nome]

    def leggi(self, nome, riquadro):
        lo0, lo1, la0, la1 = riquadro
        iy = np.where((self.lat >= la0) & (self.lat <= la1))[0]
        ix = np.where((self.lon >= lo0) & (self.lon <= lo1))[0]
        if iy.size == 0 or ix.size == 0:
            raise KeyError("riquadro fuori dal dominio del modello")
        a = self._campo(nome)[iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1]
        return self.lat[iy], self.lon[ix], a

    def chiudi(self):
        self._campi.clear()
