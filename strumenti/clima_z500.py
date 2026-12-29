"""Clima giornaliero 1990-2019 del geopotenziale a 500 hPa alle 00 UTC (ERA5, dal catalogo pubblico WeatherBench 2
di Google/ECMWF), sulla griglia di verifica. Uso: python strumenti/clima_z500.py USCITA.npz"""
import sys
import numpy as np
import xarray as xr
sys.path.insert(0, ".")
from motore.verifica_z500 import LAT, LON

URL = "gs://weatherbench2/datasets/era5-hourly-climatology/1990-2019_6h_240x121_equiangular_with_poles_conservative.zarr"
ds = xr.open_zarr(URL, storage_options={"token": "anon"})
z = ds["geopotential"].sel(level=500, hour=0)
lon = np.where(LON < 0, LON + 360, LON)
z = z.sel(latitude=xr.DataArray(LAT, dims="y"), longitude=xr.DataArray(lon, dims="x"), method="nearest")
z = z.transpose("dayofyear", "y", "x").values / 9.80665        # da m2/s2 a metri geopotenziali
print("forma", z.shape, "media", float(np.nanmean(z)))
np.savez_compressed(sys.argv[1], z=z[:365].astype(np.float32))
