"""Clima giornaliero 1991-2020 del geopotenziale a 500 hPa (rianalisi NCEP/NCAR, NOAA PSL), sulla griglia di verifica."""
import sys
import numpy as np
import xarray as xr
sys.path.insert(0, ".")
from motore.verifica_z500 import LAT, LON

ds = xr.open_dataset(sys.argv[1], decode_times=False)
z = ds["hgt"].sel(level=500)
lon = np.where(LON < 0, LON + 360, LON)
out = z.sel(lat=xr.DataArray(LAT, dims="y"), lon=xr.DataArray(lon, dims="x"), method="nearest").values
print("forma", out.shape, "media", float(np.nanmean(out)))
np.savez_compressed(sys.argv[2], z=out[:365].astype(np.float32))
