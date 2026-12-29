import sys, time, gcsfs, xarray as xr, numpy as np
fs = gcsfs.GCSFileSystem(token=sys.argv[1])
R = "weathernext3_statistics_spatial/weathernext_3_0_0_statistics/zarr/2026_to_present"
tutte = sorted(x.split("/")[-1] for x in fs.ls(R))
print("n cartelle", len(tutte), "ultime:", tutte[-30:])
sei = [c for c in tutte if c[9:11] in ("00","06","12","18")]
for c in sei[-3:]:
    print("\n", c, fs.ls(R + "/" + c)[:10])
c = sei[-2]; p = R + "/" + c
cont = fs.ls(p); print("contenuto", cont)
z = p if any(x.endswith((".zmetadata","zarr.json")) for x in cont) else [x for x in cont if fs.isdir(x)][0]
t = time.time(); ds = xr.open_zarr(fs.get_mapper(z), consolidated=None); print("aperto", z, time.time()-t)
print(dict(ds.sizes)); print("init", ds.init_time.values)
print("lead", int(ds.lead_time_secs.values[0])//3600, int(ds.lead_time_secs.values[-1])//3600, ds.sizes["lead_time"])
print("lat", float(ds.lat_0p1[0]), float(ds.lat_0p1[-1]), "lon", float(ds.lon_0p1[0]), float(ds.lon_0p1[-1]))
for v in ["temperature_2m_mean","total_precipitation_1hr_mean","total_cloud_cover_mean","mean_sea_level_pressure_mean","surface_solar_radiation_downwards_1hr_mean","wind_speed_10m_mean","total_precipitation_1hr_p90"]:
    a = ds[v]; print(v, a.attrs.get("units"), a.attrs.get("step_type"), a.encoding.get("chunks"))
t = time.time()
sub = ds["temperature_2m_mean"].isel(init_time=0, lead_time=11).sel(lat_0p1=slice(41, 43) if ds.lat_0p1[0] < ds.lat_0p1[-1] else slice(43, 41), lon_0p1=slice(11.5, 14)).load()
print("lettura Lazio", time.time()-t, sub.shape, float(sub.mean()))
# completezza: le ultime corse a 6 ore hanno tutte 360 ore?
for c in sei[-4:]:
    try:
        cc = fs.ls(R + "/" + c); zz = R + "/" + c if any(x.endswith((".zmetadata","zarr.json")) for x in cc) else [x for x in cc if fs.isdir(x)][0]
        d = xr.open_zarr(fs.get_mapper(zz), consolidated=None); print(c, d.sizes["lead_time"], fs.info(zz + "/.zmetadata").get("updated") if fs.exists(zz + "/.zmetadata") else "")
    except Exception as e: print(c, "err", e)
