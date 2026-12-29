"""Prova di accesso a WeatherNext: elenca i dati e descrive le corse."""
import sys, gcsfs, xarray as xr
fs = gcsfs.GCSFileSystem(token=sys.argv[1])
R = "weathernext3_statistics_spatial/weathernext_3_0_0_statistics"
for p in [R, R + "/zarr"] + [R + "/zarr/" + a for a in ("2025", "2026")]:
    try: print(p, "->", [x.split("/")[-1] for x in fs.ls(p)])
    except Exception as e: print(p, "err", e)
for p in sorted(x for x in fs.ls(R + "/zarr") if fs.isdir(x)):
    for z in fs.ls(p):
        if not z.endswith(".zarr"): continue
        try:
            ds = xr.open_zarr(fs.get_mapper(z), consolidated=None)
            print("\n###", z, "init:", str(ds.init_time.values[0])[:13], "->", str(ds.init_time.values[-1])[:13], "n", ds.sizes["init_time"])
        except Exception as e: print("err", z, e)
print("\nlead (ore):", [int(x) // 3600 for x in ds.lead_time_secs.values])
nomi = sorted(set(v.rsplit("_", 1)[0] for v in ds.data_vars))
print("\nVARIABILI:", nomi)
print("\nSUFFISSI:", sorted(set(v.rsplit("_", 1)[1] for v in ds.data_vars)))
for v in ds.data_vars:
    if ds[v].dims != ds[list(ds.data_vars)[0]].dims: print("dims diverse:", v, ds[v].dims)
v = list(ds.data_vars)[0]; print("\nattrs", v, dict(ds[v].attrs)); print("chunks", ds[v].encoding.get("chunks"))
