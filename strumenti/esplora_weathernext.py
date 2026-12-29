import sys, gcsfs, xarray as xr
fs = gcsfs.GCSFileSystem(token=sys.argv[1])
R = "weathernext3_statistics_spatial/weathernext_3_0_0_statistics/zarr/"
print("2026:", fs.ls(R + "2026_to_present"))
for z in [R + "2025/6hr_inits.zarr"] + [x for x in fs.ls(R + "2026_to_present") if x.endswith(".zarr")]:
    ds = xr.open_zarr(fs.get_mapper(z), consolidated=None)
    print("\n###", z, dict(ds.sizes))
    print("init", str(ds.init_time.values[0])[:13], "->", str(ds.init_time.values[-1])[:13])
    print("lead ore", [int(x)//3600 for x in ds.lead_time_secs.values][::6], "...")
    print("VAR", sorted(set(v.rsplit("_",1)[0] for v in ds.data_vars)))
    print("coord", list(ds.coords))
for b in ["weathernext2_spatial","weathernext_2_spatial","weathernext2","weathernext-2","weathernext_2_0_0_statistics","weathernext2_statistics","gdm_weathernext2"]:
    try: print(b, fs.ls(b)[:5])
    except Exception as e: print(b, type(e).__name__)
