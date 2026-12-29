"""Prova di accesso a WeatherNext: elenca i dati e descrive l'ultima corsa."""
import sys, gcsfs, xarray as xr
fs = gcsfs.GCSFileSystem(token=sys.argv[1])
for b in ["weathernext3_statistics_spatial", "weathernext3_spatial", "weathernext_2_0_0", "weathernext2_statistics_spatial"]:
    try:
        cont = fs.ls(b)
        print(f"\n=== {b}: {len(cont)} voci"); [print("  ", c) for c in cont[:15]]
        if len(cont) > 15: print("   ...", cont[-5:])
    except Exception as e:
        print(f"\n=== {b}: ERRORE {type(e).__name__}: {str(e)[:200]}")
def scendi(p, liv=0):
    if liv > 4: return
    try: c = fs.ls(p)
    except Exception as e: print("  err", p, e); return
    print("  " * liv, p, len(c))
    z = [x for x in c if x.endswith((".zarr", ".zarr/")) or x.split("/")[-1] in (".zmetadata", "zarr.json")]
    if z:
        base = p if any(x.split("/")[-1] in (".zmetadata", "zarr.json") for x in c) else sorted(z)[-1]
        print("APRO", base)
        try:
            ds = xr.open_zarr(fs.get_mapper(base), consolidated=None)
            print(ds)
        except Exception as e: print("err apertura", e)
        return True
    sub = sorted(x for x in c if fs.isdir(x))
    for s in sub[-2:]:
        if scendi(s, liv + 1): return True
scendi("weathernext3_statistics_spatial")
