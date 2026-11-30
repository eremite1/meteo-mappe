import fsspec, json, time, numpy as np, omfiles
f = fsspec.filesystem("s3", anon=True)
base = "openmeteo/data/copernicus_era5/"
for v in ["temperature_2m", "precipitation"]:
    nomi = sorted(x.split("/")[-1] for x in f.ls(base + v))
    anni = [n for n in nomi if n.startswith("year")]
    ch = sorted(int(n[6:-3]) for n in nomi if n.startswith("chunk"))
    print(v, "anni", anni[0], anni[-1], len(anni), "chunk", ch[0], ch[-1], len(ch))
print(f.ls(base + "static"))
for m in f.ls(base + "static"):
    if m.endswith(".json"):
        print(m, f.cat(m)[:800])
print(omfiles.__version__ if hasattr(omfiles, "__version__") else "")
print([x for x in dir(omfiles) if not x.startswith("_")])
for nome in ["year_2021.om", f"chunk_{ch[-1]}.om"]:
    p = base + "temperature_2m/" + nome
    t = time.time()
    try:
        rd = omfiles.OmFileReader.from_fsspec(f, p)
    except Exception as e:
        print("from_fsspec", e); fo = f.open(p, "rb"); rd = omfiles.OmFileReader(fo)
    print(nome, "shape", rd.shape, "chunks", getattr(rd, "chunks", None), "dtype", getattr(rd, "dtype", None))
    try:
        n = rd.number_of_children
        for i in range(n):
            c = rd.get_child_by_index(i); print("  child", c.name, getattr(c, "shape", None))
    except Exception as e:
        print("  figli:", e)
    # leggo un punto vicino a Nerola (42.16, 12.79) per 48 ore
    iy = int(round((42.16 + 90) / 0.25)); ix = int(round((12.79 + 180) / 0.25))
    try:
        a = rd[iy:iy + 1, ix:ix + 1, 0:48]
        print("  punto", np.round(np.asarray(a).ravel()[:48], 1), round(time.time() - t, 1), "s")
        t = time.time()
        b = rd[iy - 50:iy + 50, ix - 80:ix + 80, 0:24 * 30]
        print("  blocco Europa 1 mese", b.shape, round(time.time() - t, 1), "s", np.nanmean(b))
    except Exception as e:
        print("  lettura", e)
