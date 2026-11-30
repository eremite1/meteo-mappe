import fsspec, json
f = fsspec.filesystem("s3", anon=True)
top = [p for p in f.ls("openmeteo/data/") ]
print("DATA:", [p.split("/")[-1] for p in top])
for d in [p for p in top if "era5" in p or "reanalysis" in p or "ifs_analysis" in p]:
    sub = f.ls(d)
    print("\n==", d, len(sub)); print([s.split("/")[-1] for s in sub][:60])
    for v in [s for s in sub if s.endswith("temperature_2m") or s.endswith("precipitation") or s.endswith("temperature_2m_mean")][:2]:
        fl = f.ls(v, detail=True)
        print("  --", v, len(fl))
        for x in fl[:6] + fl[-6:]:
            print("    ", x["name"].split("/")[-1], round(x["size"]/1e6, 1), "MB")
    for m in [s for s in sub if s.endswith(".json")]:
        print(m, f.cat(m)[:600])
