"""Esplora i file di MeteoHub (MOLOCH-AIM e ICON-2I-RUC): nomi, formato, griglia, scadenze."""
import re, sys, subprocess, requests
B = "https://meteohub.agenziaitaliameteo.it/nwp/"
def ls(u):
    t = requests.get(u, timeout=60).text
    return [x for x in re.findall(r'href="([^"?]+)"', t) if not x.startswith("..") and x != "../"]
for mod in ["MOLOCH_AIM", "ICON_2I_RUC", "ICON-2I_SURFACE_PRESSURE_LEVELS"]:
    corse = sorted(x for x in ls(B + mod + "/") if x[0].isdigit())
    print("\n=====", mod, "corse:", corse[-8:])
    c = corse[-1]
    for v in ["T_2M/", "TOT_PREC/", "T/", "GH/", "U_10M/", "CLCT/", "PMSL/"]:
        try:
            f = ls(B + mod + "/" + c + v)
            print(v, len(f), f[:3], "...", f[-2:])
        except Exception as e:
            print(v, "err", e)
    try:
        print("variabili:", ls(B + mod + "/" + c))
        f = ls(B + mod + "/" + c + "T_2M/")
        u = B + mod + "/" + c + "T_2M/" + f[min(5, len(f)-1)]
        open("/tmp/x.grib", "wb").write(requests.get(u, timeout=120).content)
        print("scaricato", u)
        print(subprocess.run(["grib_ls", "-p", "shortName,typeOfLevel,level,stepRange,gridType,Ni,Nj,dataDate,dataTime", "/tmp/x.grib"], capture_output=True, text=True).stdout[:1500])
        print(subprocess.run(["grib_dump", "-O", "/tmp/x.grib"], capture_output=True, text=True).stdout[:200])
        print(subprocess.run("grib_get -p gridType,latitudeOfFirstGridPointInDegrees,longitudeOfFirstGridPointInDegrees,latitudeOfLastGridPointInDegrees,longitudeOfLastGridPointInDegrees,iDirectionIncrementInDegrees,jDirectionIncrementInDegrees,latitudeOfSouthernPoleInDegrees,longitudeOfSouthernPoleInDegrees,numberOfDataPoints /tmp/x.grib | head -2", shell=True, capture_output=True, text=True).stdout)
    except Exception as e:
        print("err", e)
for idx in ["ICON_2I_RUC/ICON_2I_RUC_shortname_parameter_index.txt"]:
    print(requests.get(B + idx, timeout=60).text[:2500])
