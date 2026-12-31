import re, subprocess, requests
B = "https://meteohub.agenziaitaliameteo.it/nwp/"
def ls(u):
    t = requests.get(u, timeout=60).text
    return [x for x in re.findall(r'href="([^"?]+)"', t) if not x.startswith("..") and not x.startswith("/")]
def info(u, n=3):
    open("/tmp/x.grib", "wb").write(requests.get(u, timeout=300).content)
    import os; print("  ", u.split("/")[-2:], os.path.getsize("/tmp/x.grib")//1e6, "MB")
    o = subprocess.run(["grib_ls", "-p", "shortName,paramId,typeOfLevel,level,stepType,stepRange,units", "/tmp/x.grib"], capture_output=True, text=True).stdout.splitlines()
    print("\n".join(o[:n+1] + o[-4:]))
c = sorted(x for x in ls(B + "MOLOCH_AIM/") if x[0].isdigit())[-1]
print("MOLOCH", c)
for v in ["unknown/", "h/", "gust/", "ASNOW/", "CAPE_CON/", "hcc/", "TMAX_2M/", "SDWE/"]:
    for f in ls(B + "MOLOCH_AIM/" + c + v)[:3]:
        info(B + "MOLOCH_AIM/" + c + v + f)
c = sorted(x for x in ls(B + "ICON_2I_RUC/") if x[0].isdigit())[-1]
print("RUC", c)
for v in ["TOT_PREC/", "VMAX_10M/", "FI/", "SNOW_GSP/", "WW/", "HZEROCL/", "SNOWLMT/"]:
    try:
        for f in ls(B + "ICON_2I_RUC/" + c + v)[:2]:
            info(B + "ICON_2I_RUC/" + c + v + f)
    except Exception as e: print(v, e)
print(requests.get(B + "MOLOCH_AIM/", timeout=60).text[-1500:])
