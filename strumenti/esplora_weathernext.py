import sys, gcsfs
fs = gcsfs.GCSFileSystem(token=sys.argv[1])
for b in ["weathernext3_spatial", "weathernext3_spatial/weathernext_3_0_0"]:
    try: print(b, fs.ls(b)[:20])
    except Exception as e: print(b, "ERR", type(e).__name__, str(e)[:300])
try:
    fs2 = gcsfs.GCSFileSystem(token=sys.argv[1], requester_pays=True, project="meteonerola")
    print("con progetto:", fs2.ls("weathernext3_spatial")[:20])
except Exception as e: print("con progetto ERR", type(e).__name__, str(e)[:300])
