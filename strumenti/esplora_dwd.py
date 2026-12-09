"""Com'e' fatto il nuovo dataset ICON-EU di Open-Meteo (griglia nativa?)."""
import json, re, requests
d = "dwd_icon_eu_native"
j = requests.get(f"https://openmeteo.s3.amazonaws.com/data_spatial/{d}/latest.json", timeout=60).json()
print({k: (v if not isinstance(v, list) else v[:6] + ["..."]) for k, v in j.items()})
rt = j["reference_time"]
pre = f"data_spatial/{d}/{rt[:4]}/{rt[5:7]}/{rt[8:10]}/{rt[11:13]}{rt[14:16]}Z/"
L = requests.get("https://openmeteo.s3.amazonaws.com/", params={"list-type": "2", "prefix": pre}, timeout=60).text
k = re.findall(r"<Key>([^<]+)</Key>", L); print(len(k), k[:3])
L2 = requests.get("https://openmeteo.s3.amazonaws.com/", params={"list-type": "2", "prefix": f"data_spatial/{d}/", "delimiter": "/"}, timeout=60).text
print(re.findall(r"<(?:Key|Prefix)>([^<]+)</", L2)[:20])
import fsspec
from omfiles import OmFileReader
fs = fsspec.filesystem("s3", anon=True)
r = OmFileReader.from_fsspec(fs, "openmeteo/" + k[1])
print("figli:", r.num_children)
for i in range(min(r.num_children, 200)):
    c = r.get_child_by_index(i)
    if c.name in ("temperature_2m",) or i < 3:
        print(i, c.name, c.shape, c.dtype)
