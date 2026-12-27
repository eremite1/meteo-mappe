"""
Disegno delle mappe (una classe per area, che prepara una volta sola coste e confini).
"""
import os
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from PIL import Image

from .catalogo import AREE

COLORE_MARE = "#dbe3ec"
FIRMA = "www.meteonerola.it"

# (26/12/2026) stile "Meteo2 HRF": carattere Inter (incluso nel repository, licenza libera OFL), mappe grandi,
# intestazione pulita sopra, legenda orizzontale a caselle sotto, coste sottili blu-notte, citta' con alone bianco
try:
    from matplotlib import font_manager as _fm
    _cart = os.path.join(os.path.dirname(os.path.abspath(__file__)), "font")
    for _f in ("Inter-Regular.otf", "Inter-SemiBold.otf", "Inter-Bold.otf"):
        if os.path.exists(os.path.join(_cart, _f)):
            _fm.fontManager.addfont(os.path.join(_cart, _f))
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
except Exception:
    pass
COL_TESTO = "#0f2233"
COL_COSTE = "#1c2b3a"
LARGHEZZA = 13.0          # pollici a 100 dpi = 1300 pixel di larghezza

# isolinee automatiche (valori scritti sulle linee) per tutti i modelli, multimodello compreso
ISOLINEE = {"temperatura": {"lazio": 2, "italia": 2, "mediterraneo": 4, "europa": 4},
            "tmax_giorno": {"lazio": 2, "italia": 2, "mediterraneo": 4, "europa": 4},
            "tmin_giorno": {"lazio": 2, "italia": 2, "mediterraneo": 4, "europa": 4},
            "zero_termico": {"*": 250, "mediterraneo": 500, "europa": 500},
            "quota_neve": {"*": 250, "mediterraneo": 500, "europa": 500}}


class Disegnatore:
    def __init__(self, area, lat, lon, ombra=None):
        import cartopy.crs as ccrs
        import cartopy.feature as cfeature
        import cartopy.io.shapereader as shpreader
        self.ccrs = ccrs
        self.a = AREE[area]
        self.area = area
        self.lat, self.lon = lat, lon
        self.ombra = ombra
        self.dati_crs = ccrs.PlateCarree()
        if self.a["proiezione"] == "lambert":
            lo, la = self.a["centro"]
            e = self.a["extent"]
            self.proj = ccrs.LambertConformal(central_longitude=lo, central_latitude=la,
                                              standard_parallels=(e[2] + 5, e[3] - 5))
        else:
            self.proj = ccrs.PlateCarree()

        # geometrie ritagliate una volta sola
        from shapely.geometry import box
        e = self.a["extent"]
        m = 3.0 if area == "europa" else 0.6
        zona = box(e[0] - m, e[2] - m, e[1] + m, e[3] + m)
        ext = [e[0] - m, e[1] + m, e[2] - m, e[3] + m]
        sc = self.a["scala_coste"]

        def rit(geoms):
            out = []
            for g in geoms:
                try:
                    if g.intersects(zona):
                        g = g.intersection(zona)
                        if not g.is_empty:
                            out.append(g)
                except Exception:
                    pass
            return out

        self.mare = rit(cfeature.OCEAN.with_scale(sc).intersecting_geometries(ext))
        self.terra = rit(cfeature.LAND.with_scale(sc).intersecting_geometries(ext))
        self.laghi = rit(cfeature.LAKES.with_scale(sc).intersecting_geometries(ext))
        self.coste = rit(cfeature.COASTLINE.with_scale(sc).intersecting_geometries(ext))
        self.stati = rit(cfeature.BORDERS.with_scale(sc).intersecting_geometries(ext))
        self.interni = []
        try:
            if self.a["confini"] in ("province", "regioni"):
                if self.a["confini"] == "province":
                    shp = shpreader.natural_earth("10m", "cultural", "admin_1_states_provinces")
                    geo = [r.geometry for r in shpreader.Reader(shp).records()
                           if r.attributes.get("admin") == "Italy"]
                else:
                    shp = shpreader.natural_earth("10m", "cultural", "admin_1_states_provinces_lines")
                    geo = [r.geometry for r in shpreader.Reader(shp).records()
                           if r.attributes.get("adm0_name") == "Italy"]
                self.interni = rit(geo)
        except Exception:
            self.interni = []

        # --- calcoli fatti una volta sola per tutte le mappe dell'area -----------------
        # coordinate della griglia già nella proiezione della mappa (niente riproiezione a ogni mappa)
        LO, LA = np.meshgrid(lon, lat)
        if self.a["proiezione"] == "lambert":
            pts = self.proj.transform_points(self.dati_crs, LO, LA)
            self.X, self.Y = pts[..., 0], pts[..., 1]
            self.crs_disegno = self.proj

            def proietta(geoms):
                out = []
                for g in geoms:
                    try:
                        gp = self.proj.project_geometry(g, self.dati_crs)
                        if not gp.is_empty:
                            out.append(gp)
                    except Exception:
                        pass
                return out
            for nome in ("mare", "terra", "laghi", "coste", "stati", "interni"):
                setattr(self, nome, proietta(getattr(self, nome)))
            self.crs_geo = self.proj
        else:
            self.X, self.Y = LO, LA
            self.crs_disegno = self.dati_crs
            self.crs_geo = self.dati_crs

    # ------------------------------------------------------------------
    def _centri(self, ax, p, file, z500):
        """Carta sinottica: lettere A (alta pressione) e B (bassa) sui massimi e minimi delle isobare, e un
        file .json accanto alla mappa con i centri e i valori su Nerola (la pagina del sito ne fa un testo)."""
        import json
        import matplotlib.patheffects as pe
        from scipy.ndimage import maximum_filter, minimum_filter
        passo = abs(float(self.lat[1] - self.lat[0]))
        k = max(5, int(round(9.0 / passo)))                 # un centro ogni ~9 gradi al massimo
        pp = np.where(np.isfinite(p), p, np.nanmean(p))
        bordo = max(2, int(round(1.5 / passo)))
        centri = []
        for tipo, filtro, ok in (("A", maximum_filter, lambda v: v >= 1016), ("B", minimum_filter, lambda v: v <= 1010)):
            f = filtro(pp, size=k, mode="nearest")
            ii, jj = np.where(pp == f)
            for i, j in zip(ii, jj):
                if i < bordo or j < bordo or i >= pp.shape[0] - bordo or j >= pp.shape[1] - bordo or not ok(pp[i, j]):
                    continue
                lo_c, la_c = float(self.lon[j]), float(self.lat[i])
                e = self.a["extent"]
                if not (e[0] + 1 <= lo_c <= e[1] - 1 and e[2] + 1 <= la_c <= e[3] - 1):
                    continue                                   # solo i centri dentro la carta disegnata
                if any(abs(c["i"] - i) < k // 2 and abs(c["j"] - j) < k // 2 for c in centri):
                    continue
                centri.append(dict(tipo=tipo, i=int(i), j=int(j), lon=round(float(self.lon[j]), 2),
                                   lat=round(float(self.lat[i]), 2), hpa=int(round(float(pp[i, j])))))
        pc = self.dati_crs
        for c in centri:
            col = "#1d4ed8" if c["tipo"] == "A" else "#c0262d"
            alone = [pe.withStroke(linewidth=4, foreground="white")]
            ax.text(c["lon"], c["lat"], c["tipo"], transform=pc, fontsize=22, fontweight="bold", color=col,
                    ha="center", va="center", zorder=7, path_effects=alone, clip_on=True)
            ax.text(c["lon"], c["lat"] - 1.3, str(c["hpa"]), transform=pc, fontsize=8, fontweight="bold",
                    color=col, ha="center", va="top", zorder=7, path_effects=alone, clip_on=True)
        # valori su Nerola
        jn = int(np.argmin(np.abs(np.asarray(self.lon) - 12.79))); i_n = int(np.argmin(np.abs(np.asarray(self.lat) - 42.16)))
        dati = dict(centri=[{x: c[x] for x in ("tipo", "lon", "lat", "hpa")} for c in centri],
                    nerola=dict(hpa=round(float(p[i_n, jn]), 1) if np.isfinite(p[i_n, jn]) else None,
                                z500=round(float(z500[i_n, jn]), 1) if np.isfinite(z500[i_n, jn]) else None))
        try:
            with open(os.path.splitext(file)[0] + ".json", "w") as f:
                json.dump(dati, f)
        except OSError:
            pass

    # ------------------------------------------------------------------
    def disegna(self, file, campo, p, titolo_modello, data, scadenza, info,
                contorni=None, frecce=None, unita=None, extra=None):
        extra = extra or {}
        st = p.get("stile_europa") if (self.area == "europa" and p.get("stile_europa")) else p["stile"]
        pc = self.dati_crs
        if contorni is None and p["id"] in ISOLINEE and not extra.get("senza_isolinee"):
            pa = ISOLINEE[p["id"]].get(self.area, ISOLINEE[p["id"]].get("*"))
            if pa and np.isfinite(campo).any():
                from scipy.ndimage import gaussian_filter
                passo_g = abs(float(self.lat[1] - self.lat[0]))
                sig = max(1.0, (0.07 if p["id"] == "temperatura" and self.area == "lazio" else 0.06 if self.area == "lazio" else 0.08) / passo_g)
                base = np.where(np.isfinite(campo), campo, np.nanmean(campo))
                contorni = (gaussian_filter(base.astype(np.float32), sig), None, pa)
        fw, fh = self.a["figsize"]
        fig = plt.figure(figsize=(LARGHEZZA, LARGHEZZA * fh / fw + 1.6), facecolor="white")
        ax = fig.add_axes([0.015, 0.11, 0.97, 0.80], projection=self.proj)
        ax.set_extent(self.a["extent"], crs=pc)
        ax.set_facecolor("#efefef")              # grigio = nessun dato del modello

        ombra = st.get("ombra", False)
        dentro = np.where(np.isfinite(campo), 1.0, np.nan)
        if np.isfinite(dentro).any():
            ax.contourf(self.X, self.Y, dentro, levels=[0.5, 1.5], colors=["white"],
                        transform=self.crs_disegno, zorder=0)
        if ombra and self.ombra is not None:
            o = np.where(np.isfinite(campo), self.ombra, np.nan)
            ax.imshow(o, extent=[self.lon[0], self.lon[-1], self.lat[0], self.lat[-1]],
                      origin="lower", cmap="gray", vmin=0.2, vmax=1.0, alpha=0.5,
                      transform=pc, zorder=0.5)

        livelli = st["livelli"]
        if "temp_zero" in st:
            # livelli adattati alla corsa (es. temperatura sul Lazio): i colori restano quelli assoluti del valore
            from .catalogo import colori_temp
            st = dict(st, colori=colori_temp(list(livelli), st["temp_zero"]))
        if "colori" in st:
            cmap = ListedColormap(st["colori"])
            if st.get("inverso"):
                cmap = ListedColormap(st["colori"][::-1])
            norm = BoundaryNorm(livelli, cmap.N)
        else:
            cmap = st["cmap"].reversed() if st.get("inverso") else st["cmap"]
            norm = None
        campo_d = campo
        if st.get("buco_centrale"):
            # valori vicini a zero lasciati trasparenti
            k = len(livelli) // 2
            campo_d = np.where((campo > livelli[k - 1]) & (campo < livelli[k]), np.nan, campo)
        alpha = st.get("alpha", 0.85 if ombra else 0.95)
        sat = st.get("satellite", False)
        if sat:
            # (22/12/2026) "come dal satellite": terra e mare scuri, rilievo in ombra, nuvole bianche trasparenti
            from matplotlib.cm import ScalarMappable
            from matplotlib.colors import Normalize
            ax.set_facecolor("#0b1d30")
            ax.add_geometries(self.mare, self.crs_geo, facecolor="#0b1d30", edgecolor="none", zorder=0.25)
            ax.add_geometries(self.terra, self.crs_geo, facecolor="#33402c", edgecolor="none", zorder=0.3)
            est = [self.lon[0], self.lon[-1], self.lat[0], self.lat[-1]]
            if self.ombra is not None:
                ov = np.zeros(self.ombra.shape + (4,))
                ov[..., 3] = np.clip((1.0 - np.clip(self.ombra, 0, 1)) * 0.8, 0, 0.6)
                ax.imshow(ov, extent=est, origin="lower", interpolation="bilinear", transform=pc, zorder=0.4)
            from scipy.ndimage import gaussian_filter
            v = np.clip(gaussian_filter(np.nan_to_num(campo, nan=0.0).astype(np.float32),
                                        {"lazio": 4, "italia": 1.5}.get(self.area, 0.8)) / 100.0, 0, 1)
            img = np.zeros(v.shape + (4,))
            img[..., 0] = img[..., 1] = img[..., 2] = 0.80 + 0.20 * v
            img[..., 3] = np.clip(v ** 0.85, 0, 0.97)
            ax.imshow(img, extent=est, origin="lower", interpolation="bilinear", transform=pc, zorder=1)
            mesh = ScalarMappable(norm=Normalize(livelli[0], livelli[-1]), cmap=cmap)
        else:
          mesh = ax.contourf(self.X, self.Y, campo_d, levels=livelli, cmap=cmap, norm=norm,
                           extend=st["extend"], alpha=alpha, transform=self.crs_disegno, zorder=1)
        if self.ombra is not None and self.area != "europa" and not ombra and not sat:
            # stile Meteo2: le ombre del rilievo sopra i colori, cosi' montagne e valli si vedono sempre
            ov = np.zeros(self.ombra.shape + (4,))
            ov[..., 3] = np.clip((1.0 - np.clip(self.ombra, 0, 1)) * 0.6, 0, 0.55)
            ax.imshow(ov, extent=[self.lon[0], self.lon[-1], self.lat[0], self.lat[-1]], origin="lower",
                      interpolation="bilinear", transform=pc, zorder=1.5)

        if contorni is not None:
            cf, cl, passo = contorni
            if cl is None:
                v = cf[np.isfinite(cf)]
                if v.size:
                    cl = np.arange(np.floor(v.min() / passo) * passo, np.ceil(v.max() / passo) * passo + passo, passo)
            if cl is not None and len(cl) > 1:
                cs = ax.contour(self.X, self.Y, cf, levels=cl, colors=extra.get("colore_contorni", "#3a4652"),
                                linewidths=extra.get("spessore_contorni", 0.45), alpha=0.7,
                                transform=self.crs_disegno, zorder=4)
                try:
                    ax.clabel(cs, cs.levels, fmt="%d", fontsize=extra.get("testo_contorni", 10), inline=True,
                              inline_spacing=4, colors=extra.get("colore_etichette", "#22303c"))
                except Exception:
                    pass

        if frecce is not None:
            u, v = frecce
            k = max(1, int(round(self.a["frecce_ogni"] / (self.lat[1] - self.lat[0]))))
            uu, vv = u[k // 2::k, k // 2::k], v[k // 2::k, k // 2::k]
            mod = np.hypot(uu, vv)
            mod = np.where(mod < 0.5, np.nan, mod)
            lo2, la2 = np.meshgrid(self.lon[k // 2::k], self.lat[k // 2::k])
            un, vn = uu / mod, vv / mod
            if self.crs_disegno is not pc:
                # direzione delle frecce ruotata nella proiezione della mappa
                un, vn = self.proj.transform_vectors(pc, lo2, la2, np.nan_to_num(un), np.nan_to_num(vn))
                m2 = np.hypot(un, vn)
                m2 = np.where(m2 == 0, np.nan, m2)
                un, vn = un / m2, vn / m2
                un = np.where(np.isfinite(mod), un, np.nan)
            X2, Y2 = self.X[k // 2::k, k // 2::k], self.Y[k // 2::k, k // 2::k]
            ax.quiver(X2, Y2, un, vn, transform=self.crs_disegno, zorder=4, color="#1a1a1a",
                      alpha=0.75, scale=38, width=0.0022, headwidth=4, headlength=4.5,
                      headaxislength=4)

        if sat:
            pass
        elif st.get("solo_mare"):
            ax.add_geometries(self.terra, self.crs_geo, facecolor="#e9e4da", edgecolor="none", zorder=2)
        else:
            # mare sotto i colori: così pioggia, vento, nuvole... si vedono anche sul mare
            ax.add_geometries(self.mare, self.crs_geo, facecolor=COLORE_MARE, edgecolor="none",
                              zorder=2 if st.get("solo_terra") else 0.6)
        ax.add_geometries(self.laghi, self.crs_geo, facecolor=COLORE_MARE, edgecolor="#5a7a99",
                          linewidth=0.4, zorder=2)
        ax.add_geometries(self.coste, self.crs_geo, facecolor="none", edgecolor=COL_COSTE,
                          linewidth=1.5 if self.area != "europa" else 0.9, zorder=3)
        ax.add_geometries(self.stati, self.crs_geo, facecolor="none", edgecolor=COL_COSTE,
                          linewidth=1.4, zorder=3)
        if self.interni:
            ax.add_geometries(self.interni, self.crs_geo, facecolor="none", edgecolor="#2e3d4c",
                              linewidth=0.9, alpha=0.95, zorder=3)

        if extra.get("centri") is not None:
            self._centri(ax, extra["centri"], file, campo)

        import matplotlib.patheffects as pe
        alone = [pe.withStroke(linewidth=3, foreground="white")]
        for nome, (lo, la) in self.a["citta"].items():
            ax.plot(lo, la, marker="o", color=COL_TESTO, markersize=4, markeredgecolor="white",
                    markeredgewidth=0.8, transform=pc, zorder=5)
            ax.text(lo, la, "  " + nome, transform=pc, fontsize=10.5, fontweight="semibold", color=COL_TESTO,
                    va="center", ha="left", zorder=6, path_effects=alone, clip_on=True)

        # legenda orizzontale a caselle sotto la mappa (come Meteo2), unita' di misura a destra
        ax.apply_aspect()
        pos = ax.get_position()
        cax = fig.add_axes([pos.x0, pos.y0 - 0.04, pos.width * 0.62, 0.02])
        cbar = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend=st["extend"],
                            drawedges=len(livelli) <= 26)
        cbar.outline.set_linewidth(0)
        if len(livelli) <= 26:
            cbar.dividers.set_color("white")
            cbar.dividers.set_linewidth(1.5)
        cbar.ax.tick_params(labelsize=10, length=0, pad=4, colors="#33414e")
        import textwrap as _tw
        cax.text(1.06, 0.5, "\n".join(_tw.wrap(str(unita or p["unita"]), 34)[:3]), transform=cax.transAxes, fontsize=10.5, color="#33414e",
                 ha="left", va="center")
        if st.get("tacche"):
            cbar.set_ticks(st["tacche"])
            cbar.set_ticklabels([f"{x:g}" for x in st["tacche"]])
        elif st.get("etichette"):
            # scala a categorie: scritte al posto dei numeri
            centri = [(livelli[i] + livelli[i + 1]) / 2 for i in range(len(livelli) - 1)]
            cbar.set_ticks(centri)
            cbar.set_ticklabels(st["etichette"], fontsize=8.5, fontweight="semibold")
        elif len(livelli) > 16:
            k = int(np.ceil(len(livelli) / 15))
            tk = [x for x in livelli if round(x / (livelli[1] - livelli[0])) % k == 0] if len(livelli) > 1 else livelli
            cbar.set_ticks(tk)
            cbar.set_ticklabels([f"{x:g}" for x in tk])
        else:
            cbar.set_ticks(livelli)
            cbar.set_ticklabels([f"{x:g}" for x in livelli])

        # intestazione MeteoNerola: fascia blu-notte sopra la mappa con titolo bianco, modello in un'etichetta
        # colorata a destra; sotto la legenda una riga grigia con le informazioni sulla corsa
        from matplotlib.patches import FancyBboxPatch
        W, H = fig.get_size_inches()
        alto = 0.95 / H
        fascia = FancyBboxPatch((pos.x0, pos.y1 + 0.004), pos.width, alto, boxstyle="round,pad=0,rounding_size=0.006",
                                transform=fig.transFigure, facecolor="#12324a", edgecolor="none", zorder=0)
        fig.patches.append(fascia)
        y_t = pos.y1 + 0.004 + alto * 0.62
        y_d = pos.y1 + 0.004 + alto * 0.22
        x0, x1 = pos.x0 + 0.012, pos.x1 - 0.012
        fig.text(x0, y_t, p["titolo"], fontsize=22, fontweight="bold", color="white", ha="left", va="center")
        fig.text(x0, y_d, data, fontsize=13, color="#b9cddd", ha="left", va="center")
        fig.text(x1, y_t, f" {titolo_modello} ", fontsize=15, fontweight="bold", color="#12324a", ha="right",
                 va="center", bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.6", facecolor="#7fd1c7",
                                        edgecolor="none"))
        fig.text(x1, y_d, scadenza, fontsize=13, fontweight="semibold", color="white", ha="right", va="center")
        import textwrap
        righe = textwrap.wrap(str(info), 150)[:2]
        info = "\n".join(righe + [" "] * (2 - len(righe)))      # sempre 2 righe: tutte le immagini della stessa misura
        fig.text(pos.x0, pos.y0 - 0.075, info, fontsize=9.5, color="#6b7783", ha="left", va="top")
        for s in ax.spines.values():
            s.set_edgecolor("#c3ccd5")
            s.set_linewidth(0.8)
        ax.text(0.985, 0.022, FIRMA, transform=ax.transAxes, fontsize=12.5, fontweight="bold",
                color="white", ha="right", va="bottom", zorder=10,
                bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.5", facecolor="#12324a", edgecolor="none", alpha=0.92))

        buf = io.BytesIO()
        fig.savefig(buf, dpi=100, bbox_inches="tight", pad_inches=0.25, facecolor="white")
        plt.close(fig)
        # immagine a 256 colori: stessa resa, file 3-4 volte più leggero
        buf.seek(0)
        img = Image.open(buf).convert("RGB")
        img.quantize(colors=256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE) \
           .save(file, optimize=True)
