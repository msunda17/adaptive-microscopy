"""Load each sample's survey (SE, BSD quadrants) and every check map onto the survey grid, from the unpacked FusionScope dataset folders.
Maps start at the position saved in their JSON sidecar (relative to the survey's), then a shift of a few µm is fitted by matching the map's fine
detail to the BSD relief (or to SE where there is no BSD). Brass: the dataset's own SEM-grid AFM and EDS files do not line up with the surface, so both are placed from saved positions and fitted the same way."""
import json, numpy as np, tifffile
from pathlib import Path
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter as G
from skimage.transform import resize
import areas5
N = 1000
class Data:
    def __init__(self, root):
        root = Path(root); self.files = [p for p in root.rglob("*") if p.suffix in (".tif", ".npy", ".json") and "native_experiment" not in p.parts]
    def path(self, name, folder=""):
        return next(p for p in self.files if p.name == name and folder in p.as_posix())
    def array(self, name, folder=""):
        p = self.path(name, folder); a = np.load(p) if p.suffix == ".npy" else tifffile.imread(p); a = np.asarray(a, float)
        return a.mean(-1) if a.ndim == 3 else a
    def side(self, name, folder=""):
        return json.load(open(self.path(name.rsplit(".", 1)[0]+".json", folder)))
def clean(a):
    a = np.asarray(a, float); m = ~np.isfinite(a)
    return a[tuple(ndi.distance_transform_edt(m, return_distances=False, return_indices=True))] if m.any() else a
def grid(a): a = clean(a); return a if a.shape == (N, N) else resize(a, (N, N), anti_aliasing=True)
def regrid(a):                                 # keep NaN outside the field (already on the survey grid)
    a = np.asarray(a, float); return a if a.shape == (N, N) else resize(a, (N, N), order=1, preserve_range=True)
def place(a, x, y, w, h, um):
    """A smaller scan (w x h µm) put on the N x N survey grid with its upper-left corner at (x, y) µm. NaN outside it."""
    a = clean(a); px = um/N; b = resize(a, (max(round(h/px), 1), max(round(w/px), 1)), anti_aliasing=True); o = np.full((N, N), np.nan); Y, X = round(y/px), round(x/px)
    ya, xa, yb, xb = max(Y, 0), max(X, 0), min(Y+b.shape[0], N), min(X+b.shape[1], N)
    if yb > ya and xb > xa: o[ya:yb, xa:xb] = b[ya-Y:yb-Y, xa-X:xb-X]
    return o
def _match(o, ref):
    ok = np.isfinite(o)
    if ok.mean() < .03: return -1.
    hp = lambda a: a-G(np.where(np.isfinite(a), a, np.nanmedian(a)), 15); a, b = hp(o)[ok], hp(ref)[ok]
    return float(abs(np.corrcoef(a, b)[0, 1]))
def fit_shift(a, x0, y0, w, h, um, ref, span=4., coarse=.5, fine=.1):
    """Shift (µm) of a placed map that best matches the reference's fine detail; searched coarse then fine around the saved position."""
    best = (_match(place(a, x0, y0, w, h, um), ref), x0, y0)
    for st, sp, cx, cy in ((coarse, span, x0, y0), (fine, coarse, None, None)):
        cx, cy = (best[1], best[2]) if cx is None else (cx, cy)
        for dx in np.arange(-sp, sp+1e-9, st):
            for dy in np.arange(-sp, sp+1e-9, st):
                s = _match(place(a, cx+dx, cy+dy, w, h, um), ref)
                if s > best[0]: best = (s, cx+dx, cy+dy)
    return dict(x=float(best[1]), y=float(best[2]), match=best[0], saved=(x0, y0))
def _origin(t):
    r = t.get("source_region_info") or t
    return (r.get("regionXOrigin", r.get("region_origin_x_um")), r.get("regionYOrigin", r.get("region_origin_y_um")), r.get("regionWidth", r.get("scan_width_um")), r.get("regionHeight", r.get("scan_height_um")))
def _placed(d, name, folder, survey, um, ref, align=True, **kw):
    sx, sy = _origin(d.side(*survey))[:2]; mx, my, w, h = _origin(d.side(name, folder)); x0, y0 = mx-sx, my-sy
    fit = fit_shift(d.array(name, folder), x0, y0, w, h, um, ref, **kw) if align else dict(x=x0, y=y0, match=np.nan, saved=(x0, y0))
    return place(d.array(name, folder), fit["x"], fit["y"], w, h, um), fit
def load(sample, root):
    """Returns dict(um, se, q (or None), maps {name: array on the survey grid}, kind {name: 'height'|'stiffness'|'adhesion'|'element'}, placed {name: fit})."""
    d = Data(root); out = dict(maps={}, kind={}, placed={})
    if sample == "Brass":
        f = "Brass/SEM_BSD_AFM"; out.update(um=27.8688, se=grid(d.array("sem_secondary_electron.tif", f)), q={k: grid(d.array(f"bsd_{k}.tif", f)) for k in ("SW", "NW", "NE", "SE")})
        # The dataset's feature-aligned AFM file matches the BSD relief poorly here (correlation 0.05); start from the saved scan position instead
        # (upper-left at x=-1.09, y=3.32 µm on the SE survey, 24.0128 x 24.0808 µm) and fit the shift to the BSD relief.
        a = d.array("afm_height_trace_processed.tif", f); fit = fit_shift(a, -1.09, 3.32, 24.0128, 24.0808, 27.8688, areas5.relief(out["q"]))
        out["maps"]["AFM height"] = place(a, fit["x"], fit["y"], 24.0128, 24.0808, 27.8688); out["kind"]["AFM height"] = "height"; out["placed"]["AFM height"] = fit
        # Zinc share from the EDS spectral cube (Zn K-alpha / (Zn + Cu K-alpha), background-subtracted windows). The dataset's ready-made maps show no
        # contrast between the phases. Placement: saved scan extents, then a shift fitted by matching the total X-ray counts to SE (the inclusion is the
        # landmark); BSD brightness is NOT used, so the zinc test of the BSD faint areas stays independent.
        cube = np.load(d.path("eds_spectral_cube_counts.npy", "Brass/EDS")).astype(float); ev = np.load(d.path("eds_spectral_energy_eV.npy", "Brass/EDS")).astype(float)
        def line(e, h):
            k = (ev > e-h) & (ev < e+h); b = ((ev > e-2.6*h) & (ev < e-1.4*h)) | ((ev > e+1.4*h) & (ev < e+2.6*h)); return cube[:, :, k].sum(2)-cube[:, :, b].sum(2)*k.sum()/max(b.sum(), 1)
        cu, zn = line(8040., 90.), line(8630., 95.); share = 100*zn/(zn+cu+1e-9)
        reg = d.side("eds_Zn_map_on_sem_grid.npy", "Brass/EDS")["registration_transform"]; e, s5 = reg["eds_map_extent_um"], reg["sem5_extent_um"]
        x0, y0 = e["x"][0]-s5["x"][0], e["y"][0]-s5["y"][0]; w, h = e["x"][1]-e["x"][0], e["y"][1]-e["y"][0]
        fit = fit_shift(cube.sum(2), x0, y0, w, h, 27.8688, out["se"], span=6.)
        out["maps"]["EDS zinc"] = place(share, fit["x"], fit["y"], w, h, 27.8688); out["kind"]["EDS zinc"] = "element"; out["placed"]["EDS zinc"] = dict(fit, note="zinc share of Cu + Zn K-alpha counts, %; shift fitted on total counts vs SE")
    elif sample in ("Polymer, fine area", "Polymer, kept aside"):
        fine = sample == "Polymer, fine area"; f = "fine_area/SEM_BSD_AFM" if fine else "broad_area/SEM_BSD_AFM"; sfx = "" if fine else "_broad"
        se_name = "sem_se_7p5kV.tif" if fine else "sem_se_broad.tif"; um = 40. if fine else 34.0594
        out.update(um=um, se=grid(d.array(se_name, f)), q={k: grid(d.array(f"bsd_{k.lower()}{sfx}.tif", f)) for k in ("SW", "NW", "NE", "SE")})
        ref = areas5.relief(out["q"]); survey = (se_name, f)
        h, fit = _placed(d, "afm_topography_trace_processed.tif" if fine else "afm_topography_trace.tif", f, survey, um, ref); out["maps"]["AFM height"] = h; out["kind"]["AFM height"] = "height"; out["placed"]["AFM height"] = fit
        h2, fit2 = _placed(d, "fire_topography_trace_processed.tif" if fine else "fire_stiffness_trace.tif", f, survey, um, ref)   # FIRE fields share one position: fit on its topography where there is one
        for nm, file, kd in (("FIRE stiffness", "fire_stiffness_trace.tif", "stiffness"), ("FIRE adhesion", "fire_adhesion_trace.tif", "adhesion")):
            sx, sy = _origin(d.side(*survey))[:2]; mx, my, w, hh = _origin(d.side(file, f)); dx, dy = fit2["x"]-fit2["saved"][0], fit2["y"]-fit2["saved"][1]
            out["maps"][nm] = place(d.array(file, f), mx-sx+dx, my-sy+dy, w, hh, um); out["kind"][nm] = kd; out["placed"][nm] = dict(fit2, note="shift fitted on " + ("FIRE topography" if fine else "FIRE stiffness"))
        if fine:
            sx, sy = _origin(d.side(*survey))[:2]; mx, my, w, hh = _origin(d.side("element_map_Z14_Si.tif", "fine_area/EDS"))
            out["maps"]["EDS silicon"] = place(d.array("element_map_Z14_Si.tif", "fine_area/EDS"), mx-sx, my-sy, w, hh, um); out["kind"]["EDS silicon"] = "element"; out["placed"]["EDS silicon"] = "saved position (90 x 90 px map)"
    elif sample == "Wire, 60 µm":
        f = "AFM_SEM_EDS"; se = grid(d.array("se_60um_4000px.tif", f)); out.update(um=60., se=se, q=None)
        # The 20 µm AFM scan, found on the SE image by matching its fine detail (the 60 µm AFM map lines up with SE too poorly to trust).
        from skimage.feature import match_template
        a = d.array("afm_topography_retrace_20um_500px.tif", f); t = resize(a, (333, 333), anti_aliasing=True)
        band = lambda v: (lambda q: np.clip(q, *np.percentile(q, (1, 99))))(G(v, 1.5)-G(v, 15)); m = match_template(band(se), band(t)); y, x = np.unravel_index(m.argmax(), m.shape); px = 60./N
        out["maps"]["AFM height"] = place(a, x*px, y*px, 20., 20., 60.); out["kind"]["AFM height"] = "height"; out["placed"]["AFM height"] = dict(x=x*px, y=y*px, match=float(m.max()), saved=(float(x*px), float(y*px)), note="20 µm scan matched to SE (no saved position used)")
        for el in ("Cu", "Nb", "Sn", "Ta"):   # EDS field shifted by (1.44, 0.66) µm, the offset measured between the EDS and SE images
            out["maps"][f"EDS {el}"] = place(G(d.array(f"eds_{el}_60um_1000px.tif", f), 4), 1.44, .66, 60., 60., 60.); out["kind"][f"EDS {el}"] = "element"; out["placed"][f"EDS {el}"] = "same field as SE, shifted by (1.44, 0.66) µm"
    elif sample == "Wire, 700 µm":
        f = "AFM_SEM_EDS"; out.update(um=700., se=grid(d.array("se_700um_1000px.tif", f)), q=None)
        for el in ("Cu", "Nb", "Sn", "Si", "Al", "O", "C", "N"):
            out["maps"][f"EDS {el}"] = grid(d.array(f"eds_{el}_700um_1000px.tif", f)); out["kind"][f"EDS {el}"] = "element"; out["placed"][f"EDS {el}"] = "same field as SE (saved position)"
    else: raise ValueError(sample)
    return out

def survey(sample, root):
    """Survey images only (fast): dict(um, se, q or None). No check maps are read."""
    d = Data(root)
    if sample == "Brass":
        f = "Brass/SEM_BSD_AFM"; return dict(um=27.8688, se=grid(d.array("sem_secondary_electron.tif", f)), q={k: grid(d.array(f"bsd_{k}.tif", f)) for k in ("SW", "NW", "NE", "SE")})
    if sample in ("Polymer, fine area", "Polymer, kept aside"):
        fine = sample == "Polymer, fine area"; f = "fine_area/SEM_BSD_AFM" if fine else "broad_area/SEM_BSD_AFM"; sfx = "" if fine else "_broad"
        return dict(um=40. if fine else 34.0594, se=grid(d.array("sem_se_7p5kV.tif" if fine else "sem_se_broad.tif", f)), q={k: grid(d.array(f"bsd_{k.lower()}{sfx}.tif", f)) for k in ("SW", "NW", "NE", "SE")})
    if sample == "Wire, 60 µm": return dict(um=60., se=grid(d.array("se_60um_4000px.tif", "AFM_SEM_EDS")), q=None)
    if sample == "Wire, 700 µm": return dict(um=700., se=grid(d.array("se_700um_1000px.tif", "AFM_SEM_EDS")), q=None)
    raise ValueError(sample)
