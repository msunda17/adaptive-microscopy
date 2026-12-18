"""Task 2: height from the four BSD quadrants, then a check against AFM.
reconstruct() reads the survey only (no AFM), so it can run before any map is opened; compare() is the check afterwards.
Two reconstructions: our BSD relief (left-minus-right and top-minus-bottom slopes, integrated; no units), and the
shape-from-shading height the FusionScope software saved with the dataset (in µm), where the package has one."""
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter as G
import areas5, loader

SFS = {"Brass": ("height_shape_from_shading_processed.tif", "Brass/SEM_BSD_AFM"),
       "Polymer, fine area": ("bsd_height_shape_from_shading.tif", "fine_area/SEM_BSD_AFM")}
OURS, INST = "BSD relief (ours, no units)", "shape from shading (instrument, µm)"
HP_UM = 1.7          # long waves removed from every map before comparing (our relief cannot recover them): Gaussian sigma in µm
SLACK_UM = 0.5       # registration slack, the same as the map verdicts
BLOCK_UM = 4.0       # checkerboard blocks: fit the scale on one colour, test on the other

def full(r, n=loader.N):
    o = np.zeros((n, n), bool)
    if r.get("mask") is None: return o
    y, x, m = r["mask"]; y, x = int(y), int(x); o[y:y+m.shape[0], x:x+m.shape[1]] = m; return o
def hp(z, um, n=loader.N):
    z = np.where(np.isfinite(z), z, np.nanmedian(z)); return z - G(z, HP_UM/(um/n))
def _ring(m, px, a=.3, b=1.):
    return ndi.binary_dilation(m, iterations=int(b/px)) & ~ndi.binary_dilation(m, iterations=max(int(a/px), 1))
def _h(Z, m, rg): return float(np.nanmedian(np.where(m, Z, np.nan)) - np.nanmedian(np.where(rg, Z, np.nan)))

def reconstruct(sample, root, q):
    """Height maps from the survey alone: {name: map on the survey grid}. Empty when there is no BSD."""
    H = {}
    if q: H[OURS] = areas5.relief(q)
    if q and sample in SFS:
        d = loader.Data(root); name, folder = SFS[sample]; z = loader.grid(d.array(name, folder)); H[INST] = z - np.median(z)
    return H

def feature_heights(H, P, um):
    """Each frame's height from BSD alone: median inside the outline minus a 0.3-1 µm ring around it."""
    px = um/loader.N; rows = []
    for r in P["frames"]:
        m = full(r)
        if not m.any(): continue
        rg = _ring(m, px); row = dict(label=r["label"], kind=r["kind"])
        for nm, z in H.items():
            v = _h(hp(z, um), m, rg); row[nm] = round(1e3*v, 1) if nm == INST else round(v, 3)
        v = row.get(INST, row.get(OURS)); row["BSD says"] = "lower" if v < 0 else "higher"; rows.append(row)
    return pd.DataFrame(rows).rename(columns={INST: "instrument (nm)", OURS: "ours (no units)"})

def compare(H, afm, P, um):
    """BSD height vs AFM where AFM exists. Returns (agreement table, per-feature table, scale for our relief, maps for plotting)."""
    px = um/loader.N; ok = np.isfinite(afm); A = np.where(ok, hp(afm, um), np.nan); Z = {nm: hp(z, um) for nm, z in H.items()}
    on = [r for r in P["frames"] if r["kind"] != "faint areas" and r.get("mask") is not None and (full(r) & ok).sum() > .5*full(r).sum()]
    big = max(on, key=lambda r: full(r).sum()) if on else None      # the largest feature that lies on the AFM map
    pit = ndi.binary_dilation(full(big), iterations=int(1/px)) if big is not None else np.zeros_like(ok)
    yy, xx = np.mgrid[:loader.N, :loader.N]; b = int(round(BLOCK_UM/px)); cb = (yy//b + xx//b) % 2 == 0
    agree, scale = [], {}
    for nm, z in Z.items():
        scale[nm] = float(np.polyfit(z[ok], A[ok], 1)[0])
        for where, keep in (("whole AFM area", ok),) + (((f"away from feature {big['label']}", ok & ~pit),) if big is not None else ()):
            st = []
            for tr, te in ((ok & cb, keep & ~cb), (ok & ~cb, keep & cb)):
                k, c = np.polyfit(z[tr], A[tr], 1); p = k*z+c; st.append((np.corrcoef(p[te], A[te])[0, 1], 1e3*np.sqrt(np.mean((p[te]-A[te])**2))))
            r_, e_ = np.mean(st, 0); row = dict(map=nm, where=where, r_held_out=round(r_, 2), error_nm=round(e_, 1), afm_spread_nm=round(1e3*np.std(A[keep]), 1))
            if nm == INST: row["error_as_saved_nm"] = round(1e3*np.sqrt(np.mean((z[keep]-A[keep])**2)), 1)
            agree.append(row)
    sh = int(round(SLACK_UM/px)); feats = []
    for r in P["frames"]:
        m = full(r)
        if not m.any() or r["kind"] == "faint areas": continue
        rg = _ring(m, px); row = dict(label=r["label"], kind=r["kind"])
        best = None
        if (m & ok).sum() > .5*m.sum():
            for dy in range(-sh, sh+1, 3):
                for dx in range(-sh, sh+1, 3):
                    mm = np.roll(m, (dy, dx), (0, 1))
                    if (mm & ok).sum() < .5*m.sum(): continue
                    v = _h(A, mm, np.roll(rg, (dy, dx), (0, 1)))
                    if best is None or abs(v) > abs(best): best = v
        row["AFM (nm)"] = np.nan if best is None else round(1e3*best, 1)
        if INST in Z: row["instrument (nm)"] = round(1e3*_h(Z[INST], m, rg), 1)
        if OURS in Z: row["ours, scaled (nm)"] = round(1e3*scale[OURS]*_h(Z[OURS], m, rg), 1)
        bsd = row.get("instrument (nm)", row.get("ours, scaled (nm)"))
        row["sign"] = "no AFM" if best is None else ("agrees" if np.sign(bsd) == np.sign(best) else "opposite")
        feats.append(row)
    F = P.get("faint"); far = ~ndi.binary_dilation(np.any([full(r) for r in P["frames"] if r.get("mask") is not None and r["kind"] != "faint areas"], 0), iterations=int(1/px))
    leak = None
    if F is not None:
        bb, dk = ok & F["bright"] & far, ok & F["dark"] & far
        leak = {"AFM": 1e3*(np.mean(A[bb])-np.mean(A[dk]))}
        for nm, z in Z.items(): leak[nm] = 1e3*(np.mean(scale[nm]*z[bb])-np.mean(scale[nm]*z[dk])) if nm == OURS else 1e3*(np.mean(z[bb])-np.mean(z[dk]))
    return pd.DataFrame(agree), pd.DataFrame(feats), scale, dict(A=A, Z=Z, ok=ok, leak=leak, big=big)
