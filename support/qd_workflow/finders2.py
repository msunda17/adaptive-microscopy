"""Version 2 finders: things SE + BSD edges miss. (1) a quick, noisy EDS pass, (2) large faint regions."""
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import poisson, ttest_ind
from skimage.filters import threshold_otsu
G = ndi.gaussian_filter
LINES = {"O": (525, 60), "Al": (1487, 50), "Si": (1740, 55), "P": (2013, 50), "S or Pb": (2325, 70), "Cl": (2622, 55), "K": (3314, 60), "Ca": (3691, 65), "Ti": (4510, 70), "Cr": (5415, 75), "Mn": (5899, 70), "Fe": (6404, 80)}     # eV, half width
def windows(cube, ev_per_bin, lines=LINES):
    """Counts in each X-ray line and in the background strips beside it."""
    ev = np.arange(cube.shape[2])*ev_per_bin; s = lambda a, b: (cube[:, :, (ev > a) & (ev < b)].sum(2), ((ev > a) & (ev < b)).sum()); out = {}
    for n, (e, h) in lines.items():
        p, k = s(e-h, e+h); (b1, k1), (b2, k2) = s(e-2.6*h, e-1.4*h), s(e+1.4*h, e+2.6*h); out[n] = (np.round(p).astype(np.int64), np.round(b1+b2).astype(np.int64), k/(k1+k2))
    return out
def thin(win, frac, seed=0):
    """Split counts at random into a quick map (frac of the beam time) and the rest. The two parts are independent."""
    r = np.random.default_rng(seed); a, b = {}, {}
    for n, (p, g, s) in win.items(): q, w = r.binomial(p, frac), r.binomial(g, frac); a[n] = (q, w, s); b[n] = (p-q, g-w, s)
    return a, b
def xray_hits(win, um_px, x0=0., y0=0., limit=1e-7):
    """Small places with more counts in a line than the rest of the map would give by chance (Poisson, 3 x 3 pixels)."""
    U9 = lambda a: np.rint(ndi.uniform_filter(a.astype(float), 3, mode="constant")*9); out = []
    for n, (p, g, s) in win.items():
        d = U9(p); e = U9(np.ones(p.shape))*G(g.astype(float), 4); e *= np.median(G(p.astype(float), 6)/np.maximum(G(g.astype(float), 6), 1e-9)); q = poisson.logsf(d-1, np.maximum(e, 1e-3))/np.log(10); l, c = ndi.label(q < np.log10(limit))
        for i in range(1, c+1):
            m = l == i; w = np.where(m, np.maximum(d-e, 0), 0); y, x = ndi.center_of_mass(w) if w.sum() else ndi.center_of_mass(m); out.append(dict(element=n, x=x0+(x+.5)*um_px, y=y0+(y+.5)*um_px, log10p=float(q[m].min()), ratio=float((d[m]/e[m]).max())))
    P = []                                            # put lines from the same place together
    for h in sorted(out, key=lambda h: h["log10p"]):
        k = next((q for q in P if np.hypot(q["x"]-h["x"], q["y"]-h["y"]) < 1.5), None)
        if k: k["elements"][h["element"]] = h["log10p"]
        else: P.append(dict(x=h["x"], y=h["y"], elements={h["element"]: h["log10p"]}))
    return P
def unshade(z, ok):
    """Remove the slow detector shading (a quadratic surface)."""
    n, m = z.shape; y, x = np.mgrid[:n, :m]; y, x = y/n-.5, x/m-.5; A = np.stack([np.ones(z.size), *(a.ravel() for a in (x, y, x*x, y*y, x*y))], 1); c = np.linalg.lstsq(A[ok.ravel()], z.ravel()[ok.ravel()], rcond=None)[0]; return z-(A@c).reshape(z.shape)
def faint_regions(im, um, blur_um=1.1, exclude=None):
    """Split the image into two kinds of area by brightness averaged over about the EDS blur. Returns the label image, how separate the two kinds are, and the contrast in %.
    share: part of the brightness variance that the split explains. One plain bell-shaped population gives 0.64."""
    px = um/len(im); sp = 4*1.4826*np.median(abs(im-np.median(im))); s4 = im[::4, ::4]; bg = ndi.zoom(ndi.median_filter(s4, 41), 4, order=1)[:len(im), :len(im)]; bad = ndi.binary_dilation(abs(im-bg) > sp, iterations=6)
    if exclude is not None: bad |= exclude
    w = G((~bad).astype(float), blur_um/px); z = G(np.where(bad, 0, im), blur_um/px)/(w+1e-9); ok = w > .35; z = unshade(z, ok); t = threshold_otsu(z[ok]); a = z > t; va, vb = z[ok & a], z[ok & ~a]; f = len(va)/(len(va)+len(vb))
    return dict(bright=ok & a, dark=ok & ~a, ok=ok, z=z, cut=t, share=float(f*(1-f)*(va.mean()-vb.mean())**2/z[ok].var()), contrast=float(100*(va.mean()-vb.mean())/np.median(im)))
def examples(mask, n, r_px, seed=0):
    """Spots well inside an area and apart from each other."""
    d = ndi.distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]; out = []; rng = np.random.default_rng(seed); d = d+rng.random(d.shape)*1e-3; Y, X = np.ogrid[:mask.shape[0], :mask.shape[1]]
    while len(out) < n and d.max() >= r_px: y, x = np.unravel_index(d.argmax(), d.shape); out.append((y, x)); d[(Y-y)**2+(X-x)**2 < (3*r_px)**2] = 0
    return out
def compare(values_a, values_b, p_limit=1e-3):
    """Do the spots in area A differ from those in B? Welch t-test on spot means."""
    a, b = [np.asarray(v, float)[np.isfinite(v)] for v in (values_a, values_b)]
    if min(len(a), len(b)) < 3: return dict(diff=np.nan, p=np.nan, verdict="no data here")
    p = float(ttest_ind(a, b, equal_var=False).pvalue); return dict(diff=float(a.mean()-b.mean()), p=p, verdict="supported" if p < p_limit else "not seen")
