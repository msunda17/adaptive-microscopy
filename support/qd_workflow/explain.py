
"""From a feature seen in SE + BSD to the one measurement that can explain it. Physics rules only."""
import numpy as np
from scipy import ndimage as ndi
G = ndi.gaussian_filter
Z = dict(H=1, C=6, N=7, O=8, Mg=12, Al=13, Si=14, Ti=22, Fe=26, Ni=28, Cu=29, Zn=30, Nb=41, Ag=47, Sn=50, Ta=73, W=74, Au=79, Pb=82)
A = dict(H=1., C=12., N=14., O=16., Mg=24.3, Al=27., Si=28.1, Ti=47.9, Fe=55.8, Ni=58.7, Cu=63.5, Zn=65.4, Nb=92.9, Ag=107.9, Sn=118.7, Ta=180.9, W=183.8, Au=197., Pb=207.2)

# ---------- physics ----------
def bse_yield(w):                                   # w: weight fractions. Reuter's fit for backscatter yield
    return sum(f*(-.0254+.016*Z[e]-1.86e-4*Z[e]**2+8.3e-7*Z[e]**3) for e, f in w.items())
def electron_range_um(w, density, kv):              # Kanaya-Okayama range: roughly how far EDS blurs
    z = sum(f*Z[e] for e, f in w.items()); a = sum(f*A[e] for e, f in w.items()); return .0276*a*kv**1.67/(z**.889*density)
def seen_by_eds(w): s = {e: f for e, f in w.items() if e != "H"}; t = sum(s.values()); return {e: f/t for e, f in s.items()}   # EDS cannot see hydrogen

# ---------- step 0: the material decides the menu ----------
def plan_tools(m):
    """m: dict(parts=[dict(name, w, density, gpa)], kv) or {} if unknown. Returns {tool: (use?, reason)} and the numbers behind it."""
    if not m.get("parts"):
        return dict(AFM=(True, "shape can be tested on any solid surface"), EDS=(True, "material unknown: start with one quick spectrum to learn the elements"), FIRE=(True, "stiffness unknown: try it on one feature first")), dict(range_um=None, bsd=None)
    P = m["parts"]; R = max(electron_range_um(p["w"], p["density"], m["kv"]) for p in P); y = [bse_yield(p["w"]) for p in P]; bsd = 100*(max(y)-min(y))/min(y)
    el = [seen_by_eds(p["w"]) for p in P]; diff = max(abs(a.get(e, 0)-b.get(e, 0)) for a in el for b in el for e in set(a) | set(b)); g = [p["gpa"] for p in P]; ratio = max(g)/min(g)
    eds = (True, (f"elements differ by up to {100*diff:.0f}%" if len(P) > 1 else "can reveal foreign elements")+f"; blurs over about {R:.1f} um") if diff > .02 or len(P) == 1 else (False, "the parts contain the same elements once hydrogen is ignored")
    fire = (True, f"soft (down to {min(g):g} GPa) and stiffness differs {ratio:.0f}x") if min(g) < 10 and ratio > 1.5 else (False, f"too stiff ({min(g):g} GPa or more)" if min(g) >= 10 else "the parts are equally stiff")
    return dict(AFM=(True, "shape can be tested on any solid surface"), EDS=eds, FIRE=fire), dict(range_um=R, bsd=bsd)

# ---------- clues: is the feature different from its surroundings? ----------
CLEAR = 4.                                          # robust standard deviations away from what random places of the same shape give
def _shape(M):
    ys, xs = np.nonzero(M); g, w = 3, max(8, int(.35*np.sqrt(M.sum()))); p = g+w+2; S = np.pad(M[ys.min():ys.max()+1, xs.min():xs.max()+1], p)
    return S, ndi.binary_dilation(S, iterations=g+w) & ~ndi.binary_dilation(S, iterations=g), ys.min()-p, xs.min()-p
def _diff(v, S, R, flat=None):
    ok = np.isfinite(v); a, b = S & ok, R & ok
    if a.sum() < .8*S.sum() or b.sum() < .4*R.sum(): return np.nan
    if flat is not None: a = a & (flat <= np.quantile(flat[a], .4))          # compare brightness only where the surface is nearly level
    return v[a].mean()-v[b].mean()
def clue(v, M, flat=None, n=80, seed=0):
    """Returns (difference, how many robust standard deviations). The scale comes from the same shape dropped at random places."""
    S, R, y0, x0 = _shape(M); H, W = S.shape; N = len(v); P = max(H, W); vp = np.pad(v.astype(float), P, constant_values=np.nan); fp = None if flat is None else np.pad(flat, P, mode="edge")
    cut = lambda a, y, x: a[y+P:y+P+H, x+P:x+P+W]; d = _diff(cut(vp, y0, x0), S, R, None if fp is None else cut(fp, y0, x0))
    if not np.isfinite(d): return np.nan, np.nan
    rng = np.random.default_rng(seed); z = []; tries = 0
    while len(z) < n and tries < 12*n:
        tries += 1; y, x = rng.integers(0, max(N-H, 1)), rng.integers(0, max(N-W, 1))
        if abs(y-y0) < H*.8 and abs(x-x0) < W*.8: continue
        q = _diff(cut(vp, y, x), S, R, None if fp is None else cut(fp, y, x)); z += [q] if np.isfinite(q) else []
    z = np.array(z); s = 1.4826*np.median(abs(z-np.median(z)))+1e-12; return float(d), float((d-np.median(z))/s)

def full_depth(v, M):
    """Height or depth of the deepest part (5%) of a feature against its ring. A pit's average depth understates how much it shades itself."""
    S, R, y, x = _shape(M); P = max(S.shape); c = np.pad(v.astype(float), P, constant_values=np.nan)[y+P:y+P+S.shape[0], x+P:x+P+S.shape[1]]; a, b = c[S & np.isfinite(c)], c[R & np.isfinite(c)]
    return float("nan") if len(a) < 5 or len(b) < 5 else float(min(np.percentile(a, 5)-np.median(b), 0))
def feature_mask(se, total, box):
    """Outline of the largest feature inside a box, taken from BSD or SE, whichever shows it more completely."""
    n = len(total); K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])/6.; w = G(np.random.default_rng(0).normal(size=(600, 600)), 2).std(); best = None; y, x, h = [int(round(v)) for v in box]
    for im in (total, se):
        e = ndi.convolve(im, K); ns = 1.4826*np.median(abs(e-np.median(e)))*w; g = G(im, 2); m = (abs(g-ndi.median_filter(g[::8, ::8], 31).repeat(8, 0).repeat(8, 1)[:n, :n])/ns)[y:y+h, x:x+h]
        l, c = ndi.label(ndi.binary_fill_holes(ndi.binary_closing(np.pad(m > max(8, .25*np.percentile(m, 99.5)), 8), iterations=3))[8:-8, 8:-8])
        if c:
            q = l == np.bincount(l.ravel())[1:].argmax()+1
            if best is None or q.sum() > 1.3*best.sum(): best = q
    if best is None: return None
    M = np.zeros((n, n), bool); M[y:y+best.shape[0], x:x+best.shape[1]] = best; return M

def look(relief, total, slope, M, px_um):
    """What SE + BSD say: shape (up or down) and brightness on the level part of the feature."""
    h, zh = clue(relief, M); b, zb = clue(100*total/np.median(total), M, flat=slope); return dict(shape=h, z_shape=zh, bright=b, z_bright=zb, size=float(np.sqrt(M.sum())*px_um))

# ---------- choose, measure, check ----------
SHADOW = 2.5                                        # a hole of depth d and width w can look up to SHADOW*d/w darker without any material change
def investigate(c, menu, info, measure, align_um=0.):
    """c: clues. measure(tool) runs a scan and returns {'shape': (value, z), 'depth': nm, 'material': (value, z), 'stiffness': (value, z)}. Returns the log and the conclusions.
    align_um: how well a hidden map lines up with SE. On a live instrument the scan is centred on the feature, so use 0."""
    use = {t: v[0] for t, v in menu.items()}; log, ans = [], dict(shape="not checked", material="not checked", stiffness="not checked" if use["FIRE"] else "not relevant"); done = set(); seen = {}
    up, br = abs(c["z_shape"]) > CLEAR, abs(c["z_bright"]) > CLEAR; small = info["range_um"] is not None and c["size"] < info["range_um"]
    if not use["EDS"]: ans["material"] = "EDS cannot tell these materials apart"
    elif small: ans["material"] = f"too small for EDS (needs {info['range_um']:.1f} um)"
    def go(t, why):
        r = dict(measure(t)); seen["depth"] = r.pop("depth", seen.get("depth", 0.)); done.add(t); log.append((t, why)); seen.update(r)
        for q, (v, z) in r.items(): ans[q] = "unresolved" if not np.isfinite(z) else "supported" if abs(z) > CLEAR else "not seen"
    eds_ok = use["EDS"] and not small; word = "higher" if c["shape"] > 0 else "lower"
    if not up and not br: return log, ans, "nothing clear in SE + BSD: leave it"
    if use["FIRE"] and br: go("FIRE", "brightness differs on a soft sample: stiffness and height in one scan"+(f"; predicts {word}" if up else ""))
    elif up: go("AFM", f"BSD predicts {word}")
    elif eds_ok: go("EDS", "brightness differs but the surface looks level")
    else: go("AFM", "brightness differs and EDS cannot resolve it: rule shape in or out")
    if br and eds_ok and "EDS" not in done:          # could the brightness simply be shadow in a hole?
        d, z = seen.get("shape", (0, 0)); hole = np.isfinite(z) and z < -CLEAR and c["bright"] < 0; deep = max(abs(d), abs(np.nan_to_num(seen.get("depth", 0.)))); allow = 100*SHADOW*deep/1000/c["size"] if hole else 0.
        if abs(c["bright"]) > allow: go("EDS", "brightness is more than shape can explain")
    if not any(v == "supported" for v in ans.values()):   # prediction failed: try what is left
        for t, ok in (("AFM", "shape" not in seen), ("EDS", eds_ok and "EDS" not in done), ("FIRE", use["FIRE"] and "FIRE" not in done)):
            if ok and not any(v == "supported" for v in ans.values()): go(t, "first idea failed: test the next one")
    if ans["material"] == "not checked" and "EDS" not in done and br and eds_ok: ans["material"] = "not checked: shadow in the hole can explain the brightness"
    hit = [q for q, v in ans.items() if v == "supported"]
    if hit: return log, ans, " + ".join(hit)
    if any(ans[q] == "unresolved" for q in ("shape", "stiffness")): return log, ans, "no data here"
    if align_um and c["size"] < 2*align_um: return log, ans, "not settled: smaller than the alignment can follow"
    return log, ans, "unexplained by these tools"
