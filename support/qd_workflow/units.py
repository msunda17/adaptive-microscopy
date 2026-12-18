"""Which repeating unit should be scanned? A whole, clean, typical one. If several are good enough, the one whose frame can also hold another picked feature, then the one nearest the middle."""
import numpy as np
from areas2 import look, mad
BODY = .45          # radius of a unit, in unit spacings
HALF = .62          # half width of the frame around one unit, in unit spacings
CLEAN = .05         # a unit is clean if other picked features cover less than this part of it
TYPICAL = 1.5       # good enough: within this many times the usual unit-to-unit variation (rms over eight measures)
ODD = 3.            # further away than this: report the unit itself as unusual
GROW = 1.25         # a shared frame may be this much wider than the unit frame
MAX_SCAN_UM = 24.   # widest single scan. Placeholder: the widest AFM scan in the data set, not the scanner limit
REPEATS = 3         # number of units to measure before the answer is applied to the rest
def _join(a, b):
    y0, x0, y1, x1 = min(a[0], b[0]), min(a[1], b[1]), max(a[0]+a[2], b[0]+b[2]), max(a[1]+a[2], b[1]+b[2]); return y0, x0, y1, x1
def choose_unit(x, centres, spacing, others, um, survey_um=10., heights=None):
    """x: image in units of its own noise. centres: (row, column) of every unit. others: [(label, (row, column, side))] of the unusual features, all in pixels.
    heights: optional {label: height range, 'unit': height range}; a feature more than 3 times higher or lower than the unit doesn't share its frame.
    Returns the chosen unit, the repeats, the odd ones, and a table with the reason for every unit."""
    n = len(x); k = um/n; R = float(spacing); h = HALF*R; r = BODY*R; Y, X = np.ogrid[:n, :n]; cov = np.zeros((n, n), bool)
    for _, (a, b, s) in others: cov[int(max(a, 0)):int(a+s), int(max(b, 0)):int(b+s)] = True
    T = []
    for i, (a, b) in enumerate(np.asarray(centres, float)):
        whole = a-h >= 0 and b-h >= 0 and a+h <= n and b+h <= n; body = (Y-a)**2+(X-b)**2 <= r*r; T.append(dict(id=i, y=a, x=b, whole=bool(whole), covered=float(cov[body].mean())))
    F = look(x, int(R) | 1); V = np.array([F[int(min(t["y"], n-1)), int(min(t["x"], n-1))] for t in T]); ref = np.array([t["whole"] and t["covered"] < CLEAN for t in T])
    if ref.sum() < 3: ref = np.array([t["whole"] for t in T])
    m = np.median(V[ref], 0); s = np.maximum([mad(c) for c in V[ref].T], .06)
    for t, v in zip(T, V): t["distance"] = float(np.sqrt(np.mean(np.clip((v-m)/s, -8, 8)**2)))
    for t in T:
        own = (t["y"]-h, t["x"]-h, 2*h); t["box"] = own; t["shares"] = None
        t["status"] = "cut by the image edge" if not t["whole"] else "another feature lies on it" if t["covered"] >= CLEAN else "odd one out: measure it separately" if t["distance"] > ODD else "good" if t["distance"] <= TYPICAL else "not typical enough"
        if t["status"] != "good": continue
        limit = min(max(survey_um/k, GROW*2*h), MAX_SCAN_UM/k); best = None
        for lab, b in others:
            y0, x0, y1, x1 = _join((t["y"]-r, t["x"]-r, 2*r), b); side = max(y1-y0, x1-x0, 2*h)
            if side > limit or side > n: continue
            if heights and lab in heights and "unit" in heights and not 1/3 <= heights[lab]/max(heights["unit"], 1e-9) <= 3: continue
            cy, cx = np.clip((y0+y1)/2, side/2, n-side/2), np.clip((x0+x1)/2, side/2, n-side/2); box = (cy-side/2, cx-side/2, side)
            if best is None or side < best[1][2]: best = (lab, box)
        if best: t["shares"], t["box"] = best
    for t in T: t["off_centre"] = float(np.hypot(t["y"]-n/2, t["x"]-n/2)/n)
    good = sorted([t for t in T if t["status"] == "good"], key=lambda t: (t["shares"] is None, t["off_centre"]))      # small differences in typicality mean nothing; images are least distorted in the middle
    return dict(chosen=good[0] if good else None, repeats=sorted(good[1:], key=lambda t: t["distance"])[:REPEATS-1], odd=[t for t in T if t["status"].startswith("odd")], table=T, height_checked=bool(heights))
