
"""Pick areas from SE and four-quadrant BSD together. Boxes are (y, x, side) in pixels of a square image."""
import time, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter as G, uniform_filter as U
from scipy import ndimage as ndi
from areas2 import pick_areas, overlap, regions
from select_areas import kmeans, silhouette
from det import mad

def bsd_channels(q, smooth=1.0):
    """Four quadrants -> total brightness (material, but also depth) and size of the local slope. Opposite pairs were measured on this instrument: SW-SE and NW-NE."""
    q = {k: G(np.asarray(v, float), smooth) for k, v in q.items()}; T = sum(q.values()); d1 = (q['SW']-q['SE'])/T; d2 = (q['NW']-q['NE'])/T
    b = lambda a: a-G(a, .17*len(a)); return T, np.hypot(b(d1), b(d2))

def _band(a): n = len(a)/1000; return G(a, 1.5*n)-G(a, 40*n)
def _run(a): return pick_areas(a)

def measure(ch, box, L):
    """Percentile of this box among same-size areas of the same region: detail in SE, slope and total BSD, and mean total BSD (distance from the region's usual brightness)."""
    y, x, h = box; n = len(L); w = max(int(h), 15); cy, cx = int(y+h/2), int(x+h/2); st = max(w//4, 4); c = np.arange(w//2, n-w//2, st); g = np.ix_(c, c); same = L[g] == L[min(cy, n-1), min(cx, n-1)]
    if same.sum() < 12: same[:] = True
    out = {}
    for k, a in ch.items():
        m = U(a, w); v = m[g][same]; p = m[cy, cx]
        if k == 'material': v0 = np.median(v); out['sign'] = 'brighter' if p > v0 else 'darker'; v, p = abs(v-v0), abs(p-v0)
        out[k] = float((v < p).mean()*100)
    return out

def verdict(e, strong=90, support=75):
    """Two witnesses: one signal strong and the other at least supporting. Both limits are percentiles and are choices, not fitted values."""
    b = max(e['bsd'], e['slope'], e['material']); both = max(e['se'], b) >= strong and min(e['se'], b) >= support
    shape = max(e['slope'], e['bsd']) >= support; bright = e['material'] >= strong and max(e['se'], e['bsd']) >= 50   # a smooth drift with no detail does not count
    if max(e['se'], e['bsd'], e['slope']) < strong and not bright: return 'weak', 'skip unless time is left', 0
    if bright and shape: kind, nxt = 'shape + BSD brightness', 'AFM first, then EDS'
    elif bright: kind, nxt = 'flat, BSD brightness differs', 'EDS or FIRE'
    elif shape: kind, nxt = 'shape', 'AFM'
    else: kind, nxt = 'SE only', 'low priority: surface film, charging or fine edge'
    return kind, nxt, 2 if both else 1

def pick_both(se, quads, parallel=True):
    T, S = bsd_channels(quads); names = ['SE', 'BSD']; ims = [np.asarray(se, float), T]
    if parallel:
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(_run, ims))
    else: R = [_run(a) for a in ims]
    L = R[0]['regions']; b = lambda a: a-G(a, .17*len(a))
    ch = dict(se=_band(se)**2, bsd=_band(T)**2, slope=S**2, material=b(T)); out = []
    for nm, r in zip(names, R):
        for p in r['picks']:
            if p['kind'] != 'unusual': continue
            hit = [o for o in out if overlap(p['box'], o['box']) > .25]
            if hit:
                o = hit[0]; o['found_by'].add(nm); o['z'] = max(o['z'], p['z'])
                if p['box'][2] > o['box'][2] and p['box'][2] < 2.5*o['box'][2]: o['box'] = p['box']
            else: out.append(dict(kind='unusual', box=p['box'], z=p['z'], found_by={nm}, why=p['why']))
    for o in out:
        o['evidence'] = measure(ch, o['box'], L); o['type'], o['next'], o['witnesses'] = verdict(o['evidence'])
        e = o['evidence']; o['score'] = min(e['se'], max(e['bsd'], e['slope'], e['material']))          # an area is as good as its weaker witness
    out.sort(key=lambda o: (-o['witnesses'], -o['score'], -o['z']))
    for i, o in enumerate(out, 1): o['label'] = str(i)
    # the common things: one typical example of every group of spots, groups found from BSD
    sp, q, _, SL = spots(se, quads); n = len(L); groups = []
    for g in range(q):
        m = [o for o in sp if o['group'] == g]
        if len(m) < 5: continue
        V = np.array([(np.arcsinh(o['bsd']/4), np.arcsinh(o['slope']/4), np.log(o['size'])) for o in m]); V = (V-np.median(V, 0))/np.maximum([mad(c) for c in V.T], .05); o = m[int((V**2).sum(1).argmin())]
        h = max(3.5*o['size'], .05*n); b0, s0 = np.median([o['bsd'] for o in m]), np.median([o['slope'] for o in m])
        groups.append(dict(kind='group', label='G%d' % (g+1), group=g, count=len(m), box=(float(np.clip(o['y']-h/2, 0, n-h)), float(np.clip(o['x']-h/2, 0, n-h)), float(h)), bsd=float(b0), slope=float(s0), why=('bright' if b0 > 0 else 'dark')+' in BSD, '+('steep sides' if s0 > 5 else 'little slope')))
    return dict(picks=out, groups=groups, spots=sp, spot_map=SL, normal=[p for p in R[0]['picks'] if p['kind'] in ('unit', 'typical', 'border')], regions=L, channels=ch)

def spots(se, quads, kmax=4):
    """Outline small bright and dark spots in total BSD and group them by BSD brightness and slope only. No labels, no AFM, no FIRE."""
    n = len(se); f = n/1000; T, S = bsd_channels(quads)
    b = lambda a: G(a, 1.5*f)-G(ndi.median_filter(a[::4, ::4], 25).repeat(4, 0).repeat(4, 1)[:n, :n], 3*f)
    t = b(T); t = t/mad(t); e = b(np.asarray(se, float)); e = e/mad(e); sl = G(S, 1.5*f); sl = (sl-np.median(sl))/mad(sl); L = np.zeros((n, n), int); k = 0
    for sg in (1, -1):
        l, m = ndi.label(ndi.binary_opening(sg*t > 4, iterations=max(int(2*f), 1))); L[l > 0] = l[l > 0]+k; k += m
    out = []
    for i, q in enumerate(ndi.find_objects(L), 1):
        if q is None: continue
        m = L[q] == i; a = m.sum(); ys, xs = q
        if a < 30*f*f or a > .02*n*n or min(ys.start, xs.start) < 3 or max(ys.stop, xs.stop) > n-3: continue
        c = ndi.binary_erosion(m, iterations=2); c = c if c.sum() > 8 else m
        out.append(dict(id=i, y=(ys.start+ys.stop)/2, x=(xs.start+xs.stop)/2, size=float(np.sqrt(a)), bsd=float(t[q][c].mean()), slope=float(sl[q][m].mean()), se=float(e[q][c].mean())))
    best = (.5, np.zeros(len(out), int), 1)
    if len(out) >= 12:
        X = np.array([(np.arcsinh(o['bsd']/4), np.arcsinh(o['slope']/4)) for o in out]); Z = X/X.std(0)
        for q in range(2, kmax+1):
            _, l, _ = kmeans(Z, q); s1 = silhouette(Z, l)
            if s1 > best[0]+.02 and np.bincount(l, minlength=q).min() >= 5: best = (s1, l, q)
    for o, l in zip(out, best[1]): o['group'] = int(l)
    return out, best[2], best[0], L
