"""SE-only version of areas3.pick_both: the same spot-by-spot picker, with the BSD-based clues left out.
The second channel that BSD total plays in pick_both is taken by a smoothed SE image. Height (slope) and material (BSD brightness) are unknown, so every pick is typed 'SE only'."""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter as G
from scipy import ndimage as ndi
from areas2 import pick_areas, overlap
from areas3 import _band, measure, _run
from select_areas import kmeans, silhouette
from det import mad
STRONG = 90
def pick_se(se, parallel=True, smooth=2.0):
    se = np.asarray(se, float); S2 = G(se, smooth*len(se)/1000); names = ['SE', 'SE smoothed']; ims = [se, S2]
    if parallel:
        with ProcessPoolExecutor(2) as ex: R = list(ex.map(_run, ims))
    else: R = [_run(a) for a in ims]
    L = R[0]['regions']; b = lambda a: a-G(a, .17*len(a)); ch = dict(se=_band(se)**2, bsd=_band(S2)**2, slope=np.zeros_like(se), material=b(S2)); out = []
    for nm, r in zip(names, R):
        for p in r['picks']:
            if p['kind'] != 'unusual': continue
            hit = [o for o in out if overlap(p['box'], o['box']) > .25]
            if hit:
                o = hit[0]; o['found_by'].add(nm); o['z'] = max(o['z'], p['z'])
                if p['box'][2] > o['box'][2] and p['box'][2] < 2.5*o['box'][2]: o['box'] = p['box']
            else: out.append(dict(kind='unusual', box=p['box'], z=p['z'], found_by={nm}, why=p['why']))
    for o in out:
        e = measure(ch, o['box'], L); o['evidence'] = e; strong = max(e['se'], e['bsd']) >= STRONG
        o['type'], o['next'], o['witnesses'] = ('SE only', 'BSD or SEM at a tilt first', 2 if min(e['se'], e['bsd']) >= 75 and strong else 1) if strong else ('weak', 'skip unless time is left', 0)
        o['score'] = min(e['se'], e['bsd'])
    out.sort(key=lambda o: (-o['witnesses'], -o['score'], -o['z']))
    for i, o in enumerate(out, 1): o['label'] = str(i)
    sp, q, SL = spots_se(se); n = len(L); groups = []
    for g in range(q):
        m = [o for o in sp if o['group'] == g]
        if len(m) < 5: continue
        V = np.array([(np.arcsinh(o['se']/4), np.log(o['size'])) for o in m]); V = (V-np.median(V, 0))/np.maximum([mad(c) for c in V.T], .05); o = m[int((V**2).sum(1).argmin())]
        h = max(3.5*o['size'], .05*n); s0 = np.median([o['se'] for o in m])
        groups.append(dict(kind='group', label='G%d' % (g+1), group=g, count=len(m), box=(float(np.clip(o['y']-h/2, 0, n-h)), float(np.clip(o['x']-h/2, 0, n-h)), float(h)), bsd=float(s0), slope=0., why=('bright' if s0 > 0 else 'dark')+' in SE'))
    return dict(picks=out, groups=groups, spots=sp, spot_map=SL, normal=[p for p in R[0]['picks'] if p['kind'] in ('unit', 'typical', 'border')], regions=L, channels=ch)
def spots_se(se, kmax=4):
    """As areas3.spots, but spots are outlined in smoothed SE and grouped by SE brightness and size."""
    n = len(se); f = n/1000; b = lambda a: G(a, 1.5*f)-G(ndi.median_filter(a[::4, ::4], 25).repeat(4, 0).repeat(4, 1)[:n, :n], 3*f)
    t = b(np.asarray(se, float)); t = t/mad(t); L = np.zeros((n, n), int); k = 0
    for sg in (1, -1):
        l, m = ndi.label(ndi.binary_opening(sg*t > 4, iterations=max(int(2*f), 1))); L[l > 0] = l[l > 0]+k; k += m
    out = []
    for i, q in enumerate(ndi.find_objects(L), 1):
        if q is None: continue
        m = L[q] == i; a = m.sum(); ys, xs = q
        if a < 30*f*f or a > .02*n*n or min(ys.start, xs.start) < 3 or max(ys.stop, xs.stop) > n-3: continue
        c = ndi.binary_erosion(m, iterations=2); c = c if c.sum() > 8 else m
        out.append(dict(id=i, y=(ys.start+ys.stop)/2, x=(xs.start+xs.stop)/2, size=float(np.sqrt(a)), bsd=0., slope=0., se=float(t[q][c].mean())))
    best = (.5, np.zeros(len(out), int), 1)
    if len(out) >= 12:
        X = np.array([(np.arcsinh(o['se']/4), np.log(o['size'])) for o in out]); Z = X/X.std(0)
        for q in range(2, kmax+1):
            _, l, _ = kmeans(Z, q); s1 = silhouette(Z, l)
            if s1 > best[0]+.02 and np.bincount(l, minlength=q).min() >= 5: best = (s1, l, q)
    for o, l in zip(out, best[1]): o['group'] = int(l)
    return out, best[2], L
