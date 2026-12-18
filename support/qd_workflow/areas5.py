
"""Combine nearby picks into fewer scan areas, only when their size and height are similar. Boxes are (y, x, side) in pixels; um is the image width in micrometres."""
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter as G
_K = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])/6.; _W = np.random.default_rng(0).normal(size=(600, 600))

def feature_strength(im, box):
    """Strongest local feature in the box compared with pixel noise, after removing any smooth change from bright to dark."""
    y, x, h = [int(round(v)) for v in box]; a = im[y:y+h, x:x+h]; e = ndi.convolve(im, _K)[y:y+h, x:x+h]; ns = 1.4826*np.median(abs(e-np.median(e))); yy, xx = np.mgrid[:a.shape[0], :a.shape[1]]/h-.5
    B = np.stack([yy**i*xx**j for i in range(4) for j in range(4-i)], -1).reshape(-1, 10); r = (a.ravel()-B@np.linalg.lstsq(B, a.ravel(), rcond=None)[0]).reshape(a.shape)
    return max([float(np.percentile(abs(G(r, s)/(ns*G(_W, s).std()))[2:-2, 2:-2], 99)) for s in (1.5, 3, 5) if 6*s <= h] or [0])

def scan_time(side_um, pixel_um=.048, lines_per_s=1., setup_s=120.): return setup_s+side_um/pixel_um/lines_per_s
def join(boxes, n):
    y0, x0 = min(b[0] for b in boxes), min(b[1] for b in boxes); y1, x1 = max(b[0]+b[2] for b in boxes), max(b[1]+b[2] for b in boxes); h = min(max(y1-y0, x1-x0), n)
    return (float(np.clip((y0+y1-h)/2, 0, n-h)), float(np.clip((x0+x1-h)/2, 0, n-h)), float(h))
def gap(a, b): return max(max(a[0], b[0])-min(a[0]+a[2], b[0]+b[2]), max(a[1], b[1])-min(a[1]+a[2], b[1]+b[2]), 0)

def relief(q, smooth=1.):
    """Relative height map from the BSD slopes. It has no units: only ratios between features in one image mean anything."""
    q = {k: G(np.asarray(v, float), smooth) for k, v in q.items()}; T = sum(q.values()); n = len(T); d1 = (q['SW']-q['SE'])/T; d2 = (q['NW']-q['NE'])/T; d1 = d1-G(d1, .17*n); d2 = d2-G(d2, .17*n)
    P = lambda a: np.pad(a, n//2, mode='reflect'); gy, gx = P((d1+d2)/2**.5), P((d1-d2)/2**.5); f = 2*np.pi*np.fft.fftfreq(len(gy)); fy, fx = np.meshgrid(f, f, indexing='ij'); w = fy**2+fx**2; w[0, 0] = 1
    z = np.real(np.fft.ifft2((-1j*fy*np.fft.fft2(gy)-1j*fx*np.fft.fft2(gx))/w))[n//2:n//2+n, n//2:n//2+n]; return z-G(z, .06*n)
def _cut(a, b): y, x, h = [int(round(v)) for v in b]; return a[y:y+h, x:x+h]
def height_range(rel, box): return float(np.subtract(*np.percentile(_cut(rel, box), [99, 1])))
def feature_size(se, total, box):
    """Side of a square with the same area as the largest single feature in the box, in pixels."""
    n = len(total); best = 0
    for im in (se, total):
        e = ndi.convolve(im, _K); ns = 1.4826*np.median(abs(e-np.median(e)))*G(_W, 2).std(); g = G(im, 2); m = _cut(abs(g-ndi.median_filter(g[::8, ::8], 31).repeat(8, 0).repeat(8, 1)[:n, :n])/ns, box)
        l, c = ndi.label(ndi.binary_fill_holes(ndi.binary_closing(np.pad(m > max(8, .25*np.percentile(m, 99.5)), 8), iterations=3)))
        if c: best = max(best, np.bincount(l.ravel())[1:].max())
    return float(best**.5)

def combine(P, se, quads, um, size_ratio=2., height_ratio=3., max_um=24., near=.5, min_strength=15., **scan):
    """A big feature gets a scan of its own. Two areas are joined only if every feature in them is alike (size within `size_ratio`, height within `height_ratio`),
    they are close, the joint square fits `max_um`, one scan is quicker than two, and the joint square does not run into an unlike feature."""
    total = sum(np.asarray(v, float) for v in quads.values()); rel = relief(quads); n = len(se); k = um/n; t = lambda b: scan_time(b[2]*k, **scan); items, dropped = [], []
    for p in P['picks']:
        if p['type'] == 'weak': continue
        p['strength'] = max(feature_strength(se, p['box']), feature_strength(total, p['box'])); p['size'] = feature_size(se, total, p['box']); p['height'] = height_range(rel, p['box'])
        (items if p['strength'] >= min_strength else dropped).append(p)
    r = lambda a, b: max(a, b)/max(min(a, b), 1e-9); alike = lambda a, b: r(a['size'], b['size']) <= size_ratio and r(a['height'], b['height']) <= height_ratio
    hits = lambda b, p: max(0, min(b[0]+b[2], p['box'][0]+p['box'][2])-max(b[0], p['box'][0]))*max(0, min(b[1]+b[2], p['box'][1]+p['box'][2])-max(b[1], p['box'][1]))/p['box'][2]**2
    areas = [dict(box=p['box'], members=[p]) for p in items]; before = sum(t(a['box']) for a in areas); why = {}
    for i, a in enumerate(items):
        for b in items[:i]:
            c = join([a['box'], b['box']], n); key = '+'.join(sorted([a['label'], b['label']]))
            why[key] = 'too far apart' if gap(a['box'], b['box']) > near*max(a['box'][2], b['box'][2]) else f"size x{r(a['size'], b['size']):.1f}, height x{r(a['height'], b['height']):.1f}: "+('alike' if alike(a, b) else 'not alike')
    while True:
        best = (0, None)
        for i in range(len(areas)):
            for j in range(i):
                A, B = areas[i], areas[j]; a, b = A['box'], B['box']; c = join([a, b], n); save = t(a)+t(b)-t(c); m = A['members']+B['members']
                if save <= best[0] or gap(a, b) > near*max(a[2], b[2]) or c[2]*k > max_um: continue
                if not all(alike(p, q) for p in m for q in m): continue
                if any(hits(c, p) > .1 and not all(alike(p, q) for q in m) for p in items if not any(p is q for q in m)): continue
                best = (save, (i, j, c))
        if best[1] is None: break
        i, j, c = best[1]; m = areas[i]['members']+areas[j]['members']; areas = [a for q, a in enumerate(areas) if q not in (i, j)]+[dict(box=c, members=m)]
    # typical spots: only separate spots count, not pieces of a big feature; an area covers a group only if its features are like those spots
    within = lambda o, b: b[0] <= o['y'] <= b[0]+b[2] and b[1] <= o['x'] <= b[1]+b[2]; whole = lambda o, b: b[0]+.6*o['size'] < o['y'] < b[0]+b[2]-.6*o['size'] and b[1]+.6*o['size'] < o['x'] < b[1]+b[2]-.6*o['size']
    for g in P['groups']:
        sp = [o for o in P['spots'] if o['group'] == g['group']]; free = [o for o in sp if not any(within(o, p['box']) and p['size'] > 2*size_ratio*o['size'] for p in items)]
        if len(free) < 5: g['status'] = 'left out: mostly pieces of a bigger feature'; continue
        sz = np.median([o['size'] for o in free]); h = max(3.5*sz, .05*n); B = lambda o: (float(np.clip(o['y']-h/2, 0, n-h)), float(np.clip(o['x']-h/2, 0, n-h)), float(h)); small = lambda o: (max(o['y']-o['size'], 0), max(o['x']-o['size'], 0), min(2*o['size'], n-max(o['y'], o['x'])+o['size']))
        me = dict(size=sz, height=float(np.median([height_range(rel, small(o)) for o in free]))); g['size'], g['height'] = me['size'], me['height']
        hit = [a for a in areas if any(whole(o, a['box']) for o in free) and all(alike(me, p) for p in a['members'])]
        if hit: g['status'] = 'already inside '; [a.setdefault('groups', []).append(g['label']) for a in hit]; continue
        V = np.array([(np.arcsinh(o['bsd']/4), np.arcsinh(o['slope']/4), np.log(o['size'])) for o in free]); dev = (((V-np.median(V, 0))/(V.std(0)+1e-9))**2).sum(1)**.5
        crowd = np.array([sum(within(q, B(o)) for q in P['spots'])-1+3*any(hits(B(o), p) > 0 or within(o, p['box']) for p in items) for o in free]); o = free[int((dev+1.0*crowd).argmin())]; b = B(o)     # typical and alone
        if max(feature_strength(se, b), feature_strength(total, b)) < min_strength: g['status'] = 'left out: not visible enough'; continue
        g['status'] = 'own area'; areas.append(dict(box=b, members=[], groups=[g['label']]))
    areas.sort(key=lambda a: min([int(m['label']) for m in a['members']] or [99]))
    for i, a in enumerate(areas): a['label'] = chr(65+i); a['time'] = t(a['box'])
    return dict(areas=areas, dropped=dropped, before=before, after=sum(a['time'] for a in areas), kept=items, why=why, relief=rel)
