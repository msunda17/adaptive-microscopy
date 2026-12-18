
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.feature import canny, match_template, hessian_matrix, hessian_matrix_eigvals
from skimage.filters import threshold_otsu, apply_hysteresis_threshold
from skimage.measure import label, regionprops
from skimage.morphology import skeletonize, remove_small_objects
from skimage.transform import probabilistic_hough_line, hough_circle, resize
mad = lambda a: 1.4826*np.median(np.abs(a-np.median(a)))+1e-9
G = ndi.gaussian_filter

class Prep:
    """Work shared by all detectors: remove slow shading, put brightness in units of pixel noise, find thin lines."""
    def __init__(s, im):
        im = np.asarray(im, float); n, m = im.shape; yy, xx = np.mgrid[:n, :m]; B = np.stack([np.ones_like(im), xx/m, yy/n], -1).reshape(-1, 3); v = im.ravel(); w = np.ones(len(v))
        for _ in range(6): c = np.linalg.lstsq(B[::7]*w[::7, None], v[::7]*w[::7], rcond=None)[0]; r = v-B@c; w = 1/np.sqrt(1+(r/(1.5*mad(r)))**2)
        s.memo = {}; s.shape = im.shape; s.noise = mad(ndi.convolve(im, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])/6.0)); s.a = (r-np.median(r)).reshape(im.shape)/s.noise; s.range = np.subtract(*np.percentile(G(s.a, 2), [99.5, .5])); s.local = s.a-ndi.median_filter(G(s.a, 2)[::4, ::4], 25).repeat(4, 0).repeat(4, 1)[:n, :m]
        s.yy, s.xx = yy, xx; lo, hi = [], []
        for sg in (1.5, 2.5):
            ev = hessian_matrix_eigvals(hessian_matrix(s.a, sigma=sg, order='rc', use_gaussian_derivatives=False)); lo.append(-ev[1]*sg**2*(abs(ev[1]) > 1.6*abs(ev[0]))); hi.append(ev[0]*sg**2*(abs(ev[0]) > 1.6*abs(ev[1])))
        s.bright_line, s.dark_line = np.maximum(*lo).clip(0), np.maximum(*hi).clip(0)
        ref = hessian_matrix_eigvals(hessian_matrix(np.random.default_rng(0).normal(size=(256, 256)), sigma=1.5, order='rc', use_gaussian_derivatives=False)); s.line_noise = 2.25*np.percentile(abs(ref), 95)
    def lines(s, which, k=1.6): r = {'bright': s.bright_line, 'dark': s.dark_line, 'any': np.maximum(s.bright_line, s.dark_line)}[which]; return apply_hysteresis_threshold(r, k*s.line_noise, 2*k*s.line_noise)

def item(mask=None, y=None, x=None, size=None, strength=1.0, **k):
    if mask is not None and y is None: q = np.argwhere(mask); y, x = q.mean(0); size = size or np.sqrt(len(q))
    return dict(y=float(y), x=float(x), size=float(size), strength=float(strength), mask=mask, **k)
def once(f):           # each detector runs once per image, however many others ask for its result
    def g(p):
        if f.__name__ not in p.memo: p.memo[f.__name__] = f(p)
        return p.memo[f.__name__]
    g.__name__ = f.__name__; return g
def disc(p, y, x, r): return (p.yy-y)**2+(p.xx-x)**2 <= r*r

def _blobs(p, sign):
    a = sign*p.local; n, m = p.shape; best = np.full(p.shape, -1.0); arg = np.zeros(p.shape); sc = (2, 3, 4.5, 6.5, 9)
    for s in sc: L = -ndi.gaussian_laplace(a, s)*s*s; up = L > best; best[up] = L[up]; arg[up] = s
    pk = np.argwhere((best == ndi.maximum_filter(best, 9)) & (best > max(5*mad(best), 1.1))); out = []; taken = np.zeros(p.shape, bool); sm = G(a, 1)
    for y, x in sorted(pk.tolist(), key=lambda q: -best[q[0], q[1]]):
        s = arg[y, x]; R = int(4*s+5); y0, x0, y1, x1 = max(0, y-R), max(0, x-R), min(n, y+R+1), min(m, x+R+1)
        if taken[y, x] or y0 == 0 or x0 == 0 or y1 == n or x1 == m: continue
        w = sm[y0:y1, x0:x1]; d = np.hypot(p.yy[y0:y1, x0:x1]-y, p.xx[y0:y1, x0:x1]-x); ann = w[(d > 2.4*s+2) & (d < 4*s+4)]; bg = np.median(ann); top = np.median(w[d < max(1.2, .7*s)]); h = top-bg
        if h < 2 or h < 3*mad(ann): continue
        l = label(w > bg+.5*h); q = l == l[y-y0, x-x0] if l[y-y0, x-x0] else None
        if q is None: continue
        r = regionprops(q.astype(int))[0]
        if r.area < 12 or r.solidity < .82 or r.axis_major_length > 1.9*max(r.axis_minor_length, 1) or r.bbox[0] == 0 or r.bbox[1] == 0 or r.bbox[2] == q.shape[0] or r.bbox[3] == q.shape[1]: continue
        if (bg-np.percentile(w[d < 2.4*s+2], 3)) > .55*h: continue                  # a dark lobe next to a bright one is relief, not a particle
        full = np.zeros(p.shape, bool); full[y0:y1, x0:x1] = q; taken |= full; out.append(item(full, y, x, 2*np.sqrt(r.area/np.pi), h))
    return out
@once
def bright_particles(p): o = _blobs(p, 1); return len(o), o
@once
def dark_spots(p): o = _blobs(p, -1); return len(o), o

@once
def relief_bumps(p):
    out = []; seen = np.zeros(p.shape, bool); cand = []
    for s in (2.5, 4, 6):
        sm = G(p.local, s*.6); gx, gy = G(p.local, s, (0, 1))*s, G(p.local, s, (1, 0))*s; g = np.hypot(gx, gy)
        for y, x in np.argwhere((g == ndi.maximum_filter(g, int(3*s))) & (g > max(5*mad(g), 1.0))): cand.append((g[y, x], y, x, s, gy[y, x]/g[y, x], gx[y, x]/g[y, x], sm, g))
    at = lambda f, y, x: f[min(max(int(round(y)), 0), p.shape[0]-1), min(max(int(round(x)), 0), p.shape[1]-1)]
    for v, y, x, s, ny, nx, sm, g in sorted(cand, key=lambda c: -c[0]):
        if seen[y, x]: continue
        d = 1.3*s; bg = np.median([at(sm, y+4.2*s*np.sin(t), x+4.2*s*np.cos(t)) for t in np.arange(0, 6.28, .4)]); hi, lo = at(sm, y+d*ny, x+d*nx)-bg, at(sm, y-d*ny, x-d*nx)-bg
        side = max(at(g, y+3*s*nx, x-3*s*ny), at(g, y-3*s*nx, x+3*s*ny))
        if hi < 1.2 or lo > -1.2 or min(hi, -lo) < .45*max(hi, -lo) or side > .5*v: continue
        m = disc(p, y, x, 2.2*s); seen |= m; out.append(item(m, y, x, 4*s, hi-lo, angle=np.arctan2(ny, nx)))
    st = np.zeros(p.shape, bool)
    for g in _segments(p): st |= _segmask(p, g[3], 5)
    return _one_sided([o for o in out if not st[int(o['y']), int(o['x'])]])
def _one_sided(out):            # real relief is lit from one side: keep the dominant direction, discount what would fall in it by accident
    if len(out) < 2: return 0, []
    A = np.array([o['angle'] for o in out]); d = np.cos(A[:, None]-A[None]) > .8; i = d.sum(0).argmax(); k = [o for o, q in zip(out, d[:, i]) if q]; return max(len(k)-.25*(len(out)-len(k)), 0), k

@once
def rings(p):
    out = []; seen = np.zeros(p.shape, bool); th = np.arange(0, 2*np.pi, 2*np.pi/24); cand = []; a = G(p.local, 1)
    for r in (8, 10, 12.5, 15.5, 19, 23):
        k = int(r+7); yy, xx = np.mgrid[-k:k+1, -k:k+1]; d = np.hypot(yy, xx); on = np.exp(-((d-r)/1.7)**2); off = ((abs(d-r) > 4) & (abs(d-r) < 6.5)).astype(float); K = on/on.sum()-off/off.sum(); from_ = ndi.convolve if k < 4 else None
        F = np.real(np.fft.ifft2(np.fft.fft2(p.local)*np.conj(np.fft.fft2(np.pad(K, ((0, p.shape[0]-2*k-1), (0, p.shape[1]-2*k-1))))))); F = np.roll(F, (k, k), (0, 1))
        for y, x in np.argwhere((F == ndi.maximum_filter(F, 11)) & (F > max(5*mad(F), .8))):
            if min(y, x) < k or y > p.shape[0]-k-1 or x > p.shape[1]-k-1: continue
            f = lambda q: ndi.map_coordinates(a, [y+q*np.sin(th), x+q*np.cos(th)], order=1); ring = np.max([f(r+e) for e in (-1.5, 0, 1.5)], 0); c = ring-np.maximum(f(r-5), f(r+5)); cand.append((F[y, x], (c > .35*np.median(c)).mean()*(np.median(c) > 1.2), y, x, r))
    for v, full, y, x, r in sorted(cand, key=lambda c: -c[0]):
        if full < .85 or seen[y, x]: continue
        m = disc(p, y, x, r+3); seen |= m; out.append(item(m, y, x, 2*r, v))
    return len(out), out

@once
def large_pit(p):
    s = G(p.a, 2.5); z = s-ndi.median_filter(s[::6, ::6], 35, mode='reflect').repeat(6, 0).repeat(6, 1)[:p.shape[0], :p.shape[1]]; l = label(z < -max(4.5*mad(z), 3)); out = []; A = p.a.size
    for r in regionprops(l):
        if not .0035*A < r.area < .06*A or r.solidity < .6: continue
        m = l == r.label; rim = ndi.binary_dilation(m, iterations=9) & ~ndi.binary_dilation(m, iterations=2); drop = np.median(z[rim])-np.median(z[m])
        if drop > 4 and np.median(abs(z[rim])) < .45*drop: out.append(item(m, strength=drop))
    return max([o['strength'] for o in out], default=0)*(len(out) <= 4), out

def _segments(p):
    if hasattr(p, 'segs'): return p.segs
    segs = []; sks = {}; sm1 = G(p.a, 1); L = int(.27*p.shape[0])
    for which in ('bright', 'dark'):
        sk = sks[which] = skeletonize(p.lines(which))
        for (x0, y0), (x1, y1) in probabilistic_hough_line(sk, threshold=45, line_length=L, line_gap=7, rng=0): 
            t = np.arctan2(y1-y0, x1-x0) % np.pi; rho = (y0-p.shape[0]/2)*np.cos(t)-(x0-p.shape[1]/2)*np.sin(t); segs.append((np.hypot(x1-x0, y1-y0), t, rho, (y0, x0, y1, x1), which))
    full = []
    for L0, t, rho, (y0, x0, y1, x1), which in segs:          # follow each piece along its whole line
        q = np.argwhere(sks[which]).astype(float); c = np.array([(y0+y1)/2, (x0+x1)/2]); u = np.array([y1-y0, x1-x0])/L0
        for w in (4, 3, 2.5, 2.5): d = (q-c)@np.array([u[1], -u[0]]); s = q[abs(d) < w]; c = s.mean(0); u = np.linalg.eigh((s-c).T@(s-c))[1][:, 1]
        pos = np.sort((s-c)@u); cuts = np.flatnonzero(np.diff(pos) > 22); runs = np.split(pos, cuts+1); run = max(runs, key=len); a, b = c+run[0]*u, c+run[-1]*u
        if np.ptp(run) < L or len(run) < .6*np.ptp(run): continue
        tt = np.linspace(run[0], run[-1], 80)[:, None]; nv = np.array([u[1], -u[0]]); val = lambda d: ndi.map_coordinates(sm1, (c+tt*u+d*nv).T, order=1, mode='nearest')*(1 if which == 'bright' else -1)
        if np.median(np.max([val(d) for d in (-1, 0, 1)], 0)-np.maximum(val(6), val(-6))) < .9: continue           # the straight edge of a region is not a scratch
        t = np.arctan2(u[0], u[1]) % np.pi; rho = (c[0]-p.shape[0]/2)*np.cos(t)-(c[1]-p.shape[1]/2)*np.sin(t); full.append((np.ptp(run), t, rho, (a[0], a[1], b[0], b[1]), which, len(run)/np.ptp(run)))
    segs = full; keep = []
    for g in sorted(segs, key=lambda g: -g[0]):
        if all(min(abs(g[1]-k[1]), np.pi-abs(g[1]-k[1])) > .09 or min(abs(g[2]-k[2]), abs(g[2]+k[2]) if abs(g[1]-k[1]) > 1.5 else 1e9) > 9 for k in keep): keep.append(g)
    p.segs = keep; return keep
def _segmask(p, seg, w=2.5): y0, x0, y1, x1 = seg; L = np.hypot(y1-y0, x1-x0); u = ((p.xx-x0)*(x1-x0)+(p.yy-y0)*(y1-y0))/L; d = ((p.xx-x0)*(y1-y0)-(p.yy-y0)*(x1-x0))/L; return (abs(d) < w) & (u > -2) & (u < L+2)
def scratches(p):
    out = [item(_segmask(p, g[3]), size=g[0], strength=g[0]/p.shape[0], polarity=g[4], angle=g[1], dens=g[5]) for g in _segments(p)]
    if len(out) > 60: return 0, []
    t = np.array([g[1] for g in _segments(p)]); par = abs(np.mean(np.exp(2j*t))) if len(t) else 0
    return sum(o['strength'] for o in out)*(0 if len(t) > 14 and par > .9 else 1), out

def _curves(p, which):
    b = p.lines(which, 2.0).copy()
    for g in _segments(p): b &= ~_segmask(p, g[3], 5)
    if not hasattr(p, 'compact'):
        p.compact = np.zeros(p.shape, bool)
        for f in (bright_particles, dark_spots, relief_bumps, rings, large_pit):
            for i in f(p)[1]: p.compact |= i['mask']
        p.compact = ndi.binary_dilation(p.compact, iterations=4)
    b &= ~p.compact; b = remove_small_objects(ndi.binary_closing(b, iterations=2), 40); sk = skeletonize(b); l = label(sk, connectivity=2); out = []; R = p.bright_line if which == 'bright' else p.dark_line; sm = G(p.a, 1)*(1 if which == 'bright' else -1)
    for r in regionprops(l):
        if r.area < 70: continue
        q = r.coords-r.coords.mean(0); ev, V = np.linalg.eigh(q.T@q/len(q)); span = np.ptp(q@V[:, 1]); bend = np.sqrt(ev[0])
        nb = ndi.convolve(r.image.astype(int), np.ones((3, 3)))*r.image; holes = label(~np.pad(r.image, 1), connectivity=1).max()-1
        if span < 55 or holes > 12 or bend < 1.8: continue
        m = np.zeros(p.shape, bool); m[tuple(r.coords.T)] = True; band = ndi.binary_dilation(m, iterations=9) & ~ndi.binary_dilation(m, iterations=4); con = np.median(sm[m])-np.percentile(sm[band], 75)
        if con < 1.2: continue          # a true line beats BOTH sides; the edge of a region or the halo of another line does not
        width = 2*np.median(ndi.distance_transform_edt(b)[m]); out.append(item(ndi.binary_dilation(m, iterations=3), size=r.area, strength=con, bend=bend, width=width))
    return out
def cracks(p): o = _curves(p, 'dark'); return sum(i['size'] for i in o)/p.shape[0], o
def fibres(p): o = _curves(p, 'bright'); return sum(i['size'] for i in o)/p.shape[0], o

def grain_boundaries(p):
    best = (0, [])
    for which in ('bright', 'dark'):
        b = ndi.binary_closing(np.pad(p.lines(which, 1.3), 6), iterations=4)[6:-6, 6:-6]
        b = remove_small_objects(b, 250); st = np.zeros(p.shape, bool)
        for g in _segments(p): st |= _segmask(p, g[3], 5)
        l = label(~b, connectivity=1); ok = []
        for r in regionprops(l):
            if 500 < r.area < .16*p.a.size and r.solidity > .78: ok.append(r)
        if len(ok) < 5: continue
        m = np.isin(l, [r.label for r in ok]); edge = ndi.binary_dilation(m, iterations=4) & b; S = m.mean()*np.median([r.solidity for r in ok])*np.clip((.6-(edge & st).sum()/max(edge.sum(), 1))/.25, 0, 1)
        sk = skeletonize(edge); band = ndi.binary_dilation(sk, iterations=9) & ~ndi.binary_dilation(sk, iterations=4); sm = G(p.a, 1)*(1 if which == 'bright' else -1); hi = np.median(sm[sk])-np.percentile(sm[band], 70) if band.any() else 0; S *= np.clip((hi-.5)/.8, 0, 1)
        if S > best[0]: best = (S, [item(edge, size=np.median([np.sqrt(r.area) for r in ok]), strength=S, cells=len(ok))])
    return best

def terraces(p, skip=None):
    s = G(p.a, 2.2); e = canny(p.a, 3, .6, 1.4); e = e if skip is None else e & ~skip; gy, gx = G(p.a, 3, (1, 0)), G(p.a, 3, (0, 1)); g = np.hypot(gx, gy)+1e-9; y, x = np.nonzero(e)
    if len(y) < 150: return 0, []
    ny, nx = gy[y, x]/g[y, x], gx[y, x]/g[y, x]; f = lambda d: ndi.map_coordinates(s, [y+d*ny, x+d*nx], order=1, mode='nearest')
    up, dn = (f(10)+f(7))/2, (f(-10)+f(-7))/2; step = up-dn; ok = (step > 1.0) & (np.maximum(f(4)-up, dn-f(-4)) < .5*step); A = np.arctan2(ny, nx)        # a step stays high on one side; a line comes back down
    h = np.array([(ok & (np.cos(A-t) > .77)).sum() for t in np.arange(0, 6.28, .1)]); t = .1*h.argmax(); good = ok & (np.cos(A-t) > .77); back = (ok & (np.cos(A-t) < -.77)).sum()
    m = np.zeros(p.shape, bool); m[y[good], x[good]] = True; l = label(ndi.binary_dilation(m, iterations=2)); out = []
    for r in regionprops(l):
        n = (m[tuple(r.coords.T)]).sum()
        if n > 45: out.append(item(l == r.label, size=n, strength=1.0))
    tot = sum(o['size'] for o in out); proj = np.sort([o['x']*np.cos(t)+o['y']*np.sin(t) for o in out]); levels = 1+(np.diff(proj) > 18).sum() if len(out) else 0
    return max(tot-1.0*back, 0)/p.shape[0]*(levels >= 3), out

def _two_level(f, p, lo=.05):
    v = f[::4, ::4]; t = threshold_otsu(v); m = f > t; fr = m.mean()
    if not lo < fr < 1-lo: return 0, m
    a, b = v[v > t], v[v <= t]; return (a.mean()-b.mean())/np.sqrt((a.var()+b.var())/2+1e-12), m
def domains(p):
    a = p.a.copy(); pit = large_pit(p)
    if pit[0] > 0:
        pm = ndi.binary_dilation(np.any([i['mask'] for i in pit[1]], 0), iterations=9); a[pm] = np.median(a[ndi.binary_dilation(pm, iterations=14) & ~pm])
    s = G(a, 4); S, m = _two_level(s, p); small = m if m.mean() < .5 else ~m; small = ndi.binary_opening(small, iterations=8, structure=np.ones((3, 3)))
    small = remove_small_objects(small, int(.012*p.a.size))
    if small.mean() < .03: return 0, []
    ed = small ^ ndi.binary_erosion(small, border_value=1); gr = ndi.maximum_filter(np.hypot(G(a, 2.5, (0, 1)), G(a, 2.5, (1, 0))), 9); sharp = np.percentile(gr[ed], 35)*2.5*2.5/max(abs(s[small].mean()-s[~small].mean()), 1e-6); D = abs(s[small].mean()-s[~small].mean())
    l = label(small); return S*(sharp > .55)*(D > 1.5), [item(l == r.label, size=np.sqrt(r.area), strength=D) for r in regionprops(l)]
def texture_domains(p):
    h = abs(p.a-G(p.a, 2.5)); v = G((h > 1.9).astype(float), 8); S, m = _two_level(v, p); m = remove_small_objects(m, int(.012*p.a.size)); c = v[m].mean()-v[~m].mean() if 0 < m.mean() < 1 else 0      # share of rough pixels nearby: a thin line fills little of the neighbourhood, real texture fills it
    l = label(m); return S*(c > .28), [item(l == r.label, size=np.sqrt(r.area), strength=c) for r in regionprops(l)]

def _periodic(p, W=160, step=88):
    if hasattr(p, 'per'): return p.per
    hy = np.hanning(W); w2 = np.outer(hy, hy); wac = np.real(np.fft.ifft2(abs(np.fft.fft2(w2))**2)); wac = np.maximum(wac/wac[0, 0], .05); fy = np.fft.fftfreq(W)[:, None]; fx = np.fft.fftfreq(W)[None]; fr = np.hypot(fy, fx); band = (fr > 1/48) & (fr < 1/6); bins = np.clip((fr*W).round().astype(int), 0, W); c = np.clip(p.local, *np.percentile(p.local, [.5, 99.5])); res = []
    for y in range(0, p.shape[0]-W+1, step):
        for x in range(0, p.shape[1]-W+1, step):
            t = c[y:y+W, x:x+W]; P = abs(np.fft.fft2((t-t.mean())*w2))**2; med = ndi.median(P, bins, np.arange(W+1)); med = ndi.gaussian_filter1d(med, 2); Q = np.where(band, P/(med[bins]+1e-9), 0); E = np.where(band, P, 0); i = np.unravel_index(E.argmax(), E.shape); a1 = np.arctan2(fy[i[0], 0], fx[0, i[1]]); f1 = fr[i]; ang = np.arctan2(np.broadcast_to(fy, E.shape), np.broadcast_to(fx, E.shape)); da = abs((ang-a1+np.pi/2) % np.pi-np.pi/2); off = (da > .6) & (fr > .6*f1) & (fr < 1.7*f1); j = np.unravel_index(np.where(off, E, 0).argmax(), E.shape)
            near = (np.minimum(abs(fy-fy[i[0], 0]), 1) <= 1.5/W) & (abs(fx-fx[0, i[1]]) <= 1.5/W); share = 2*E[near].sum()/E.sum(); near2 = (abs(fy-fy[j[0], 0]) <= 1.5/W) & (abs(fx-fx[0, j[1]]) <= 1.5/W); share2 = 2*E[near2].sum()/E.sum()
            ac = np.real(np.fft.ifft2(P)); ac = np.fft.fftshift(ac/ac[0, 0]/wac); dd = np.hypot(*(np.mgrid[:W, :W]-W/2)); cand = np.where((dd > .75/f1) & (dd < 2.2/f1) & (dd < .4*W) & (ac == ndi.maximum_filter(ac, 5)), ac, 0); again = np.sort(cand.ravel())[-4:].mean()
            res.append(dict(y=y, x=x, again=again, share=share, share2=share2, peak=Q[i], k1=(fy[i[0], 0], fx[0, i[1]]), k2=(fy[j[0], 0], fx[0, j[1]]), period=1/f1))
    p.per = (res, W); return p.per
def _wave(p, k, sg, mask=None):          # how strongly the pattern with frequency k is present around each pixel
    c = p.local if mask is None else p.local*mask; e = c*np.exp(-2j*np.pi*(k[0]*p.yy+k[1]*p.xx)); A = G(e.real, sg)+1j*G(e.imag, sg); return A if mask is None else A/np.maximum(G(mask.astype(float), sg), .2)
def _windows(p, good, ks):
    """Outline of the patterned region: start from the windows that show it, then trim to where the pattern really is."""
    res, W = _periodic(p); m = np.zeros(p.shape, bool); sg = .9*np.median([r['period'] for r in good]); amp = np.zeros(p.shape)
    for r in good: m[r['y']:r['y']+W, r['x']:r['x']+W] = True
    for r in good: amp = np.maximum(amp, np.min([abs(_wave(p, r[k], sg)) for k in ks], 0))
    q = ndi.binary_opening(amp > .42*np.percentile(amp[m], 70), iterations=4); q = remove_small_objects(q, int(.02*p.a.size)); q = ndi.binary_fill_holes(q); return q if q.any() else m
def without_stripes(p, it):
    """Subtract a stripe pattern so that whatever sits on top of it can be found."""
    m = it['mask']; out = p.a.copy(); sg = 1.1*it['period']; ks = it['ks']; W = np.array([abs(_wave(p, k, sg, m)) for k in ks]); w = W**4/((W**4).sum(0)+1e-9)
    for k, wk in zip(ks, w):
        for h in (1, 2, 3):
            kh = (h*k[0], h*k[1])
            if np.hypot(*kh) < .45: out -= m*wk*2*np.real(_wave(p, kh, sg, m)*np.exp(2j*np.pi*(kh[0]*p.yy+kh[1]*p.xx)))
    return out
def lamellae(p):
    res, W = _periodic(p); v = [r['share']*(r['share2'] < .22*r['share']) for r in res]; good = [r for r, s in zip(res, v) if s > .30]; S = np.mean(sorted(v)[-4:]); return S, [item(_windows(p, good, ['k1']), strength=S, ks=[r['k1'] for r in sorted(good, key=lambda r: -r['share'])[:6]], period=np.median([r['period'] for r in good]), angle=np.arctan2(*good[0]['k1'])+np.pi/2)] if good else []
def lattice(p):
    res, W = _periodic(p); v = [min(r['share'], 2.5*r['share2'])*np.clip((r['again']-.12)/.2, 0, 1) for r in res]; good = [r for r, s in zip(res, v) if s > .16]; S = np.mean(sorted(v)[-4:]); return S, [item(_windows(p, good, ['k1', 'k2']), strength=S, period=np.median([r['period'] for r in good]))] if good else []

def large_circle(p):
    q = resize(p.a, (p.shape[0]//2, p.shape[1]//2), anti_aliasing=True); e = canny(q, 2.5, .5, 1.2); rad = np.arange(40, 120, 2)
    if e.sum() < 60: return 0, []
    gy, gx = G(q, 2.5, (1, 0)), G(q, 2.5, (0, 1)); H = hough_circle(ndi.binary_dilation(e), rad); i = np.unravel_index(H.argmax(), H.shape); r, y, x = rad[i[0]], i[1], i[2]; t = np.arange(0, 2*np.pi, np.pi/90); Y, X = y+r*np.sin(t), x+r*np.cos(t); ok = (Y > 1) & (X > 1) & (Y < q.shape[0]-2) & (X < q.shape[1]-2); best = 0
    if ok.sum() > 90:
        for dr in (-2, -1, 0, 1, 2):
            Y, X = y+(r+dr)*np.sin(t[ok]), x+(r+dr)*np.cos(t[ok]); rg = ndi.map_coordinates(gy, [Y, X], order=1)*np.sin(t[ok])+ndi.map_coordinates(gx, [Y, X], order=1)*np.cos(t[ok]); tot = ndi.map_coordinates(np.hypot(gx, gy), [Y, X], order=1); best = max(best, abs(np.mean(np.sign(rg)*(abs(rg) > .7*tot)*(tot > .25))))
    return best, [item(disc(p, 2*y, 2*x, 2*r), 2*y, 2*x, 4*r, best)]

def scan_streaks(p):
    h = p.a-ndi.median_filter(G(p.a, (3, 0)), (9, 1)) if False else p.a; hy = np.diff(h, axis=0); hx = np.diff(h, axis=1); r, c = np.median(hy, 1), np.median(hx, 0); exp = 1.2533*np.sqrt(2)/np.sqrt(p.shape[1]); S = np.sqrt(np.mean(np.clip(r, *np.percentile(r, [1, 99]))**2))/max(np.sqrt(np.mean(np.clip(c, *np.percentile(c, [1, 99]))**2)), exp); rows = abs(r) > 5*exp; m = np.zeros(p.shape, bool); m[1:][rows] = True; return S, [item(m, strength=S)] if rows.any() else []
BANK = {f.__name__: f for f in (bright_particles, dark_spots, relief_bumps, rings, large_pit, scratches, cracks, fibres, grain_boundaries, terraces, domains, texture_domains, lamellae, lattice, large_circle, scan_streaks)}
def run_bank(im): p = Prep(im); return {k: f(p) for k, f in BANK.items()}

COUNT = ('bright_particles', 'dark_spots', 'relief_bumps', 'rings')
LINE = ('scratches', 'cracks', 'fibres')
def score(kind, items, shape):
    if kind in ('scratches',): return sum(i['strength'] for i in items)
    if kind in LINE: return sum(i['size'] for i in items)/shape[0]
    if kind == 'relief_bumps': return _one_sided(items)[0]
    return len(items)
# Set on 120 calibration mixtures (seeds 1000-1119), then frozen before the test on new ones
THRESH = dict(bright_particles=2.5, dark_spots=2.5, relief_bumps=3.4, rings=1.5, large_pit=6, scratches=.6, cracks=.48, fibres=.45, grain_boundaries=.28, terraces=1.2, domains=2.8, texture_domains=4, lamellae=.6, lattice=.24, large_circle=.72, scan_streaks=1.7)

def analyse(im, thresh=None):
    """Run every detector, let region-sized explanations claim what lies inside them, then decide what is present."""
    T = {**THRESH, **(thresh or {})}; p = Prep(im); raw = {k: f(p) for k, f in BANK.items()}; S = {k: float(v[0]) for k, v in raw.items()}; I = {k: list(v[1]) for k, v in raw.items()}; notes = []
    on = lambda k: S[k] > T[k]
    if on('large_circle') and on('domains'):
        c = I['large_circle'][0]['mask']; d = np.any([i['mask'] for i in I['domains']], 0); j = max((c & d).sum()/(c | d).sum(), (c & ~d).sum()/(c | ~d).sum())
        if j > .75: notes.append('domains explained by large_circle'); S['domains'], I['domains'] = 0, []
    if on('scan_streaks'):
        n0 = len(I['scratches']); I['scratches'] = [i for i in I['scratches'] if abs(np.sin(i['angle'])) > .03]
        if len(I['scratches']) < n0: notes.append(f"{n0-len(I['scratches'])} scratches explained by scan_streaks")
    per = [i['mask'] for k in ('lattice', 'lamellae') if on(k) for i in I[k]]
    if per and on('domains'):
        d = np.any([i['mask'] for i in I['domains']], 0); c = np.any(per, 0)
        if (d & c).sum() > .7*d.sum() or (c.mean() < .8 and (d | c).mean() > .8): notes.append('domains explained by the repeating pattern'); S['domains'], I['domains'] = 0, []
    if per and on('texture_domains'):
        t = np.any([i['mask'] for i in I['texture_domains']], 0)
        if (t & np.any(per, 0)).sum() > .7*t.sum(): notes.append('texture explained by the repeating pattern'); S['texture_domains'], I['texture_domains'] = 0, []
    skip = [i['mask'] for k in ('lattice', 'lamellae', 'large_pit', 'texture_domains') if on(k) for i in I[k]]
    if skip: S['terraces'], I['terraces'] = terraces(p, ndi.binary_dilation(np.any(skip, 0), iterations=8)); S['terraces'] = float(S['terraces'])
    lines = {k: list(I[k]) for k in LINE}
    if on('lamellae') and I['lamellae']:
        p2 = Prep(without_stripes(p, I['lamellae'][0])*p.noise)
        for k in COUNT+LINE+('large_pit',):
            v = BANK[k](p2); S[k], I[k] = float(v[0]), list(v[1])
        rim = I['lamellae'][0]['mask'] ^ ndi.binary_erosion(I['lamellae'][0]['mask'], iterations=6, border_value=1); rim = ndi.binary_dilation(rim, iterations=6)
        for k in COUNT+LINE: I[k] = [i for i in I[k] if (i['mask'] & rim).sum() < .5*i['mask'].sum()]
        notes.append('stripes subtracted, small features searched again')
    claims = {k: np.any([i['mask'] for i in I[k]], 0) for k in ('texture_domains', 'lattice', 'lamellae', 'large_pit', 'grain_boundaries') if on(k) and I[k]}
    for k, cm in claims.items():
        cm = ndi.binary_dilation(cm, iterations=10 if k == 'large_pit' else 4)
        for s in COUNT+LINE+('grain_boundaries', 'terraces'):
            if s == 'scratches' and k in ('large_pit', 'texture_domains'): continue
            if k == 'lamellae' and s in COUNT+LINE: continue
            if k == 'grain_boundaries' and s not in ('cracks', 'fibres'): continue
            across = lambda i: s == 'scratches' and ((k == 'lattice' and i['dens'] > .93) or (k == 'lamellae' and abs(np.sin(i['angle']-I[k][0]['angle'])) > .2))
            keep = [i for i in I[s] if across(i) or (i['mask'] & cm).sum() < .5*i['mask'].sum()]
            if len(keep) < len(I[s]):
                notes.append(f'{len(I[s])-len(keep)} {s} explained by {k}')
                if s in ('grain_boundaries', 'terraces'): S[s] = S[s]*len(keep)/len(I[s])
                if k == 'lattice' and s in ('bright_particles', 'dark_spots'): raw.setdefault('units', []).extend(i for i in I[s] if not any(i is q for q in keep))
                I[s] = keep
    for s in COUNT+LINE: S[s] = min(S[s], score(s, I[s], p.shape)) if s != 'scratches' else (score(s, I[s], p.shape) if S[s] > 0 else 0)
    return dict(scores=S, items=I, present=[k for k in BANK if S[k] > T[k]], notes=notes, units=raw.get('units', []), lines={k: [i for i in v if k == 'scratches' or i['size'] > 100] for k, v in lines.items()}, prep=p, thresh=T)

def background(res):
    """The image with every reported feature painted over with ordinary background pixels."""
    p = res['prep']; m = np.zeros(p.shape, bool); a = p.local.copy(); r = np.random.default_rng(0)
    for k in res['present']:
        for i in res['items'][k]: m |= i['mask']
    m = ndi.binary_dilation(m, iterations=3); free = a[~m] if (~m).mean() > .08 else r.normal(size=1000); a[m] = r.choice(free, m.sum()); return a
def scramble(im, seed=0):
    """Same brightness values and same coarseness, but no real structure: what the detectors find here is accident."""
    r = np.random.default_rng(seed); p = Prep(im); F = abs(np.fft.fft2(p.a)); n, m = p.shape; fr = np.hypot(np.fft.fftfreq(n)[:, None], np.fft.fftfreq(m)[None]); b = (fr*n).round().astype(int); pw = ndi.mean(F**2, b, np.arange(b.max()+1)); z = np.real(np.fft.ifft2(np.fft.fft2(r.normal(size=p.shape))*np.sqrt(pw[b]))); out = np.empty(n*m); out[np.argsort(z.ravel())] = np.sort(p.a.ravel()); return out.reshape(n, m)

def repeats(res):
    """Group look-alike features; return one typical member and the odd ones for each group."""
    p, groups = res['prep'], []; sm = G(p.local, 1); cross = [i['mask'] for k in LINE for i in res['items'][k]+res['lines'][k] if i['mask'] is not None]
    def patch(y, x, h): q = np.linspace(-h, h, 25); Y, X = np.meshgrid(y+q, x+q, indexing='ij'); return ndi.map_coordinates(sm, [Y, X], order=1, mode='nearest')
    def judge(kind, pos, h, tags):
        Z = np.array([patch(y, x, h) for y, x in pos]); T = np.median(Z, 0); d = np.sqrt(np.mean((Z-T)**2, (1, 2))); hit = np.array([any(q[max(int(y-h), 0):int(y+h)+1, max(int(x-h), 0):int(x+h)+1].sum() > 2*h for q in cross) if kind == 'lattice' else False for y, x in pos]); ref = d[~hit] if (~hit).sum() > 8 else d; z = (d-np.median(ref))/mad(ref); o = np.argsort(-z); O = [dict(y=pos[i][0], x=pos[i][1], z=float(z[i]), why='crossed by another feature' if hit[i] else tags[i]) for i in o if z[i] > 4]; own = [q for q in O if q['why'][0] != 'c']; return dict(kind=kind, n=len(pos), typical=tuple(pos[z.argmin()]), odd=own[:8], crossed=[q for q in O if q['why'][0] == 'c'], half=h, template=T)
    if 'lattice' in res['present']:
        per, W = _periodic(p); reg = res['items']['lattice'][0]['mask']; best = max(per, key=lambda r: min(r['share'], 2.5*r['share2'])*r['again'])
        A = np.linalg.pinv(np.array([best['k1'], best['k2']])).T; V = [i*A[0]+j*A[1] for i in (-1, 0, 1) for j in (-1, 0, 1) if (i, j) != (0, 0)]; a = min(np.hypot(*v) for v in V)         # spacing from the two frequencies
        s = G(p.local, .16*a); zs = s[reg]-np.median(s[reg]); sg = 1 if np.mean(zs**3) >= 0 else -1; s = s*sg; size = int(.75*a)
        pk = np.argwhere((s == ndi.maximum_filter(s, size)) & reg); h = int(round(.48*a)); ok = (pk > h+1).all(1) & (pk < np.array(p.shape)-h-2).all(1); pk = pk[ok]
        if len(pk) > 12:
            v = s[pk[:, 0], pk[:, 1]]; use = pk[v > np.median(v)]; loc = p.local.copy(); nc = None
            for _ in range(3):                                                        # learn the repeating unit, then look for it everywhere
                T = np.median([loc[y-h:y+h+1, x-h:x+h+1] for y, x in use], 0); nc = match_template(loc, T, pad_input=True); q = np.argwhere((nc == ndi.maximum_filter(nc, size)) & (nc > .5) & reg); q = q[(q > h+1).all(1) & (q < np.array(p.shape)-h-2).all(1)]
                if len(q) > 12: use = q
            U = use.astype(float); t = cKDTree(U); dn, _ = t.query(U, k=2); a = np.median(dn[:, 1]); C = []
            for i, j in t.query_pairs(1.25*a): C += [2*U[i]-U[j], 2*U[j]-U[i]]       # every neighbour pair predicts the next site along its line
            C = np.array(C); C = C[(C > .7*a).all(1) & (C < np.array(p.shape)-.7*a).all(1)]; C = C[t.query(C)[0] > .45*a] if len(C) else C; gaps = []
            if len(C):
                tc = cKDTree(C); nb = tc.query_ball_point(C, .2*a)
                for i in np.argsort([-len(q) for q in nb]):
                    c = C[nb[i]].mean(0)
                    if len(nb[i]) >= 4 and (np.hypot(*(U-c).T) < 1.35*a).sum() >= 3 and all(np.hypot(*(c-g)) > .6*a for g in gaps): gaps.append(c)
            pos = np.vstack([U]+([np.array(gaps)] if gaps else [])); tags = np.array(['looks different']*len(U)+['no normal unit here']*len(gaps)); groups.append(dict(judge('lattice', pos, .48*a, tags), spacing=a))
    for k in COUNT:
        it = [i for i in res['items'][k] if 25 < i['y'] < p.shape[0]-25 and 25 < i['x'] < p.shape[1]-25]
        if k in res['present'] and len(it) >= 6: groups.append(judge(k, [(i['y'], i['x']) for i in it], 1.1*np.median([i['size'] for i in it]), ['looks different']*len(it)))
    return groups

def check(im, seeds=(0, 1), kinds=None, pool=None):
    """Two honesty tests. (1) Scrambled copies: what does each detector find by accident?  (2) Planted fakes: would it have noticed the feature?"""
    from gen import Canvas, DRAW
    res = analyse(im); im = np.asarray(im, float); sd = res['prep'].noise; bg = background(res); jobs = [('scramble', None, s) for s in range(3)]+[('plant', k, s) for k in (kinds or BANK) if k not in res['present'] for s in seeds]; run = pool.map if pool else lambda f, x: list(map(f, x)); out = run(_check_one, [(bg if j[0] == 'scramble' else im, sd, *j) for j in jobs]); acc = {k: max(o[k] for o, j in zip(out, jobs) if j[0] == 'scramble') for k in BANK}; verdict = {}
    for k in BANK:
        if k in res['present']: verdict[k] = 'present' if res['scores'][k] > 1.15*acc[k] else 'doubtful (a scrambled copy does as well)'
        else: hit = [o[k] > res['thresh'][k] for o, j in zip(out, jobs) if j[1] == k]; verdict[k] = 'not found' if hit and all(hit) else "can't tell"
    return res, verdict, acc
def _check_one(a):
    from gen import Canvas, DRAW
    im, sd, what, kind, seed = a
    if what == 'scramble': return analyse(scramble(im, seed))['scores']
    c = Canvas(np.random.default_rng(900+seed)); DRAW[kind](c, 1.0, None); return analyse(im+6*sd*G(c.im, .8))['scores']          # a fake of typical strength, six times the pixel noise
