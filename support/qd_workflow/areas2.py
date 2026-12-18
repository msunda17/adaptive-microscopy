
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter as G, uniform_filter as U
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from skimage.transform import resize
import det
from select_areas import kmeans, silhouette
mad = det.mad
def regions(im, kmax=4, amin=.04):
    """Split the image into large areas that differ in brightness or texture. Returns a label map 0..k-1, largest first."""
    n = im.shape[0]; s = n/512; lo = np.percentile(im, .5); g = np.log(np.maximum(G(im, 3*s)-lo, 0)+.03*(np.percentile(im, 99)-lo)); t = np.log(np.sqrt(np.maximum(G((im-G(im, 1.5*s))**2, 6*s), 0))+.002*(np.percentile(im, 99)-lo)); t = ndi.median_filter(t[::4, ::4], 9).repeat(4, 0).repeat(4, 1)[:n, :n]; g = ndi.median_filter(g[::4, ::4], 13).repeat(4, 0).repeat(4, 1)[:n, :n]
    X = np.stack([g, t], -1); F = X[::8, ::8].reshape(-1, 2); sc = np.array([max(np.subtract(*np.percentile(F[:, i], [95, 5])), q) for i, q in ((0, .35), (1, .5))]); F = F/sc; best = (0, None)
    for k in range(2, kmax+1):
        v, l, C = kmeans(F, k); q = silhouette(F[::5], l[::5]); gap = min(np.sqrt((((C[a]-C[b])*sc)**2).sum()) for a in range(k) for b in range(a))
        if q > .62+.02*(k-2) and gap > .30 and q > best[0]+.02: best = (q, C)
    if best[1] is None: return np.zeros(im.shape, int), 0
    L = cdist((X/sc).reshape(-1, 2), best[1]).argmin(1).reshape(im.shape); L = ndi.median_filter(L[::4, ::4], 11).repeat(4, 0).repeat(4, 1)[:n, :n]; out = np.zeros(im.shape, int)-1; j = 0; parts = []
    for c in range(L.max()+1):
        l, m = ndi.label(L == c); z = np.bincount(l.ravel())
        parts += [(z[i], l == i) for i in range(1, m+1) if z[i] > amin*L.size]
    for a, m in sorted(parts, key=lambda q: -q[0]): out[m] = j; j += 1
    if j == 0: return np.zeros(im.shape, int), 0
    idx = ndi.distance_transform_edt(out < 0, return_distances=False, return_indices=True); return out[tuple(idx)], best[0]
def nested(im, L):
    """Second look inside each region: after brightening it on its own, does it hold two clearly different materials (for example core and shell)?"""
    n = im.shape[0]; s = n/512; out = np.zeros_like(L); j = 0
    for i in range(L.max()+1):
        m = L == i; inn = ndi.binary_erosion(m, iterations=int(.02*n)); parts = [m]
        if L.max() and inn.mean() > .15:
            med = np.median(im[inn]); f = np.where(m, im, med); g = ndi.median_filter(G(f, 2*s)[::4, ::4], 21); ii = inn[::4, ::4]; v = g[ii]; lo, hi = np.percentile(v, [2, 98]); h = (v > lo) & (v < hi); u = v[h]; t = u.mean()
            for _ in range(30): t = (u[u > t].mean()+u[u <= t].mean())/2
            A, B_ = u[u > t], u[u <= t]; sep = (A.mean()-B_.mean())/np.sqrt((A.var()+B_.var())/2+1e-12); fr = len(A)/len(u)
            if sep > 3.2 and .12 < fr < .88:
                q = ndi.median_filter((g > t).astype(np.uint8), 15).repeat(4, 0).repeat(4, 1)[:n, :n].astype(bool) & m; q = ndi.binary_fill_holes(ndi.binary_opening(q, iterations=4)) & m; l, k = ndi.label(q); z = np.bincount(l.ravel()); z[0] = 0; core = l == z.argmax()
                # both sides must be solid areas, not a speckle
                if core.sum() > .08*n*n and (m & ~core).sum() > .08*n*n and z.max() > .8*z.sum(): parts = [core, m & ~core]
        for q in parts: out[q] = j; j += 1
    return out
def repeat_of(a, mask, smin=2.0):
    """Does this region repeat? Looks for a ring of neighbours in the autocorrelation at several blur levels. Returns (strength, spacing in pixels, blur) or None."""
    n0 = a.shape[0]; res = []
    for s0 in (smin, 1.6*smin, 2.6*smin, 4.2*smin, 6.8*smin, 11*smin):
        s0 *= n0/1000; f = max(int(s0/2.2), 1); A = G(a, .5*f)[::f, ::f] if f > 1 else a; m = ndi.binary_erosion(mask[::f, ::f], iterations=max(6//f, 1)).astype(float); n = A.shape[0]; s = s0/f
        if m.mean() < .05: return None
        b = G(A*m, s)/np.maximum(G(m, s), .05)-G(A*m, 4*s)/np.maximum(G(m, 4*s), .05); b = np.clip(b, *np.percentile(b[m > 0], [2, 98]))*m; b -= b[m > 0].mean()*m
        P = 2*n; num = np.fft.irfft2(abs(np.fft.rfft2(b, (P, P)))**2, (P, P)); den = np.fft.irfft2(abs(np.fft.rfft2(m, (P, P)))**2, (P, P)); ac = np.fft.fftshift(np.where(den > .15*m.sum(), num/np.maximum(den, 1), 0)); ac /= ac[n, n]; w = n//3; ac = ac[n-w:n+w+1, n-w:n+w+1]; r = np.hypot(*np.mgrid[-w:w+1, -w:w+1]); pk = (ac == ndi.maximum_filter(ac, int(2.5*s)*2+1)) & (r > 3.2*s) & (ac > .1); v, d = ac[pk], r[pk]
        for R in np.sort(d)[:12]:
            near = (d > .80*R) & (d < 1.25*R); q = np.sort(v[near])[::-1]
            if len(q) >= 4:
                D = float(np.average(d[near], weights=v[near]))*f
                if mask.sum()/D**2 >= 12: res.append((float(q[:6].mean()*min(len(q), 6)/6), D, s0))
    best = max(res) if res else None; return best if best and best[0] > .30 else None
def units(x, mask, rep):
    """Centres of the repeating units: blurred maxima or minima, whichever is more evenly spaced."""
    _, R, s = rep; b = G(x, max(s, .16*R))-G(x, .7*R); best = None
    for sg in (1, -1):
        p = np.argwhere((sg*b == ndi.maximum_filter(sg*b, int(.7*R)|1)) & mask); v = sg*b[p[:, 0], p[:, 1]]; p = p[v > .35*np.median(v[v > 0])] if (v > 0).any() else p
        if len(p) < 6: continue
        d = cKDTree(p).query(p, k=4)[0][:, 1:].mean(1); cv = np.std(d)/np.mean(d)
        if best is None or cv < best[0]: best = (cv, p)
    return best[1] if best else np.zeros((0, 2), int)
FEAT = ['brightness', 'fine roughness', 'medium roughness', 'coarse roughness', 'bright spots', 'dark spots', 'line direction', 'edge sharpness']
SAY = {'brightness': ('brighter', 'darker'), 'fine roughness': ('finely rougher', 'smoother'), 'medium roughness': ('rougher', 'smoother'), 'coarse roughness': ('more uneven', 'more even'), 'bright spots': ('brighter spots', 'fewer bright spots'), 'dark spots': ('darker spots or gaps', 'fewer dark gaps'), 'line direction': ('lines in one direction', 'no clear direction'), 'edge sharpness': ('sharper edges', 'softer edges')}
def look(x, w):
    """Eight numbers for every w x w area of an image already in units of its region's own noise."""
    m = lambda z: U(z, w, mode='reflect'); e = [np.log(m(q*q)+.02) for q in (x-G(x, 1.5), G(x, 1.5)-G(x, 4), G(x, 4)-G(x, 10))]; s = G(x, 1.3); f = 4; hi, lo = (ndi.zoom(ndi.percentile_filter(sg*s[::f, ::f], 98, max(w//f, 3)), f, order=1)[:x.shape[0], :x.shape[1]] for sg in (1, -1)); gx, gy = G(x, 1.5, (0, 1)), G(x, 1.5, (1, 0)); J = m(gx*gx), m(gy*gy), m(gx*gy); sp = ndi.zoom(ndi.percentile_filter(np.hypot(gx, gy)[::f, ::f], 97, max(w//f, 3)), f, order=1)[:x.shape[0], :x.shape[1]]
    return np.stack([np.arcsinh(m(x)), *e, np.arcsinh(hi), np.arcsinh(lo), np.sqrt((J[0]-J[1])**2+4*J[2]**2)/(J[0]+J[1]+1e-6), np.log(sp+.02)], -1)
def whiten(X): Z = (X-np.median(X, 0))/np.maximum(np.array([mad(c) for c in X.T]), .06); return np.sign(Z)*np.minimum(abs(Z), 12)
def why(d): j = [q for q in np.argsort(-abs(d))[:2] if abs(d[q]) > 1.5] or [int(abs(d).argmax())]; return list(dict.fromkeys(SAY[FEAT[q]][0 if d[q] > 0 else 1] for q in j))
def novelty(Z, yx, w): D = np.sqrt(cdist(Z, Z, 'sqeuclidean')/Z.shape[1]); D[abs(yx[:, None]-yx[None]).max(-1) < w] = np.inf; n = max(int(.1*len(Z)), min(5, len(Z)-1)); q = np.sort(D, 1)[:, :n]; return np.where(np.isfinite(q), q, np.nan).__array__() if False else np.array([r[np.isfinite(r)].mean() if np.isfinite(r).any() else 0 for r in q])
def square(y0, x0, y1, x1, n, pad=.15, least=0): h = max((y1-y0)*(1+2*pad), (x1-x0)*(1+2*pad), least); h = min(h, n); cy, cx = (y0+y1)/2, (x0+x1)/2; return (float(np.clip(cy-h/2, 0, n-h)), float(np.clip(cx-h/2, 0, n-h)), float(h))
def holds_something(im, box, noise):
    """Is there real structure in this box, beyond noise and a smooth slope?"""
    y, x, h = [int(round(v)) for v in box]; c = G(im, 2)[y:y+h, x:x+h]; a, b = np.mgrid[:c.shape[0], :c.shape[1]]/max(h, 1); A = np.stack([np.ones(c.size), a.ravel(), b.ravel(), (a*a).ravel(), (b*b).ravel(), (a*b).ravel()], -1); r = c.ravel()-A@np.linalg.lstsq(A, c.ravel(), rcond=None)[0]; return np.subtract(*np.percentile(r, [99, 1])) > 9*.141*noise
def overlap(a, b): i = max(0, min(a[0]+a[2], b[0]+b[2])-max(a[0], b[0]))*max(0, min(a[1]+a[2], b[1]+b[2])-max(a[1], b[1])); return i/min(a[2], b[2])**2
def pick_areas(im, per_region=3):
    n = im.shape[0]; L, _ = regions(im); L = nested(im, L); per_region = per_region if L.max() else 5; noise = mad(ndi.convolve(im, np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]])/6.0)); out = []; rng = np.random.default_rng(0); info = []; heat = np.zeros((n, n))
    for j in range(L.max()+1):
        m = L == j; inside = ndi.binary_erosion(m, iterations=int(.012*n)) if L.max() else m; med = np.median(im[m]); bg = G(np.where(m, im, med), .12*n)/np.maximum(G(m.astype(float), .12*n), .2)-med*(1-G(m.astype(float), .12*n))/np.maximum(G(m.astype(float), .12*n), .2) if L.max() else np.full(im.shape, med); x = im-bg; x = (x-np.median(x[inside]))/mad(G(x, 1)[inside]); x = np.where(inside, x, 0); x = np.sign(x)*np.minimum(abs(x), 40)
        rep = repeat_of(np.clip(x, -6, 6), inside); w = int(round(n/(14 if L.max() else 9.5))); w = int(np.clip(1.6*rep[1], n/40, w)) if rep else w; F = look(x, w); st = max(w//5, 4); c = np.arange(w//2+2, n-w//2-2, st); cov = U(inside.astype(float), w); yx = np.array([(y, q) for y in c for q in c if cov[y, q] > .93]); name = f'R{j+1}'; info.append(dict(name=name, share=float(m.mean()), repeat=rep and float(rep[1])))
        if len(yx) < 12: continue
        yx = yx[np.sort(rng.choice(len(yx), 2500, False))] if len(yx) > 2500 else yx; Z = whiten(F[yx[:, 0], yx[:, 1]]); nov = novelty(Z, yx, w); z = (nov-np.median(nov))/max(mad(nov), .05); i1 = yx; heat[i1[:, 0], i1[:, 1]] = np.maximum(z, 0)
        # unusual features, each with a box that holds the whole feature
        y_ = G(x, max(1.3, n/700)); t = np.median(y_[inside]); dev = abs(y_-t) > max(4.5*mad(y_[inside]), 2.0); dev &= inside; big = ndi.binary_closing(dev, iterations=max(n//250, 2)); lab, k = ndi.label(big, np.ones((3, 3))); free = np.ones(len(yx), bool); got = []; tries = 0
        while len(got) < per_region:
            pen = np.ones(len(z))
            for o in got: pen = np.minimum(pen, np.clip(np.sqrt(((Z-o['d'])**2).mean(1))/max(o['nov'], 1e-6), .45, 1))
            q = np.where(free, z*pen, -np.inf); i = int(q.argmax())
            if q[i] < 2.5: break
            y, v = yx[i]; h = w//2; tries += 1
            if tries > 25: break
            ids, cnt = np.unique(lab[y-h:y+h, v-h:v+h], return_counts=True); ids = [a for a, b in zip(ids, cnt) if a and b > .015*w*w]; box = None; whole = True
            if ids: f = np.isin(lab, ids); ys, xs = np.nonzero(f); span = max(np.ptp(ys), np.ptp(xs)); compact = f.sum()/max(span, 1)**2
            if ids and span < .45*n and (span < 1.5*w or compact > .06): box = square(ys.min(), xs.min(), ys.max(), xs.max(), n, least=.7*w)
            else: whole = not ids; box = square(y-h, v-h, y+h, v+h, n, pad=0)
            if not holds_something(im, box, noise) or any(overlap(box, o['box']) > .25 for o in got+out): free[i] = False; free &= abs(yx-yx[i]).max(1) > .3*w; continue
            got.append(dict(kind='unusual', region=name, box=box, z=float(z[i]), d=Z[i], nov=float(nov[i]), why=why(Z[i])+([] if whole else ['part of a longer feature']))); g = .55*w; free &= ~((yx[:, 0] > box[0]-g) & (yx[:, 0] < box[0]+box[2]+g) & (yx[:, 1] > box[1]-g) & (yx[:, 1] < box[1]+box[2]+g))
        out += got
        # the normal state: one whole repeating unit, or one typical area
        if rep:
            R = rep[1]; ctr = units(x, inside, rep); h = .62*R; ok = (ctr > h).all(1) & (ctr < n-h).all(1); ctr = ctr[ok]; ctr = ctr[[inside[int(a-h):int(a+h), int(b-h):int(b+h)].mean() > .97 for a, b in ctr]]
            if len(ctr) >= 5:
                near = cKDTree(ctr).query(ctr, k=min(5, len(ctr)))[0][:, 1:].mean(1); FU = look(x, int(R)|1)[ctr[:, 0], ctr[:, 1]]; ZU = np.clip(whiten(FU), -6, 6); good = near < 1.35*np.median(near); ctr, ZU = ctr[good], ZU[good]; D = cdist(ZU, ZU).sum(1); i = int(D.argmin()); a, b = ctr[i]; px = 2*h
                out.append(dict(kind='unit', region=name, box=square(a-h, b-h, a+h, b+h, n, pad=0), why=[f'typical repeating unit, 1 of {len(ctr)} found'], spacing=float(R), pixels=float(R), centres=ctr)); continue
        calm = z < 2; Zc = Z[calm]; i = int((Zc**2).sum(1).argmin()); a, b = yx[calm][i]; out.append(dict(kind='typical', region=name, box=square(a-w/2, b-w/2, a+w/2, b+w/2, n, pad=0), why=['typical area of this region']))
    # small features that are common in a region: show one typical example of each kind
    f = n/512; sm = im if n == 512 else resize(im, (512, 512), anti_aliasing=True); P5 = det.Prep(sm); reps = {i['name'] for i in info if i['repeat']}
    for kd, fn in (('bright particles', det.bright_particles), ('dark spots', det.dark_spots)):
        it = fn(P5)[1]
        for j in range(L.max()+1):
            if f'R{j+1}' in reps: continue
            g = [i for i in it if L[int(i['y']*f), int(i['x']*f)] == j]
            if len(g) < 8: continue
            V = np.array([(np.log(i['size']), np.log(i['strength'])) for i in g]); V = (V-np.median(V, 0))/np.maximum([mad(c) for c in V.T], .05); h = None
            for i in np.argsort((V**2).sum(1)):
                y, x, h = g[i]['y']*f, g[i]['x']*f, max(4.5*g[i]['size']*f, .035*n)
                if h/2 < y < n-h/2 and h/2 < x < n-h/2: out.append(dict(kind='common', region=f'R{j+1}', box=square(y-h/2, x-h/2, y+h/2, x+h/2, n, pad=0), why=[f'typical of {len(g)} {kd}'], points=np.array([(i['y']*f, i['x']*f) for i in g]))); break
    # one place on each border between regions
    for i in range(L.max()+1):
        for j in range(i+1, L.max()+1):
            e = ndi.binary_dilation(L == i, iterations=2) & ndi.binary_dilation(L == j, iterations=2); h = n/22; q = np.argwhere(e); q = q[(q > h).all(1) & (q < n-h).all(1)]
            if len(q) < .15*n: continue
            ce = q.mean(0); g = G(im, n/300); sh = np.hypot(G(g, 3, (0, 1)), G(g, 3, (1, 0)))[q[:, 0], q[:, 1]]; a, b = q[abs(sh-np.median(sh)).argmin()]; out.append(dict(kind='border', region=f'R{i+1}|R{j+1}', box=square(a-h, b-h, a+h, b+h, n, pad=0), why=['border between two regions']))
    rank = sorted([o for o in out if o['kind'] == 'unusual'], key=lambda o: -o['z'])
    for k, o in enumerate(rank, 1): o['label'] = str(k)
    for kd, pre in (('unit', 'U'), ('common', 'C'), ('typical', 'T'), ('border', 'B')):
        for k, o in enumerate([o for o in out if o['kind'] == kd], 1): o['label'] = f'{pre}{k}'
    order = ('unit', 'common', 'typical', 'border'); return dict(picks=rank+sorted([o for o in out if o['kind'] != 'unusual'], key=lambda o: order.index(o['kind'])), regions=L, info=info)
