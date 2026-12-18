
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter as G, uniform_filter as U
from scipy.spatial.distance import cdist
import det
mad = det.mad
NAMES = ['brightness', 'fine roughness', 'medium roughness', 'coarse roughness', 'brightest spots', 'darkest spots', 'directional lines', 'sharp edges', 'large-scale change']
def maps(im, w):
    """What each w x w area looks like, as nine numbers per position."""
    p = det.Prep(im); a = p.a; m = lambda z: U(z, w, mode='reflect'); b = [a-G(a, 1.5), G(a, 1.5)-G(a, 4), G(a, 4)-G(a, 10)]
    e = [np.log(m(x*x)+.02) for x in b]; s = G(a, 1.2); bg = ndi.percentile_filter(s[::4, ::4], 50, w//2).repeat(4, 0).repeat(4, 1)[:a.shape[0], :a.shape[1]]; d = s-bg; hi, lo = (ndi.percentile_filter(sg*d[::3, ::3], 98.5, max(w//3, 3)).repeat(3, 0).repeat(3, 1)[:a.shape[0], :a.shape[1]] for sg in (1, -1))
    gx, gy = G(a, 1.5, (0, 1)), G(a, 1.5, (1, 0)); Jx, Jy, Jc = m(gx*gx), m(gy*gy), m(gx*gy); coh = np.sqrt((Jx-Jy)**2+4*Jc**2)/(Jx+Jy+1e-6); g = np.hypot(gx, gy); sp = ndi.percentile_filter(g[::3, ::3], 97, max(w//3, 3)).repeat(3, 0).repeat(3, 1)[:a.shape[0], :a.shape[1]]
    L = m(a); far = np.hypot(G(a, w/3, (0, 1)), G(a, w/3, (1, 0)))*w
    return np.stack([np.arcsinh(L/2), *e, np.arcsinh(hi), np.arcsinh(lo), coh, np.log(sp+.05), np.arcsinh(far)], -1)
def whiten(X): Z = (X-np.median(X, 0))/np.maximum(np.array([mad(c) for c in X.T]), .05); return np.sign(Z)*np.minimum(abs(Z), 12)
def novelty(Z, yx, w, k=.10):
    """How different is an area from its most similar areas elsewhere in the image? Overlapping areas don't count."""
    D = np.sqrt(cdist(Z, Z, 'sqeuclidean')/Z.shape[1]); far = (abs(yx[:, None]-yx[None]).max(-1) >= w); D[~far] = np.inf; n = max(int(k*len(Z)), 5); return np.partition(D, n, 1)[:, :n].mean(1)
def kmeans(Z, k, seed=0):
    r = np.random.default_rng(seed); best = None
    for _ in range(8):
        C = Z[r.choice(len(Z), k, False)]
        for _ in range(40): l = cdist(Z, C).argmin(1); C = np.array([Z[l == j].mean(0) if (l == j).any() else Z[r.integers(len(Z))] for j in range(k)])
        v = (cdist(Z, C).min(1)**2).sum()
        if best is None or v < best[0]: best = (v, l, C)
    return best
def silhouette(Z, l):
    D = cdist(Z, Z); s = []
    for i in range(len(Z)): a = D[i, l == l[i]].sum()/max((l == l[i]).sum()-1, 1); b = min(D[i, l == j].mean() for j in set(l) if j != l[i]); s.append((b-a)/max(a, b))
    return float(np.mean(s))
def rank_areas(im, frac=1/9, n_odd=5, stride=8):
    N = im.shape[0]; w = int(round(frac*N)); F = maps(im, w); c = np.arange(w//2+2, N-w//2-2, stride); yx = np.array([(y, x) for y in c for x in c]); X = F[yx[:, 0], yx[:, 1]]; Z = whiten(X); nov = novelty(Z, yx, w); ref = np.median(nov); z = (nov-ref)/mad(nov)
    n = len(c); z2 = z.reshape(n, n); free = np.ones((n, n), bool); odd = []; near = int(np.ceil(.6*w/stride))
    while len(odd) < n_odd:
        pen = np.ones(len(z))
        for o in odd: pen = np.minimum(pen, np.clip(np.sqrt(((Z-o['d'])**2).mean(1))/max(o['nov'], 1e-6), .45, 1))          # more of the same kind is worth less
        q = np.where(free.ravel(), z*pen, -np.inf); i = int(q.argmax())
        if q[i] < 3: break                                                                              # nothing left that stands out
        l, _ = ndi.label((z2 > max(2.5, .3*z[i])) & free); r = l == l[i//n, i % n]; ys, xs = np.nonzero(r); h, wd = np.ptp(c[ys])+stride, np.ptp(c[xs])+stride; d = Z[i]; j = np.argsort(-abs(d))[:2]
        odd.append(dict(yx=yx[i], z=float(z[i]), score=float(q[i]), d=d, nov=float(nov[i]), extent=(int(h), int(wd)), big=bool(max(h, wd) > 2*w), why=[('more ' if d[v] > 0 else 'less ')+NAMES[v] for v in j])); free &= ~ndi.binary_dilation(r, iterations=near, structure=np.ones((3, 3)))
    calm = z < 2.5; Zc = np.clip(Z[calm], -5, 5); yc = yx[calm]; S = {k: kmeans(Zc, k) for k in (2, 3, 4)}; sc = {k: silhouette(Zc[::3], S[k][1][::3]) for k in S}; k = max(sc, key=sc.get)
    if sc[k] < .33: lab, C = np.zeros(len(Zc), int), Zc.mean(0)[None]
    else: lab, C = S[k][1], S[k][2]
    typ = []
    for j in range(len(C)):
        if (lab == j).mean() > .08: i = np.flatnonzero(lab == j)[cdist(Zc[lab == j], C[j][None])[:, 0].argmin()]; typ.append(dict(yx=yc[i], share=float((lab == j).mean())))
    M = ndi.zoom(z.reshape(n, n), stride, order=1); P = np.pad(M, ((c[0]-stride//2, N), (c[0]-stride//2, N)), mode='edge')[:N, :N]
    return dict(w=w, odd=odd, typical=sorted(typ, key=lambda t: -t['share']), map=P, z=z, yx=yx, nov=nov)
