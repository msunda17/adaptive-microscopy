"""Outline of the main part of a feature: one connected patch that is clearly darker, or clearly brighter, than what surrounds it. A dark mark is kept apart from its bright rim."""
import numpy as np
from scipy import ndimage as ndi
G = ndi.gaussian_filter
def main_part(ref, box, limit=4., se_only=False):
    """ref: BSD sum (SE if there is no BSD). box: (row, column, side) in pixels. Returns (mask, +1 bright or -1 dark) or (None, 0)."""
    n = len(ref); y, x, h = [int(round(v)) for v in box]; p = max(int(.25*h), 12); y0, x0, y1, x1 = max(y-p, 0), max(x-p, 0), min(y+h+p, n), min(x+h+p, n); w = G(ref.astype(float), 1.5)[y0:y1, x0:x1]
    Y, X = np.mgrid[:w.shape[0], :w.shape[1]]; Y, X = Y/w.shape[0]-.5, X/w.shape[1]-.5; A = np.stack([np.ones(w.size), Y.ravel(), X.ravel()], 1); v = w.ravel(); k = np.ones(len(v), bool)
    for _ in range(6): c = np.linalg.lstsq(A[k], v[k], rcond=None)[0]; r = v-A@c; s = 1.4826*np.median(abs(r[k]-np.median(r[k])))+1e-12; k = abs(r-np.median(r[k])) < 2.5*s          # level the surroundings, ignoring the feature
    d = ((r-np.median(r[k]))/s).reshape(w.shape); edge = np.zeros(w.shape, bool); edge[0] |= y0 == 0; edge[-1] |= y1 == n; edge[:, 0] |= x0 == 0; edge[:, -1] |= x1 == n; inside = np.zeros(w.shape, bool); inside[y-y0:y-y0+h, x-x0:x-x0+h] = True; best = (0, None, 0)
    for sg in (-1, 1):
        l, m = ndi.label(ndi.binary_opening(sg*d > limit, iterations=1)); hit = np.unique(l[inside]); hit = hit[hit > 0]
        for i in hit:
            q = l == i; e = float((sg*d*q)[inside].sum())
            if q.sum() >= max(30, .01*h*h) and e > best[0] and not (q & edge).any(): best = (e, q, sg)
    if best[1] is None:                                # busy frame: take the strongest local patch, out to half its depth. Edges glow in SE, so there a bright patch must be twice as strong as a dark one
        f = G(ref.astype(float), max(1.5, h/30))[y0:y1, x0:x1]-G(ref.astype(float), h/5)[y0:y1, x0:x1]; pk = None
        for sg in (-1, 1):
            g = np.where(inside, sg*f, -np.inf); i = np.unravel_index(g.argmax(), g.shape); l, _ = ndi.label(sg*f > .5*g[i]); q = l == l[i]; share = (q & inside).sum()/inside.sum()
            if l[i] and share < .4 and q.sum() >= 30 and not (q & edge).any() and (pk is None or g[i] > pk[0]*(2. if se_only else 1.)): pk = (g[i], q, sg)
        if pk is None: return None, 0
        best = (pk[0], pk[1], pk[2])
    M = np.zeros((n, n), bool); M[y0:y1, x0:x1] = ndi.binary_fill_holes(best[1]); return M, best[2]
