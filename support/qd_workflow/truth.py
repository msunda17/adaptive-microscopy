
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import oaconvolve
import explain
def truth(v, sh, um, slack_um=.5):
    """Does map v show this feature? Contrast of the same shape at EVERY place on the map; best match within slack_um, judged against the best match within slack_um around all other places."""
    y0, x0, m = sh; N = len(v); M = np.zeros((N, N), bool); M[y0:y0+m.shape[0], x0:x0+m.shape[1]] = m; S, R, yy, xx = explain._shape(M); px = um/N; ok = np.isfinite(v); f = np.where(ok, v, 0.)
    med = np.median(v[ok]); f = np.where(ok, v-med, 0.); w = ok.astype(float); cv = lambda a, k: oaconvolve(a, k[::-1, ::-1].astype(float), mode="same")
    s1, s0, r1, r0 = cv(f, S), cv(w, S), cv(f, R), cv(w, R); good = (s0 > .8*S.sum()) & (r0 > .4*R.sum()); d = np.where(good, s1/np.maximum(s0, 1)-r1/np.maximum(r0, 1), np.nan)
    cy, cx = yy+(S.shape[0]-1)//2+(0 if S.shape[0] % 2 else 0), xx+(S.shape[1]-1)//2; cy = int(np.clip(cy, 0, N-1)); cx = int(np.clip(cx, 0, N-1))
    d = d-np.nanmedian(d); r = max(int(round(slack_um/px)), 1); Y, X = np.mgrid[-r:r+1, -r:r+1]; disk = Y*Y+X*X <= r*r; a = np.where(np.isfinite(d), abs(d), -1.)
    best = ndi.maximum_filter(a[::2, ::2], footprint=disk[::2, ::2]); g = good[::2, ::2]; z = best[g]; mid = np.median(z); sc = 1.4826*np.median(abs(z-mid))+1e-12
    ya, yb, xa, xb = max(cy-r, 0), cy+r+1, max(cx-r, 0), cx+r+1; loc = a[ya:yb, xa:xb]; dd = disk[ya-cy+r:ya-cy+r+loc.shape[0], xa-cx+r:xa-cx+r+loc.shape[1]]; loc = np.where(dd, loc, -1)
    if loc.max() < 0: return dict(yes=None, z=np.nan, diff=np.nan, rank=np.nan, base=np.nan)
    i = np.unravel_index(loc.argmax(), loc.shape); val = float(d[ya+i[0], xa+i[1]]); zz = (abs(val)-mid)/sc; return dict(yes=bool(zz > explain.CLEAR), z=float(zz), diff=val, rank=float((z >= abs(val)).mean()), base=float(((z-mid)/sc > explain.CLEAR).mean()))
