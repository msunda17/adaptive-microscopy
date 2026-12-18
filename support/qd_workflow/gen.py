
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
N = 512
def _grid(): return np.mgrid[:N, :N].astype(float)
def soft(d, w=1.0): return 1/(1+np.exp(np.clip(d/w, -40, 40)))     # 1 inside (d<0), 0 outside
def wobble(rng, n, scale, amp): return ndi.gaussian_filter1d(rng.normal(size=n+8*scale), scale)[4*scale:4*scale+n]*amp*np.sqrt(scale*3.5)

class Canvas:
    """A dummy SE image that remembers exactly what was drawn on it."""
    def __init__(s, rng): s.rng, s.im, s.truth, s.used = rng, np.zeros((N, N)), {}, np.zeros((N, N), bool)
    def log(s, name, mask, **k): s.truth.setdefault(name, []).append(dict(mask=mask, **k))
    def spot(s, r, region=None, gap=4):
        for _ in range(400):
            y, x = s.rng.uniform(r+4, N-r-4, 2); yy, xx = np.ogrid[:N, :N]; m = (yy-y)**2+(xx-x)**2 < (r+gap)**2
            if not (s.used & m).any() and (region is None or region[int(y), int(x)]): s.used |= m; return y, x
        return None

def _discs(c, kind, sign, a, region, n=None, rr=(3, 10)):
    yy, xx = _grid()
    for _ in range(n or c.rng.integers(10, 26)):
        r = c.rng.uniform(*rr); p = c.spot(r*1.3, region)
        if p is None: continue
        d = np.hypot(yy-p[0], xx-p[1]); c.im += sign*a*c.rng.uniform(.8, 1.2)*soft(d-r, 1); c.log(kind, d < r, y=p[0], x=p[1], r=r)
def bright_particles(c, a, region): _discs(c, 'bright_particles', 1, a, region)
def dark_spots(c, a, region): _discs(c, 'dark_spots', -1, a, region)
def relief_bumps(c, a, region):
    yy, xx = _grid(); th = c.rng.uniform(0, 2*np.pi)
    for _ in range(c.rng.integers(10, 22)):
        r = c.rng.uniform(4, 9); p = c.spot(r*2, region)
        if p is None: continue
        dy, dx = yy-p[0], xx-p[1]; u = (dx*np.cos(th)+dy*np.sin(th))/r; q = (dx**2+dy**2)/r**2; c.im += 2.2*a*u*np.exp(-q); c.log('relief_bumps', q < 1.7, y=p[0], x=p[1], r=r)
def rings(c, a, region):
    yy, xx = _grid()
    for _ in range(c.rng.integers(5, 11)):
        r = c.rng.uniform(9, 22); p = c.spot(r+4, region)
        if p is None: continue
        d = np.hypot(yy-p[0], xx-p[1]); c.im += a*np.exp(-((d-r)/2)**2); c.log('rings', d < r+3, y=p[0], x=p[1], r=r)
def large_pit(c, a, region):
    yy, xx = _grid(); r = c.rng.uniform(26, 42); p = c.spot(r*1.2, region, 2)
    if p is None: return
    t = np.arctan2(yy-p[0], xx-p[1]); ph = c.rng.uniform(0, 6.28, 4); R = r*(1+.28*np.cos(2*t+ph[0])+.13*np.cos(3*t+ph[1])+.08*np.cos(5*t+ph[2])); d = np.hypot(yy-p[0], xx-p[1])-R
    c.im += -2.2*a*soft(d, 1.5)+1.1*a*np.exp(-((d-4)/3.5)**2)*(1+np.cos(t-ph[3]))/2; c.log('large_pit', d < 2, y=p[0], x=p[1], r=r)
def scratches(c, a, region):
    yy, xx = _grid(); th0 = c.rng.uniform(0, np.pi)
    for _ in range(c.rng.integers(4, 10)):
        th = c.rng.uniform(0, np.pi); y, x = c.rng.uniform(90, N-90, 2); d = (xx-x)*np.sin(th)-(yy-y)*np.cos(th); w = c.rng.uniform(.9, 1.6); s = c.rng.choice([-1, 1]); c.im += s*.9*a*np.exp(-(d/w)**2); c.log('scratches', abs(d) < 2.5)
def _path(c, length, scale, amp):
    th = c.rng.uniform(0, 2*np.pi); n = int(length); ang = th+np.cumsum(wobble(c.rng, n, scale, amp)); y = np.cumsum(np.sin(ang)); x = np.cumsum(np.cos(ang)); cy, cx = c.rng.uniform(.35*N, .65*N, 2); return y-y.mean()+cy, x-x.mean()+cx
def _stroke(c, y, x, w):
    m = np.ones((N, N), bool); ok = (y > 0) & (y < N-1) & (x > 0) & (x < N-1); m[y[ok].round().astype(int), x[ok].round().astype(int)] = False; d = ndi.distance_transform_edt(m); return np.exp(-(d/w)**2), d
def cracks(c, a, region):
    for _ in range(c.rng.integers(1, 3)):
        y, x = _path(c, c.rng.uniform(260, 420), 4, .045); g, d = _stroke(c, y, x, 1.8); m = d < 3
        for _ in range(c.rng.integers(1, 4)):
            i = c.rng.integers(30, len(y)-30); L = int(c.rng.uniform(50, 110)); t = np.arctan2(y[i+3]-y[i-3], x[i+3]-x[i-3])+c.rng.choice([-1, 1])*c.rng.uniform(.6, 1.1); an = t+np.cumsum(wobble(c.rng, L, 4, .045)); g2, d2 = _stroke(c, y[i]+np.cumsum(np.sin(an)), x[i]+np.cumsum(np.cos(an)), 1.5); g = np.maximum(g, g2); m |= d2 < 3
        c.im -= 1.4*a*g; c.log('cracks', m)
def fibres(c, a, region):
    for _ in range(c.rng.integers(3, 7)):
        y, x = _path(c, c.rng.uniform(130, 260), 30, .012); s = c.rng.uniform(-130, 130, 2); g, d = _stroke(c, y+s[0], x+s[1], 2.6); c.im += 1.3*a*g; c.log('fibres', d < 4)
def _voronoi(c, n):
    p = c.rng.uniform(-40, N+40, (n, 2)); yy, xx = _grid(); P = np.c_[yy.ravel()+ndi.gaussian_filter(c.rng.normal(size=(N, N)), 8).ravel()*45, xx.ravel()+ndi.gaussian_filter(c.rng.normal(size=(N, N)), 8).ravel()*45]; d, i = cKDTree(p).query(P, k=2); return (d[:, 1]-d[:, 0]).reshape(N, N), i[:, 0].reshape(N, N)
def grain_boundaries(c, a, region):
    e, lab = _voronoi(c, c.rng.integers(22, 45)); R = np.ones((N, N), bool) if region is None else region; s = c.rng.choice([-1, 1]); c.im += (s*.9*a*np.exp(-(e/2.2)**2)+(c.rng.normal(0, .10*a, lab.max()+1))[lab])*R; c.log('grain_boundaries', (e < 4) & R)
def terraces(c, a, region):
    yy, xx = _grid(); R = np.ones((N, N), bool) if region is None else region; th = c.rng.uniform(0, 2*np.pi); w = c.rng.uniform(38, 62); u = xx*np.cos(th)+yy*np.sin(th)+ndi.gaussian_filter(c.rng.normal(size=(N, N)), 28)*320; k = u/w; f = k-np.floor(k); st = np.floor(k)+soft((1-f)*w-1.0, .8)*0; st = st-np.median(st[R]); c.im += np.clip(st, -5, 5)*.42*a*R; e = np.minimum(f, 1-f)*w; c.log('terraces', (e < 3) & R)
def domains(c, a, region):
    R = np.ones((N, N), bool) if region is None else region; z = ndi.gaussian_filter(c.rng.normal(size=(N, N)), 45); z -= np.quantile(z[R], c.rng.uniform(.55, .75)); g = z/np.abs(np.gradient(z)).sum(0).mean(); m = (g > 0) & R; c.im += c.rng.choice([-1, 1])*.85*a*soft(-g, 1.2)*R; c.log('domains', m)
def texture_domains(c, a, region):
    R = np.ones((N, N), bool) if region is None else region; z = ndi.gaussian_filter(c.rng.normal(size=(N, N)), 45); m = (z > np.quantile(z[R], .6)) & R; t = ndi.gaussian_filter(c.rng.normal(size=(N, N)), 1.3); c.im += .75*a*t/t.std()*m; c.log('texture_domains', m)
def lamellae(c, a, region):
    yy, xx = _grid(); R = np.ones((N, N), bool) if region is None else region; th = c.rng.uniform(.25, np.pi-.25); L = c.rng.uniform(11, 24); u = (xx*np.cos(th)+yy*np.sin(th)+ndi.gaussian_filter(c.rng.normal(size=(N, N)), 30)*90)/L; c.im += .5*a*np.tanh(2*np.sin(2*np.pi*u))*R; c.log('lamellae', R.copy(), period=L)
def lattice(c, a, region):
    yy, xx = _grid(); R = np.ones((N, N), bool) if region is None else region; L = c.rng.uniform(24, 42); th = c.rng.uniform(0, np.pi/3); gam = c.rng.choice([np.pi/3, np.pi/2]); A = L*np.array([[np.sin(th), np.cos(th)], [np.sin(th+gam), np.cos(th+gam)]]); k = np.arange(-40, 41); I, J = np.meshgrid(k, k); P = I.ravel()[:, None]*A[0]+J.ravel()[:, None]*A[1]+N/2; r = L*c.rng.uniform(.26, .34)
    Rin = ndi.binary_erosion(np.pad(R, 1), iterations=int(r+2))[1:-1, 1:-1]; ok = (P > 0).all(1) & (P < N-1).all(1); P = P[ok]; P = P[Rin[P[:, 0].astype(int), P[:, 1].astype(int)]]+c.rng.normal(0, .02*L, (Rin[P[:, 0].astype(int), P[:, 1].astype(int)].sum(), 2)); core = ndi.binary_erosion(np.pad(R, 1), iterations=int(1.6*L))[1:-1, 1:-1]; inner = np.flatnonzero(core[P[:, 0].astype(int), P[:, 1].astype(int)]); bad = c.rng.choice(inner, min(3, len(inner)), replace=False) if len(inner) else []
    for i, (y, x) in enumerate(P):
        d = np.hypot(yy-y, xx-x)
        if i in bad:
            kind = ['missing', 'small', 'split'][list(bad).index(i)]; c.log('odd_repeats', d < r+2, y=y, x=x, r=r, kind=kind)
            if kind == 'missing': continue
            if kind == 'small': c.im += a*soft(d-.5*r, 1); continue
            c.im += a*soft(d-r, 1)*(1-1.2*(abs((xx-x)*.6+(yy-y)*.8) < 2.2)); continue
        c.im += a*soft(d-r, 1)
    c.log('lattice', R.copy(), period=L, n=len(P)); c.used |= R
def large_circle(c, a, region):
    yy, xx = _grid(); r = c.rng.uniform(120, 190); y, x = N/2+c.rng.uniform(-35, 35, 2); d = np.hypot(yy-y, xx-x)-r; c.im += -.8*a*soft(d, 1.5); c.log('large_circle', d < 0, y=y, x=x, r=r)
def scan_streaks(c, a, region):
    r = np.zeros(N)
    for _ in range(c.rng.integers(10, 22)): r[c.rng.integers(0, N)] += c.rng.choice([-1, 1])*c.rng.uniform(.5, 1)
    c.im += (a*.7*r+c.rng.normal(0, .07*a, N))[:, None]; c.log('scan_streaks', np.repeat((abs(r) > 0)[:, None], N, 1))
DRAW = {f.__name__: f for f in (bright_particles, dark_spots, relief_bumps, rings, large_pit, scratches, cracks, fibres, grain_boundaries, terraces, domains, texture_domains, lamellae, lattice, large_circle, scan_streaks)}
AREA = ['lattice', 'lamellae', 'terraces', 'grain_boundaries', 'texture_domains', 'domains', 'large_circle']     # these fill regions, so few can share one image

def make(kinds, seed, noise=.16, strength=1.0, shading=.35, regions=None):
    rng = np.random.default_rng(seed); c = Canvas(rng); area = [k for k in AREA if k in kinds]; yy, xx = _grid(); regions = dict(regions or {})
    split = [k for k in area if k not in ('large_circle', 'domains') and k not in regions]
    if len(split) >= 2:
        w = ndi.gaussian_filter1d(rng.normal(size=N), 40)*110; L = xx < N/2+w[:, None]; regions.update({split[0]: L, split[1]: ~L})
    for k in area: DRAW[k](c, strength*rng.uniform(.8, 1.2), regions.get(k))
    for k in DRAW:
        if k in kinds and k not in AREA: DRAW[k](c, strength*rng.uniform(.8, 1.2), regions.get(k))
    s = rng.normal(size=3); im = ndi.gaussian_filter(c.im, .8)+shading*(s[0]*xx/N+s[1]*yy/N+s[2]*(xx/N-.5)**2); return im+rng.normal(0, noise, (N, N)), c.truth
def random_kinds(rng):
    k = list(rng.choice(AREA, rng.choice([0, 1, 2], p=[.3, .5, .2]), replace=False)); pts = [x for x in DRAW if x not in AREA]; return k+list(rng.choice(pts, rng.integers(1, 5), replace=False))
