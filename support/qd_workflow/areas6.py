
"""One call for any image: SE with the four BSD quadrants, or SE alone."""
import numpy as np
from areas2 import pick_areas
from areas3 import pick_both
from areas5 import combine, feature_strength, feature_size, scan_time

def find_areas(se, quads=None, um=None, max_um=24., min_strength=15., **kw):
    """Returns a list of areas to scan. Without BSD there is no height estimate, so nothing is combined and no shape or brightness evidence is given."""
    se = np.asarray(se, float); n = len(se); k = um/n
    if quads is not None:
        P = pick_both(se, quads); c = combine(P, se, quads, um, max_um=max_um, min_strength=min_strength, **kw); out = []
        for a in c['areas']:
            m = a['members']; typ = sorted({p['type'] for p in m}); g = a.get('groups', [])
            out.append(dict(box=a['box'], label='+'.join(sorted(p['label'] for p in m)) or '/'.join(g), kind=('together' if len(m) > 1 else 'alone') if m else 'typical', parts=[p['box'] for p in m], why='; '.join(typ) if m else 'typical spot: '+', '.join(q['why'] for q in P['groups'] if q['label'] in g)))
        return dict(areas=out, dropped=[p['label'] for p in c['dropped']], regions=P['regions'], bsd=True)
    P = pick_areas(se); out, gone = [], []
    for p in P['picks']:
        s = feature_strength(se, p['box'])
        if p['kind'] == 'unusual' and s < min_strength: gone.append(p['label']); continue
        if p['kind'] in ('typical', 'border'): continue
        w = ', '.join(p['why'])+(f", spacing {p['spacing']*k:.3g} um" if 'spacing' in p else '')
        out.append(dict(box=p['box'], label=p['label'], kind={'unusual': 'alone', 'unit': 'unit', 'common': 'typical'}[p['kind']], parts=[], why=w, strength=s, region=p['region']))
    return dict(areas=out, dropped=gone, regions=P['regions'], bsd=False)
