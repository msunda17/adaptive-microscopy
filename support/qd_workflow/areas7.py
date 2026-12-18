"""Area picker, version 7: as areas6, but a repeating unit is chosen by units.choose_unit, and frames that end up inside the unit's frame are merged into it."""
import numpy as np, areas2, areas6
from units import choose_unit, REPEATS
def find_areas(se, quads=None, um=None, max_um=10., heights=None, **kw):
    se = np.asarray(se, float); n = len(se); k = um/n
    if quads is not None: return areas6.find_areas(se, quads, um, max_um=max_um, **kw)          # with BSD, typical small spots are already taken from frames that hold another pick
    keep = {}; real = areas2.pick_areas
    def grab(*a, **b): keep["P"] = real(*a, **b); return keep["P"]
    areas6.pick_areas = grab; A = areas6.find_areas(se, None, um, **kw); areas6.pick_areas = real
    x = se-np.median(se); x = x/(1.4826*np.median(abs(x))+1e-12); odd = [(a["label"], a["box"]) for a in A["areas"] if a["kind"] == "alone"]
    for p in [p for p in keep["P"]["picks"] if p["kind"] == "unit"]:
        a = next(a for a in A["areas"] if a["label"] == p["label"]); U = choose_unit(x, p["centres"], p["spacing"], odd, um, survey_um=max_um, heights=heights); a["units"] = U; c = U["chosen"]
        if c is None: a["why"] += "; no clean, typical unit found"; continue
        a["box"] = tuple(float(v) for v in c["box"]); g = sum(t["status"] == "good" for t in U["table"]); a["why"] = f"repeating unit, {g} of {len(U['table'])} are clean and typical, spacing {p['spacing']*k:.3g} um"+(f"; shares its frame with {c['shares']}" if c["shares"] else ""); a["shares"] = c["shares"]
        y, z, h = a["box"]; a["parts"] = [l for l, b in odd if b[0] >= y-1 and b[1] >= z-1 and b[0]+b[2] <= y+h+1 and b[1]+b[2] <= z+h+1]; a["repeats"] = [(t["y"], t["x"]) for t in U["repeats"]]
        A["areas"] = [b for b in A["areas"] if b["label"] not in a["parts"]]                      # one scan covers both
    return A
