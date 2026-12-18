"""One entry point for the workflow, with a choice of input: SE + BSD, or SE only.
mode='auto' uses BSD when the four quadrants are given. Ground-truth maps are never used here.

    plan = run(se, um, quads=None, material=None, mode='auto')
    plan['frames']  : table, one row per frame (unusual features, typical spots, overview frame)
    plan['mode']    : 'SE+BSD' or 'SE only'
"""
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter as G
import areas5, areas6, areas3_se, explain, rules2, outline2, overview as OVm
SE_SCALE = .55   # SE features stand out about 0.55 times as strongly as in BSD (median over the SE+BSD frames of brass and both polymer areas)
SE_STRONG = 75   # SE only: a frame must be in the top quarter of its region, not the top tenth, because there is only one kind of evidence
def confidence(size_px):
    return "confident" if size_px > 12 else "check" if size_px >= 6 else "zoom the SEM first"
def _frames_se(se, um, max_um, min_strength):
    areas3_se.STRONG = SE_STRONG; P = areas3_se.pick_se(se); fq = {k: se for k in ("SW", "SE", "NW", "NE")}
    c = areas5.combine(P, se, fq, um, max_um=max_um, min_strength=min_strength*SE_SCALE); out = []
    for a in c["areas"]:
        m = a["members"]; g = a.get("groups", [])
        out.append(dict(box=a["box"], label="+".join(sorted(p["label"] for p in m)) or "/".join(g), kind=("together" if len(m) > 1 else "alone") if m else "typical", why="seen in SE" if m else "typical spot: "+", ".join(q["why"] for q in P["groups"] if q["label"] in g)))
    return out, P
def run(se, um, quads=None, material=None, mode="auto", max_um=10., min_strength=15., frame_um=10., units=True):
    se = np.asarray(se, float); n = len(se); px = um/n
    if mode == "auto": mode = "SE+BSD" if quads is not None else "SE only"
    if mode == "SE+BSD" and quads is None: raise ValueError("SE+BSD needs the four BSD quadrants")
    mat = rules2.material_rules(material or {}); rows = []
    if mode == "SE+BSD":
        A = areas6.find_areas(se, quads, um, max_um=max_um, min_strength=min_strength); total = sum(np.asarray(v, float) for v in quads.values()); rel = areas5.relief(quads)
        slope = __import__("areas3").bsd_channels(quads)[1]; sl = G(slope, 1.5*n/1000); slz = (sl-np.median(sl))/(1.4826*np.median(abs(sl-np.median(sl)))+1e-12); frames = [dict(box=a["box"], label=a["label"], kind=a["kind"], why=a["why"]) for a in A["areas"]]
    else:
        frames, P = _frames_se(se, um, max_um, min_strength); total = se
        if units:                                   # repeating samples: one clean, typical unit (areas7 / units.py), as in the SE-only branch of v2
            import areas7
            for a in areas7.find_areas(se, None, um, max_um=max_um)["areas"]:
                if a["kind"] == "unit" and a.get("units", {}).get("chosen") is not None: frames.append(dict(box=a["box"], label="U", kind="unit", why=a["why"]))
    for f in frames:
        M = outline2.main_part(total, f["box"], se_only=(mode == "SE only"))[0]          # the tighter outline used in the per-sample figures
        if M is None: M = explain.feature_mask(se, total, f["box"])
        size_px = float(np.sqrt(M.sum())) if M is not None else f["box"][2]/3
        r = dict(label=f["label"], kind=f["kind"], why=f["why"], y_um=f["box"][0]*px, x_um=f["box"][1]*px, side_um=f["box"][2]*px, size_um=size_px*px, confidence=confidence(size_px))
        if mode == "SE+BSD" and M is not None:
            c = explain.look(rel, total, slope, M, px); c["slope"] = float(np.mean(slz[M])); j = rules2.judge(c, mat)
            r["tools"] = " + ".join(t for t in ("AFM", "EDS", "FIRE") if j.get(t, ("no",))[0] == "yes") or "nothing slow"
            r["reason"] = "; ".join(sum((j[t][1] for t in j if j[t][0] == "yes"), [])) or "survey gives no reason"
            r["first"] = "; ".join(a for a, _ in rules2.extra_images(c, j, True))
        else:
            r["tools"] = "wait"; r["reason"] = "SE alone cannot tell height from material"; r["first"] = "BSD, or SEM at a tilt"
        rows.append(r)
    # overview frame
    if mode == "SE+BSD": spots = __import__("areas3").pick_both(se, quads)["spots"]
    else: spots = [dict(y=o["y"], x=o["x"], size=o["size"], group=o["group"]) for o in P["spots"]]
    W = int(round(frame_um/px))
    if spots:
        fy, fx, C, _ = OVm.choose_frame(spots, n, W)
        rows.append(dict(label="O", kind="overview", why=f"every kind of spot ({', '.join(str(c) for c in C.iloc[0].cnt)}) and {100*C.iloc[0].flat:.0f}% flat background", y_um=fy*px, x_um=fx*px, side_um=W*px, size_um=np.nan, confidence="",
                         tools="per spot kind, as for typical spots" if mode == "SE+BSD" else "wait", reason="baseline of the material", first="" if mode == "SE+BSD" else "BSD, or SEM at a tilt"))
    return dict(mode=mode, frames=pd.DataFrame(rows))
