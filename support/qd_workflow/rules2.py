"""Version 2. Slow tools (AFM, EDS, FIRE) are used only where the survey images give a reason. Nothing slow is run just to look around:
no quick EDS pass and no FIRE trial. Where the survey is not enough, the rules ask for cheap extra images instead (BSD, or SEM at a tilt)."""
import numpy as np
from explain import bse_yield, electron_range_um, seen_by_eds
CLEAR = 4.          # a clue counts when it is this many robust standard deviations from the same shape at random places
STEEP = 5.6         # BSD slope clue above which a dark spot also needs a height check
EDS_MAX_S = 600.    # longest sensible EDS time on one spot, seconds
ELEMENT_MIN = .02   # smallest difference in weight fraction that is worth testing
def material_rules(m):
    """m: {} if unknown, or parts=[dict(name, w, density, gpa)], kv_eds. Returns what the material ADDS."""
    P = m.get("parts", []); out = dict(known=bool(P), blur_um=None, differ=None, fire="no", fire_why="stiffness unknown: ask the user for the material", dark_is_soft=None)
    if not P: return out
    out["blur_um"] = max(electron_range_um(p["w"], p["density"], m["kv_eds"]) for p in P); el = [seen_by_eds(p["w"]) for p in P]; d = {e: max(q.get(e, 0) for q in el)-min(q.get(e, 0) for q in el) for e in set().union(*el)}; e = max(d, key=d.get); hi = max(q.get(e, 0) for q in el); out["differ"] = (e, d[e], d[e]/hi)
    g = [p["gpa"] for p in P]; soft = min(g) < 10 and max(g)/min(g) > 1.5; out["fire"] = "yes" if soft else "no"; out["fire_why"] = f"soft ({min(g):g} GPa) and stiffness differs {max(g)/min(g):.0f}x" if soft else f"too stiff ({min(g):g} GPa or more)" if min(g) >= 10 else "the parts are equally stiff"
    if soft: i, j = int(np.argmin(g)), int(np.argmax(g)); out["dark_is_soft"] = bse_yield(P[i]["w"]) < bse_yield(P[j]["w"])
    return out
def eds_seconds(contrast, counts_per_s):
    """Time on each of two spots so that a relative difference 'contrast' stands CLEAR standard deviations out of counting noise."""
    return np.inf if contrast <= 0 or counts_per_s <= 0 else 2*(CLEAR/contrast)**2/counts_per_s
def judge(f, mat, rate=None, hit=None, has_bsd=True):
    """f: size, z_shape, bright (%), z_bright, slope. rate: counts per second in the line of interest, from the quick pass. hit: elements the quick pass found here.
    Returns {tool: (answer, [reasons])}. Answers: yes, no, after AFM, trial (measure one example, then decide)."""
    up, br = abs(f["z_shape"]) > CLEAR, abs(f["z_bright"]) > CLEAR; out = {}
    # EDS: four tests
    r = []; ok = True
    if hit: r.append("quick pass found "+", ".join(hit)+" here")
    else:
        if mat["known"]:
            e, d, rel = mat["differ"]; same = d < ELEMENT_MIN
            if same: r.append("the expected materials have the same elements (EDS can't see hydrogen)")
            else: r.append(f"{e} differs by {100*d:.0f}%")
            if f["size"] < mat["blur_um"]: ok = False; r.append(f"feature is {f['size']:.1f} um, EDS blurs over {mat['blur_um']:.1f} um")
            else: r.append("larger than the EDS blur")
            if rate is not None and not same:
                t = eds_seconds(max(rel, 0), rate)
                if not np.isfinite(t) or t > EDS_MAX_S: ok = False; r.append(f"needs about {t/60:.0f} min per spot")
                else: r.append(f"needs about {max(t, 1):.0f} s per spot")
        else: ok = False; r.append("material unknown: ask the user")
        if not br: ok = False; r.append("brightness does not differ")
    alone = not hit and ok and mat["known"] and mat["differ"][1] < ELEMENT_MIN          # only the material argues against EDS: that is not enough to say no
    out["EDS"] = ("no" if alone else "yes" if hit or (ok and not up) else "after AFM" if ok else "no", r+(["the shape may explain the brightness: check with AFM first"] if ok and up and not hit else []))
    # FIRE: only present when the material adds it
    if mat["fire"] != "no":
        dark = br and f["bright"] < 0
        if mat["fire"] == "trial": out["FIRE"] = ("trial" if br else "no", [mat["fire_why"]])
        elif not br: out["FIRE"] = ("no", ["brightness does not differ"])
        else: soft = dark == bool(mat["dark_is_soft"]); out["FIRE"] = ("yes", ["looks like the softer material"]) if soft else ("no", ["looks like the stiffer material or a height change"])
    if not has_bsd:                                   # height and material cannot be told apart: no slow scan yet
        return {t: ("wait", ["take BSD first"]) for t in ("AFM", "EDS")+(("FIRE",) if mat["fire"] != "no" else ())}
    # AFM
    fire = out.get("FIRE", ("no",))[0] == "yes"
    if fire: a = ("yes", ["BSD also predicts a height difference"]) if f["slope"] > STEEP or abs(f["z_shape"]) > HIGH else ("no", ["looks flat in BSD"])
    elif up: a = ("yes", ["BSD predicts "+("higher" if f["z_shape"] > 0 else "lower")])
    elif br and out["EDS"][0] != "yes": a = ("yes", ["brightness differs and nothing else can test it"])
    else: a = ("no", ["looks level in BSD"])
    out["AFM"] = a; return out

SURVEY_UM = 10.     # AFM survey width; combined frames are never wider than this
DETAIL_UM = 1.      # width of a close-up for texture or an edge
MIN_PIXELS = 10     # pixels needed across a feature to trust its height
MARGIN = 4.         # height scan width, in feature widths (3 to 5)
def afm_scan(question, size_um, pixels=512):
    """Which AFM frame answers the question? question: 'population' (how many, what types, how typical), 'height' (how high or wide) or 'detail' (texture, an edge).
    Returns (list of scan widths in um, note)."""
    need = max(MARGIN*size_um, DETAIL_UM); fits = 3*size_um <= SURVEY_UM; across = size_um/(SURVEY_UM/pixels)
    if question == "population": return [SURVEY_UM], "survey: aim for at least 10 features inside"
    if question == "height":
        if not fits: return [], f"{size_um:.1f} um is too wide to fit in the survey with level ground around it: use a wider AFM scan if the scanner allows, or measure one edge"
        return ([SURVEY_UM], f"the survey is enough: {across:.0f} pixels across") if across >= MIN_PIXELS else ([SURVEY_UM, round(min(need, SURVEY_UM), 1)], f"survey gives only {across:.0f} pixels across: add a closer scan")
    return [SURVEY_UM, DETAIL_UM], "survey to find and center it, then a close-up of the part of interest"

HIGH = 9.           # on soft samples: BSD height clue above which AFM is needed as well (between the flat and the steep spots of the polymer fine area)
DEEP = 5.           # a dark feature this many % darker than its surroundings may be a deep hole or crack
def extra_images(f, answer, has_bsd=True):
    """Cheap images to take before a slow scan. Returns [(image, reason)]."""
    out = []; dark = f["z_bright"] < -CLEAR
    if not has_bsd and (abs(f["z_bright"]) > CLEAR): out.append(("BSD", "SE brightness alone cannot separate height from material"))
    if dark and f["bright"] < -DEEP and (not has_bsd or (answer.get("AFM", ("no",))[0] == "yes" and f["z_shape"] < -CLEAR)): out.append(("SEM at a tilt", "it may be deep: the depth decides if AFM is needed and how slowly to scan"))
    return out
