"""Turn checked frames into figure rows, a verdict table and slow-scan times."""
import numpy as np, pandas as pd
import figures as FG
SHORT = {"dark in BSD, little slope": "dark, flat", "bright in BSD, steep sides": "bright, steep", "bright in BSD, little slope": "bright, flat", "dark in BSD, steep sides": "dark, steep"}
SPEED = {"AFM": {"Brass": 1000/24.01**2, "default": 500/22**2}, "FIRE": {"default": 2000/22**2}, "EDS": {"default": 4050/40**2}}   # seconds per µm², recorded with the data
def _pred_text(p):
    out = []
    for t, v in p.items():
        out.append(f"AFM {'higher' if v > 0 else 'lower'}" if t == "AFM" else f"EDS: more of the heavier element" if (t == "EDS" and v > 0) else "EDS: less of the heavier element" if t == "EDS" else "FIRE: softer")
    return ", ".join(out)
def figure_rows(C, P, eds_key):
    px = P["px"]; um = P["um"]; rows = []; first_o = True
    for r in C:
        if r["kind"] == "overview": continue
        ch = [t for t in r["tools"] if t in ("AFM", "EDS", "FIRE")]; pr = _pred_text(r.get("pred", {}))
        why = r["reason"] + (f". Predicted: {pr}" if pr else "")
        if len(why) > 95: why = why[:95].rsplit(" ", 1)[0] + "\n" + why[len(why[:95].rsplit(" ", 1)[0])+1:]
        sc = {t: (v if np.isfinite(v) else None) for t, v in r.get("score", {}).items()} if r.get("score") else {}
        if r["kind"] == "faint areas":
            rows.append(dict(label="F", name="large faint areas (whole image)", chosen=ch, why=why, result=r.get("result", ""), w=um, at=[(um/2, um/2)], box=None, score={"EDS": None}, eds=eds_key,
                             survey=100*np.where(P["faint"]["ok"], P["faint"]["z"], np.nan), verdict=r["verdict"]))
        elif r["kind"] == "spot kind":
            base = r["why"].split(" (")[0]; n_ = r["why"].split("(")[1].split(" ")[0]; b = P["overview"]
            rows.append(dict(label="O", name=f"overview: {SHORT.get(base, base)} spots ({n_})", chosen=ch, why="typical spots in the overview frame", result=r["result"], w=max(4*r["size_um"], 1.5), at=r["at"], rin=.25,
                             box=[b[0]*px, b[1]*px, b[2]*px] if first_o else None, score=sc, eds=eds_key, verdict=r["verdict"])); first_o = False
        elif r["kind"] == "unit":                       # show the whole unit, not the part its outline picked
            wrap = lambda t, n=95: t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "\n" + wrap(t[len(t[:n].rsplit(" ", 1)[0])+1:], n)
            rows.append(dict(label=r["label"], name=f"unit: {r['why'][:40]}", chosen=ch, why="Rule R44: elements differ and the unit is wider than the EDS spread", result=wrap(r.get("result", "").split(" (tile z")[0], 75), w=1.03*r["side_um"],
                             at=[(r["y_um"]+r["side_um"]/2, r["x_um"]+r["side_um"]/2)], box=[r["y_um"], r["x_um"], r["side_um"]], score=sc, eds=eds_key, verdict=r["verdict"], ask=r.get("first") or None))
        elif r.get("mask") is not None:
            y, x, m = r["mask"]; cy, cx = (y+m.shape[0]/2)*px, (x+m.shape[1]/2)*px
            rows.append(dict(label=r["label"], name=f"{r['kind']}: {r['why'][:40]}", chosen=ch, why=why, result=r.get("result", ""), w=max(2.2*r["size_um"], min(r["side_um"], 10), 1.5), at=[(cy, cx)], sh=r["mask"],
                             box=[r["y_um"], r["x_um"], r["side_um"]], score=sc, eds=eds_key, verdict=r["verdict"], ask=r.get("first") or None))
    return rows
def verdict_table(C):
    return pd.DataFrame([dict(label=r["label"], kind=r["kind"], why=r["why"], tools=" + ".join(r["tools"]), prediction=_pred_text(r.get("pred", {})), confidence=r.get("confidence", ""),
                              result=r.get("result", ""), verdict=r["verdict"][1]) for r in C if r["kind"] != "overview"])
def scan_time(C, P, sample):
    """Area each slow tool would scan (frames using it; overlaps counted once), and minutes at the recorded speeds. Tip landing not included."""
    n = int(round(P["um"]/P["px"])); px = P["px"]; out = []
    for t in ("AFM", "FIRE", "EDS"):
        M = np.zeros((n, n), bool); spots = 0
        for r in C:
            if t not in r["tools"]: continue
            if r["kind"] == "faint areas": spots += 20; continue                     # 10 spots in each kind of area, about 1 µm² each
            if r["kind"] == "spot kind": b = P["overview"]; M[int(b[0]):int(b[0]+b[2]), int(b[1]):int(b[1]+b[2])] = True; continue
            if r.get("box") is not None and r["kind"] != "overview": y, x, h = [int(v) for v in r["box"]]; M[y:y+h, x:x+h] = True
        if not M.any() and not spots: continue
        sp = SPEED[t].get(sample, SPEED[t]["default"]); area = M.mean()*P["um"]**2+spots*1.
        out.append(dict(tool=t, share_of_image=f"{100*area/P['um']**2:.1f}%", minutes=round(area*sp/60, 1), whole_image_minutes=round(P["um"]**2*sp/60)))
    return pd.DataFrame(out)
def draw(sample, S, P, C, eds_key, note=""):
    maps_ = {}; tools = []
    for t, kind in (("AFM", "height"), ("EDS", "element"), ("FIRE", "stiffness")):
        ms = [m for m in S["maps"] if S["kind"][m] == kind]
        if not ms: continue
        tools.append(t); key = eds_key if t == "EDS" else t; src = eds_key if t == "EDS" else ms[0]; maps_[key] = FG.unit(S["maps"][src], 90 if t == "EDS" else 40)
    ok = np.isfinite(S["maps"][[m for m in S["maps"] if S["kind"][m] == "height"][0]]) if any(S["kind"][m] == "height" for m in S["maps"]) else None
    area = None
    if ok is not None and ok.mean() < .95: ys, xs = np.nonzero(ok); area = (xs.min()*P["px"], ys.min()*P["px"], (xs.max()-xs.min())*P["px"], (ys.max()-ys.min())*P["px"])
    return FG.draw(sample, S["se"], P["um"], P["px"], maps_, figure_rows(C, P, eds_key), tools, area, note=note+"\n\nPredictions are written before any map is read.\nWrong includes the opposite sign.")

def contrast_kind(r, clear=4.):
    """What the survey says the frame's contrast comes from: shape, composition, both, or unclear (SE only: cannot tell)."""
    c = r.get("clues") or {}
    if r["kind"] == "faint areas": return "composition (BSD brightness, level surface)"
    if r["kind"] == "overview": return "baseline of the material"
    if not c: return "cannot tell from SE alone"
    sh, br = abs(c.get("z_shape", 0)) > clear, abs(c.get("z_bright", 0)) > clear
    h = "higher" if c.get("z_shape", 0) > 0 else "lower"; b = "brighter" if c.get("bright", 0) > 0 else "darker"
    return (f"shape ({h}) and composition ({b} in BSD)" if sh and br else f"shape ({h})" if sh else f"composition ({b} in BSD)" if br else "unclear: neither clue is strong")
def clue_table(P):
    rows = []
    for r in P["frames"]:
        c = r.get("clues") or {}
        rows.append(dict(label=r["label"], kind=r["kind"], size_um=round(r["size_um"], 2) if np.isfinite(r["size_um"]) else None, confidence=r["confidence"],
                         height_clue=round(c["z_shape"], 1) if "z_shape" in c else None, brightness_clue=round(c["z_bright"], 1) if "z_bright" in c else None,
                         slope=round(c["slope"], 1) if "slope" in c else None, contrast_from=contrast_kind(r), tools=" + ".join(r["tools"]), prediction=_pred_text(r.get("pred", {}))))
    return pd.DataFrame(rows)
def recommend(C, P, material_blur_um=None):
    """Where a slower or finer scan is worth it, and why, from the verdicts."""
    out = []
    for r in C:
        if r["kind"] == "overview": continue
        v = r["verdict"][0]; t = " + ".join(x for x in r["tools"] if x in ("AFM", "EDS", "FIRE")) or "none"; s = r.get("size_um", np.nan)
        if r["tools"] == ["wait"]: rec = "take BSD or an SEM image at a tilt first; then decide"
        elif r.get("confidence") == "zoom the SEM first": rec = "too small in this survey: zoom the SEM before any slow scan"
        elif v == "right" and "AFM" in r["tools"] and np.isfinite(s) and s < 2: rec = f"AFM detail scan, 1 µm (or 0.5 µm) around it, slow: the {s:.2f} µm feature needs more pixels"
        elif v == "right" and "AFM" in r["tools"]: rec = "AFM at survey resolution is enough; a 1 µm detail only for roughness or edges"
        elif v == "right" and "EDS" in r["tools"]: rec = "EDS confirmed: longer dwell on a few spots only if exact composition is needed"
        elif v == "partly": rec = f"{t}: some show; scan the larger examples first, slower, to separate them from noise"
        elif v == "wrong": rec = "the chosen tool disagrees with the prediction: rescan slowly at higher resolution before trusting it, and check the rule"
        elif v == "unclear": rec = f"{t} did not show it at survey resolution: slower, finer scan (1 µm) if it matters, else skip"
        elif v == "nodata": rec = f"no {t} data here yet: scan it with {t}"
        else: rec = ""
        out.append(dict(label=r["label"], kind=r["kind"], tools=t, verdict=r["verdict"][1], recommendation=rec))
    return pd.DataFrame(out)
