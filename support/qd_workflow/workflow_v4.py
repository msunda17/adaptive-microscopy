"""Full workflow: frames -> clues -> tools with a written prediction -> check against every map -> verdict.
Maps are used only in check(); plan() never sees them."""
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter as G
import areas3, areas5, areas6, areas7, areas3_se, explain, rules2, outline2, finders2, truth as T, overview as OVm
from workflow_v3 import SE_SCALE, SE_STRONG, confidence, _frames_se
CLEAR = 4.
FAINT_SHARE = .66   # one bell-shaped population gives 0.64 (2/pi); brass gives 0.67, so this is close to the limit
HEAVIER = {"EDS zinc": +1}      # brighter in BSD -> more of this element (Zn is heavier than Cu); other element maps: no sign predicted
def _mask_sh(M):
    ys, xs = np.nonzero(M); return (ys.min(), xs.min(), M[ys.min():ys.max()+1, xs.min():xs.max()+1])
def plan(se, um, quads=None, material=None, mode="auto", max_um=10., min_strength=15., frame_um=10., units=True):
    repeats = None
    se = np.asarray(se, float); n = len(se); px = um/n
    if mode == "auto": mode = "SE+BSD" if quads is not None else "SE only"
    mat = rules2.material_rules(material or {}); rows = []
    if mode == "SE+BSD":
        A = areas6.find_areas(se, quads, um, max_um=max_um, min_strength=min_strength); total = sum(np.asarray(v, float) for v in quads.values()); rel = areas5.relief(quads)
        slope = areas3.bsd_channels(quads)[1]; sl = G(slope, 1.5*n/1000); slz = (sl-np.median(sl))/(1.4826*np.median(abs(sl-np.median(sl)))+1e-12)
        frames = [dict(box=a["box"], label=a["label"], kind=a["kind"], why=a["why"]) for a in A["areas"]]
    else:
        frames, P = _frames_se(se, um, max_um, min_strength); total = se
        if units:
            A7 = areas7.find_areas(se, None, um, max_um=max_um)["areas"]
            U7 = next((a for a in A7 if a["kind"] == "unit" and a.get("units", {}).get("chosen") is not None), None)
            if U7 is not None:        # a repeating sample: the unit takes the overview frame's place; an odd feature inside the unit's frame shares it
                shared = [a for a in areas6.find_areas(se, None, um)["areas"] if a["label"] in U7.get("parts", []) and a["kind"] == "alone"]
                frames = [dict(box=a["box"], label=a["label"], kind="alone", why=a["why"]) for a in A7 if a["kind"] == "alone"] + \
                         [dict(box=a["box"], label=a["label"], kind="alone", why=a["why"] + ", inside the unit's frame") for a in shared]
                frames.sort(key=lambda f: int(f["label"]) if str(f["label"]).isdigit() else 99)
                frames.append(dict(box=U7["box"], label="U", kind="unit", why=U7["why"])); repeats = [(float(y), float(x)) for y, x in U7["repeats"]]
    for f in frames:
        M = outline2.main_part(total, f["box"], se_only=(mode == "SE only"))[0]
        if M is None: M = explain.feature_mask(se, total, f["box"])
        size_px = float(np.sqrt(M.sum())) if M is not None else f["box"][2]/3
        r = dict(label=f["label"], kind=f["kind"], why=f["why"], box=f["box"], y_um=f["box"][0]*px, x_um=f["box"][1]*px, side_um=f["box"][2]*px, size_um=size_px*px, confidence=confidence(size_px), mask=None if M is None else _mask_sh(M))
        if mode == "SE+BSD" and M is not None:
            c = explain.look(rel, total, slope, M, px); c["slope"] = float(np.mean(slz[M])); j = rules2.judge(c, mat)
            tools = [t for t in ("AFM", "EDS", "FIRE") if j.get(t, ("no",))[0] == "yes"]
            pred = {}
            if "AFM" in tools: pred["AFM"] = +1 if c["z_shape"] > 0 else -1                       # +1 higher, -1 lower
            if "EDS" in tools: pred["EDS"] = +1 if c["bright"] > 0 else -1                        # +1 more of the heavier element
            if "FIRE" in tools: pred["FIRE"] = -1                                                 # chosen only where it looks like the softer part: lower stiffness
            r.update(tools=tools, pred=pred, clues=c, reason="; ".join(sum((j[t][1] for t in j if j[t][0] == "yes"), [])) or "survey gives no reason",
                     first="; ".join(a for a, _ in rules2.extra_images(c, j, True)))
        elif f["kind"] == "unit" and mat["known"] and mat["differ"] and mat["differ"][1] >= rules2.ELEMENT_MIN and mat["blur_um"] and r["side_um"] > 2*mat["blur_um"]:
            # R44: a repeating unit can go to EDS without BSD. The question is composition across the unit, not height.
            e = mat["differ"][0]
            r.update(tools=["EDS"], pred={"EDS": +1}, clues={}, reason=f"R44: repeating unit; {e} differs by {100*mat['differ'][1]:.0f}% between the parts and the unit is wider than the EDS spread ({mat['blur_um']:.1f} µm). Predicted: the brighter parts hold the heavier part's elements",
                     first="BSD, or SEM at a tilt, before any AFM")
        else: r.update(tools=["wait"], pred={}, clues={}, reason="SE alone cannot tell height from material", first="BSD, or SEM at a tilt")
        rows.append(r)
    # large faint areas: BSD brightness differs over more than the EDS spread, with the surface level
    faint = None
    if mode == "SE+BSD" and mat["known"] and mat["differ"] and mat["differ"][1] >= rules2.ELEMENT_MIN and mat["blur_um"]:
        big = np.zeros((n, n), bool)
        for r in rows:
            if r["mask"] is not None and r["size_um"] > 2*mat["blur_um"]: y, x, m = r["mask"]; big[y:y+m.shape[0], x:x+m.shape[1]] |= m
        R = finders2.faint_regions(total, um, blur_um=mat["blur_um"], exclude=big)
        if R["share"] > FAINT_SHARE:
            faint = R; e = mat["differ"][0]
            rows.append(dict(label="F", kind="faint areas", why=f"large areas whose BSD brightness differs by {R['contrast']:.2f}% over more than the EDS spread ({mat['blur_um']:.1f} µm); split explains {100*R['share']:.0f}% of the brightness variance",
                             box=None, y_um=0, x_um=0, side_um=um, size_um=np.nan, confidence="confident", mask=None, tools=["EDS"], pred={"EDS": +1}, clues={},
                             reason=f"{e} differs by {100*mat['differ'][1]:.0f}% between the phases; areas wider than the EDS spread", first=""))
    # overview frame
    if repeats: return dict(mode=mode, um=um, px=px, frames=rows, faint=faint, overview=None, material=material, repeats=repeats)
    spots = areas3.pick_both(se, quads)["spots"] if mode == "SE+BSD" else [dict(y=o["y"], x=o["x"], size=o["size"], group=o["group"]) for o in P["spots"]]
    W = int(round(frame_um/px)); ov = None
    if spots:
        fy, fx, C, _ = OVm.choose_frame(spots, n, W); ov = (fy, fx, W)
        rows.append(dict(label="O", kind="overview", why=f"every kind of spot ({', '.join(str(c) for c in C.iloc[0].cnt)}) and {100*C.iloc[0].flat:.0f}% flat background", box=(fy, fx, W), y_um=fy*px, x_um=fx*px, side_um=W*px,
                         size_um=np.nan, confidence="", mask=None, tools=["per spot kind"] if mode == "SE+BSD" else ["wait"], pred={}, clues={}, reason="baseline of the material", first="" if mode == "SE+BSD" else "BSD, or SEM at a tilt"))
    return dict(mode=mode, um=um, px=px, frames=rows, faint=faint, overview=ov, material=material, repeats=None)
def _tool_maps(maps, kinds):
    out = {"AFM": [m for m in maps if kinds[m] == "height"], "EDS": [m for m in maps if kinds[m] == "element"], "FIRE": [m for m in maps if kinds[m] == "stiffness"]}
    return out
def _status(z, d, want):
    if z is None or not np.isfinite(z): return "no data"
    if z <= CLEAR: return "not clear"
    return "clear" if want is None or np.sign(d) == want else "clear, opposite"
def verdict(tools, st):
    """st: {tool: [status of each of its maps]} for every tool; tools: the chosen ones."""
    if tools == ["wait"]: return "wait", "Needs BSD"
    best = {t: ("clear" if "clear" in s else "clear, opposite" if "clear, opposite" in s else "not clear" if "not clear" in s else "no data") for t, s in st.items()}
    ch = [best[t] for t in tools if t in best]
    if not ch or all(b == "no data" for b in ch): return "nodata", "No data"
    if any(b == "clear, opposite" for b in ch): return "wrong", "Wrong"
    if all(b == "clear" for b in ch if b != "no data"): return "right", "Right"
    if any(b == "clear" for b in ch): return "partly", "Partly"
    if any(best[t] == "clear" for t in best if t not in tools): return "wrong", "Wrong"
    return "unclear", "Not clear"
ZNUM = dict(H=1, C=6, N=7, O=8, Al=13, Si=14, Cu=29, Zn=30, Nb=41, Sn=50, Ta=73)
def _unit_eds(r, se, maps, TM, um, material, table, repeats=None):
    """R44 check of a repeating unit: inside its frame, split grains from gaps by SE brightness (Otsu), and compare each EDS map
    between them in 16 tiles (mean difference over its standard error). Units 2 and 3 repeat the sign test on a disc around their centres.
    Prediction: the heavier part's elements are higher in the grains (the brighter parts), the lighter part's lower."""
    from scipy.ndimage import gaussian_filter as G
    from skimage.filters import threshold_otsu
    n = len(se); px = um/n; y, x, h = [int(round(v)) for v in r["box"]]; y, x = max(y, 0), max(x, 0)
    parts = material["parts"]; zbar = [sum(ZNUM.get(e, 0)*w for e, w in p["w"].items()) for p in parts]
    heavy, light = (parts[0], parts[1]) if zbar[0] >= zbar[1] else (parts[1], parts[0])
    I = np.zeros((n, n), bool); I[y:y+h, x:x+h] = True; g = G(se, 2); grain = g > threshold_otsu(g[I])
    def diff(v, J): return np.nanmean(v[J & grain]) - np.nanmean(v[J & ~grain])
    def stands_out(v, tiles=4):
        ys, xs = np.nonzero(I); ey, ex = [np.linspace(q.min(), q.max()+1, tiles+1).astype(int) for q in (ys, xs)]; d = []
        for a in range(tiles):
            for b in range(tiles):
                J = np.zeros_like(I); J[ey[a]:ey[a+1], ex[b]:ex[b+1]] = True; J &= np.isfinite(v)
                if min((J & grain).sum(), (J & ~grain).sum()) > 50: d.append(diff(v, J))
        return float(np.mean(d)/(np.std(d, ddof=1)/np.sqrt(len(d)))) if len(d) > 2 else np.nan
    Y, X = np.ogrid[:n, :n]; places = [I] + [(Y-ry)**2 + (X-rx)**2 < (.62*h/2)**2*1.6 for ry, rx in (repeats or [])]
    r["_status"] = {}; res, z_all, ok_all, opp = [], {}, [], False
    for m in TM["EDS"]:
        el = m.replace("EDS ", ""); want = +1 if el in heavy["w"] and el not in light["w"] else -1 if el in light["w"] and el not in heavy["w"] else None
        z = stands_out(maps[m]); d = diff(maps[m], I); st = _status(abs(z) if np.isfinite(z) else z, d, want)
        r["_status"].setdefault("EDS", []).append(st); table.append(dict(label=r["label"], map=m, tool="EDS", z=abs(z), diff=d, status=st)); z_all[el] = z
        if want is not None: ok_all.append(st == "clear"); opp |= st == "clear, opposite"
    signs = [{m: diff(maps[m], J) > 0 for m in TM["EDS"]} for J in places]; agree = all(s == signs[0] for s in signs[1:])
    up = [m.replace("EDS ", "") for m in TM["EDS"] if signs[0][m]]; down = [m.replace("EDS ", "") for m in TM["EDS"] if not signs[0][m]]
    za = stands_out(maps[TM["AFM"][0]]) if TM["AFM"] else np.nan
    say = f"{', '.join(up)} higher in the grains, {', '.join(down)} in the gaps" + (f". Units 2 and 3 {'agree' if agree else 'do not agree'}" if repeats else "") + (f". AFM shows the grains {'higher' if za > 0 else 'lower'}" if np.isfinite(za) else "")
    if opp: v = ("wrong", "Wrong")
    elif ok_all and all(ok_all) and agree: v = ("right", "Right")
    elif any(ok_all): v = ("partly", "Partly")
    else: v = ("unclear", "Not clear")
    r["_v"] = v; r["score"] = {"EDS": float(np.nanmax(np.abs(list(z_all.values())))), **({"AFM": abs(za)} if np.isfinite(za) else {})}
    return say + " (tile z: " + ", ".join(f"{e} {zz:+.1f}" for e, zz in z_all.items()) + ")"

def check(P, se, quads, maps, kinds):
    """Compare every frame with every map. Returns (rows with scores and verdicts, table of one row per frame and map)."""
    um = P["um"]; n = len(se); TM = _tool_maps(maps, kinds); out, table = [], []
    for r in P["frames"]:
        r = dict(r); r["score"], r["status"] = {}, {}
        if r["kind"] == "faint areas" and P["faint"] is not None:
            R = P["faint"]; px = um/n; rr = max(int(1./px), 3)
            for m in TM["EDS"]:
                v = maps[m]; ok = np.isfinite(v)
                sb, sd = finders2.examples(R["bright"] & ok, 10, rr), finders2.examples(R["dark"] & ok, 10, rr)
                val = lambda s: [np.nanmean(v[max(y-rr, 0):y+rr, max(x-rr, 0):x+rr]) for y, x in s]; cmp = finders2.compare(val(sb), val(sd))
                z = 99. if cmp["verdict"] == "supported" else 0. if np.isfinite(cmp["p"]) else np.nan
                r["score"]["EDS"] = z; r["status"].setdefault("EDS", []).append(_status(z, cmp["diff"], HEAVIER.get(m)))
                r["result"] = f"{m}: bright areas {np.mean(val(sb)):.1f}, dark areas {np.mean(val(sd)):.1f} (10 spots each, p = {cmp['p']:.1g})"
                table.append(dict(label=r["label"], map=m, tool="EDS", z=z, diff=cmp["diff"], status=r["status"]["EDS"][-1]))
        elif r["kind"] == "unit" and r["tools"] == ["EDS"]:
            r["result"] = _unit_eds(r, se, maps, TM, um, P["material"], table, P.get("repeats"))
            r["status"] = r.pop("_status")
        elif r["kind"] == "overview":
            r["result"] = "see the spot-kind rows"
        elif r["mask"] is not None:
            for t, ms in TM.items():
                for m in ms:
                    M = np.zeros((n, n), bool); y, x, mm = r["mask"]; M[y:y+mm.shape[0], x:x+mm.shape[1]] = mm
                    if np.isfinite(maps[m])[M].mean() < .8: z, d = np.nan, np.nan
                    else: res = T.truth(maps[m], r["mask"], um); z, d = res["z"], res["diff"]
                    want = r["pred"].get(t) if t != "EDS" else (r["pred"].get(t, 0)*HEAVIER[m] if m in HEAVIER and t in r["pred"] else None)
                    s = _status(z, d, want if t in r["pred"] else None); r["status"].setdefault(t, []).append(s)
                    r["score"][t] = max(r["score"].get(t, -np.inf), z if np.isfinite(z) else -np.inf)
                    table.append(dict(label=r["label"], map=m, tool=t, z=z, diff=d, status=s))
            r["result"] = "; ".join(f"{t}: {', '.join(s)}" for t, s in r["status"].items())
        r["verdict"] = verdict(r["tools"], r["status"]) if r["kind"] != "overview" else ("", "")
        if "_v" in r: r["verdict"] = r.pop("_v")
        out.append(r)
    # spot kinds inside the overview frame, judged over all their spots
    if P["overview"] is not None and quads is not None:
        O = OVm.overview(se, quads, um, P["material"], {m: maps[m] for ms in TM.values() for m in ms})
        J = O["J"]
        for g, s in J.groupby("g"):
            tools = [t for t in ("AFM", "EDS", "FIRE") if t in s and (s[t] == "yes").mean() >= .5]; st = {}
            for t, ms in TM.items():
                for m in ms:
                    fr = (s["z "+m] > CLEAR).mean() if s["z "+m].notna().any() else np.nan
                    st.setdefault(t, []).append("no data" if not np.isfinite(fr) else "clear" if fr >= .5 else "partly" if fr >= .25 else "not clear")
            v = verdict(tools, {t: [x if x != "partly" else "not clear" for x in xs] for t, xs in st.items()})
            if v[0] == "unclear" and any("partly" in xs for t, xs in st.items() if t in tools): v = ("partly", "Partly")
            if v[0] == "right" and any(x == "partly" for t in tools for x in st.get(t, [])): v = ("partly", "Partly")
            res = "; ".join(f"{m} shows {int((s['z '+m] > CLEAR).sum())} of {len(s)}" for ms in TM.values() for m in ms)
            px = um/n; out.append(dict(label="O", kind="spot kind", why=f"{O['groups'][g]} ({len(s)} spots in the overview frame)", box=None, y_um=np.nan, x_um=np.nan, side_um=np.nan, size_um=float(s["size"].median()),
                                       confidence=confidence(float(s["size"].median())/px), mask=None, tools=tools, pred={}, reason="typical spots in the overview frame", first="", result=res, verdict=v,
                                       score={t: float(np.nanmedian(s["z "+m])) for t, ms in TM.items() for m in ms[:1] if s["z "+m].notna().any()}, at=[(y*px, x*px) for y, x in zip(s.y, s.x)]))
    return out, pd.DataFrame(table)
